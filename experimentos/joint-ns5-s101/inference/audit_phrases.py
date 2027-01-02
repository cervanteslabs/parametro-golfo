"""Rebuild the four frozen #265 Baciyelmo v2 buffers independently from official Minigolfo data.

Adapted from PR #275 (EduardGilM, experimentos/mega-fusion/audit_phrases.py, Apache-2.0) to use
local constants from export_candidate.py and the repository's official tokenizer.
See NOTICE-megafusion275 and NOTICE-baciyelmo-v2.

This optional CPU audit uses only the first parquet shard and the official tokenizer.
It does not run the model or read the exam.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from export_candidate import (  # noqa: E402
    CUTS,
    MAX_ROWS_P,
    PHRASE_SHA,
    TOKENIZER_SHA256,
    fetch_phrase_shard,
    fetch_verified,
    verify_sha,
)

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD0_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER = REPO_ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
CACHE = Path("resultados/joint-ns5-s101/phrase_cache")
WINDOW = 1000
VOCAB = 1 << 14

PREFIX_SHA = {
    76_480: "7c3982a15b979a03de55cc808c9dc42a982c510857bab948722467175e3e2061",
    191_232: "d7ee35456bfc815935273582a96df15e89c0c7483df7c86c1824de1167d2d7cb",
    382_464: "dc2c657621579b473a01505251e25b696968c3f2c6414e27e64cb8fdeeb0ea00",
    500_000: "cad2cfd4540c490ec3bc729b6ffc3702910699b935aad0b147d9c7de1e6eaa47",
}


def training_file(cache: Path) -> Path:
    url = f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REV}/data/train-00000-of-00004.parquet"
    return fetch_verified(url, cache / "train-00000-of-00004.parquet", SHARD0_SHA)


def tokenizer_rules(tokenizer_path: Path | None = None):
    tok = tokenizer_path or TOKENIZER
    model = json.loads(verify_sha(tok, TOKENIZER_SHA256).read_text(encoding="utf-8"))["model"]
    vocab = model["vocab"]
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    byte = {chr(i): i for i in printable}
    for i, raw in enumerate(sorted(set(range(256)) - printable)):
        byte[chr(i + 256)] = raw
    words = [b""] * VOCAB
    for piece, token in vocab.items():
        if token > 1:
            words[token] = bytes(byte[c] for c in piece)
    merges = [(vocab[a], vocab[b]) for a, b in model["merges"]]
    decoded = [word.decode(errors="replace") for word in words]
    letters = np.array([s.removeprefix(" ").isalpha() for s in decoded])
    more = letters & np.array([not s.startswith(" ") for s in decoded])
    flags = np.stack([["'" in s for s in decoded], letters, more]).astype(np.uint8)

    def category(s):
        types = {unicodedata.category(c)[0] for c in s}
        return 1 if types == {"L"} else 2 if types == {"N"} else 0

    left = np.array([category(s.removeprefix(" ")) for s in decoded])
    right = np.array([category(s) for s in decoded])

    def boundaries(side):
        by_piece = [[] for _ in words]
        for token in range(2, VOCAB):
            part, rank = token, VOCAB
            while True:
                by_piece[part].append((token, rank))
                if part < 258:
                    break
                part, rank = merges[part - 258][side], part
        return by_piece

    tails, heads = boundaries(1), boundaries(0)
    blocked = np.zeros((VOCAB, VOCAB), dtype=bool)
    for rank, (a, b) in enumerate(merges, 258):
        ends = np.array([i for i, r in tails[a] if r > rank], dtype=np.int32)
        starts = np.array([j for j, r in heads[b] if r >= rank], dtype=np.int32)
        for kind in (1, 2):
            blocked[np.ix_(ends[left[ends] == kind], starts[right[starts] == kind])] = True
    if blocked.sum() != 8_840_096 or flags[0].sum() != 6:
        raise ValueError("Unexpected BPE conflicts or token flags")
    return flags, np.packbits(blocked, axis=1)


def build_batch(rows, flags):
    """Reconstruct unsigned signatures and unique lexical transitions on CPU."""
    x, y = rows[:, :-1], rows[:, 1:]
    valid = x > 1
    packed = y.astype(np.uint64)
    h = np.zeros_like(packed)
    previous = 64
    long_enough = valid.copy()
    for distance in range(19):
        if distance:
            long_enough[:, :distance] = False
            long_enough[:, distance:] &= valid[:, :-distance]
        part = h[:, distance:]
        part *= np.uint64(1_000_003)
        part += x[:, : x.shape[1] - distance]
        part += 1
        shift = {3: 24, 4: 21, 6: 18, 10: 16, 18: 14}.get(distance)
        if shift is not None:
            z = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
            z ^= z >> 31
            z >>= 64 - (previous - shift)
            packed |= (z << shift) * long_enough
            previous = shift
        if distance == 3:
            keep = long_enough & (y > 1)

    letters, more = flags[1:].astype(bool)
    part = np.where(letters[x], x, 0).astype(np.int64)
    word = part.copy()
    for _ in range(3):
        word[:, 1:] = part[:, 1:] + (word[:, :-1] << 14) * more[x[:, 1:]]
    edges = (word << 14) | np.where(more[y], y, 0).astype(np.int64)
    return packed[keep], np.unique(edges[(word > 0) & (word < 1 << 42)])


def compare_file(path, arrays):
    """Check all tensor bytes in small chunks without allocating a second index."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
        if set(header) - {"__metadata__"} != set(arrays):
            raise ValueError("Unexpected index contents")
        for name, array in arrays.items():
            spec = header[name]
            start, end = spec["data_offsets"]
            expected = "I64" if array.itemsize == 8 else "U8"
            if spec["dtype"] != expected or list(array.shape) != spec["shape"] or end - start != array.nbytes:
                raise ValueError(f"{name} has a different dtype or shape")
            stream.seek(8 + size + start)
            raw = memoryview(array).cast("B")
            for offset in range(0, len(raw), 8 << 20):
                block = raw[offset : offset + (8 << 20)]
                if stream.read(len(block)) != block.tobytes():
                    raise ValueError(f"{name}: mismatch at or after byte {offset}")


def audit(cache: Path):
    data = pq.ParquetFile(training_file(cache))
    if data.metadata.num_rows != 500_000:
        raise ValueError("Expected the first shard of 500,000 rows")
    flags, bpe = tokenizer_rules()
    print("BPE and lexical flags rebuilt", flush=True)
    limits = sorted({MAX_ROWS_P[cut] for cut in CUTS})
    position = count = 0
    prefix = hashlib.sha256()
    levels, report = {}, {}
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        table = np.memmap(Path(tmp) / "signatures", mode="w+", dtype="<u8", shape=(limits[-1] * WINDOW,))
        for part in data.iter_batches(batch_size=512, columns=["tokens"], use_threads=False):
            col = part.column(0)
            if not np.all(col.value_lengths().to_numpy() == WINDOW + 1):
                raise ValueError("Bad training row")
            values = col.flatten().to_numpy()
            if values.min() < 0 or values.max() >= VOCAB:
                raise ValueError("Invalid training token")
            rows = values.astype("<u2").reshape(-1, WINDOW + 1)
            while len(rows):
                stop = limits[0]
                n = min(len(rows), stop - position)
                prefix.update(rows[:n])
                records, pool = build_batch(rows[:n], flags)
                table[count : count + len(records)] = records
                count += len(records)
                level = 0
                while level in levels:
                    pool = np.union1d(levels.pop(level), pool)
                    level += 1
                levels[level] = pool
                rows = rows[n:]
                position += n
                if position == stop:
                    if prefix.hexdigest() != PREFIX_SHA[stop]:
                        raise ValueError(f"Different ordered rows through {stop}")
                    limits.pop(0)
                    table[:count].sort()
                    arrays = {
                        "br_index": table[:count],
                        "br_edges": np.unique(np.concatenate(list(levels.values()))),
                        "br_flags": flags,
                        "br_bpe": bpe,
                    }
                    for cut in CUTS:
                        if MAX_ROWS_P[cut] == stop:
                            compare_file(fetch_phrase_shard(cache, cut), arrays)
                            report[cut] = {
                                "rows": stop,
                                "prefix_sha256": prefix.hexdigest(),
                                "phrase_sha256": PHRASE_SHA[cut],
                                "checked_elements": {k: v.size for k, v in arrays.items()},
                            }
                            print(f"{cut} verified: {count:,} phrase records", flush=True)
    if set(report) != set(CUTS):
        raise ValueError("Missing prefix")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    result = json.dumps(audit(args.cache), indent=2) + "\n"
    if args.report:
        args.report.write_text(result, encoding="utf-8")
    else:
        print(result)
