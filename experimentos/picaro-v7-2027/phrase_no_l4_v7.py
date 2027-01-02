"""Build leave-chunk-out (`no_L4`: `[0, 249600) U [312000, 500000)`) single-occurrence phrase memory
index for leakage-free OGRD-Phrase calibration on sequential Epoch-2 rows `[258400, 262400)`.

Exact same packed 64-bit suffix format as `phrase_memory_v6.py` (crediting Baciyelmo v2, PR #264/#265).
Zero training FLOPs (`0.00 PF`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

V6_DIR = Path(__file__).resolve().parent
if str(V6_DIR) not in sys.path:
    sys.path.insert(0, str(V6_DIR))

from phrase_memory_v6 import (
    SEQ_LEN,
    VOCAB,
    ContinuationsBuilder,
    _sorted_unique,
    build_bpe_conflicts,
    byte_words,
    marks_np,
)

TRAMO = 62_400
N_MAX = 500_000


def build_phrase_no_l4(tok_path: Path, tokens_bin: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_path = out_dir / "prefijo_500000_no_L4.safetensors"
    js_path = out_dir / "prefijo_500000_no_L4.json"
    if sf_path.is_file() and js_path.is_file():
        print(f"[phrase_no_L4] skip existing {sf_path.name}", flush=True)
        return json.loads(js_path.read_text(encoding="utf-8"))

    n_rows = tokens_bin.stat().st_size // (2 * (SEQ_LEN + 1))
    rows = np.memmap(tokens_bin, dtype="<u2", mode="r", shape=(n_rows, SEQ_LEN + 1))

    words, merges = byte_words(tok_path)
    raw = build_bpe_conflicts([(i, j) for i, j, _ in merges], words)
    safe = raw == 2
    assert int(safe.sum()) == 8840096
    lex = ContinuationsBuilder(words)
    apostrophe = np.array([b"'" in w for w in words])
    rules = {
        "br_flags": torch.from_numpy(np.stack([apostrophe, lex.letters, lex.more]).astype(np.uint8)),
        "br_bpe": torch.from_numpy(np.packbits(safe, axis=1)),
    }
    del safe, raw

    ranges = [(0, 4 * TRAMO), (5 * TRAMO, N_MAX)]
    total_rows = sum(b - a for a, b in ranges)
    table = np.empty(total_rows * SEQ_LEN, dtype=np.uint64)
    h = hashlib.sha256()
    ptr = 0
    levels: dict[int, np.ndarray] = {}
    t0 = time.monotonic()
    done = 0

    for a, b in ranges:
        lo = a
        while lo < b:
            hi = min(lo + 512, b)
            block = np.asarray(rows[lo:hi], dtype=np.uint16)
            h.update(block)
            x, y = block[:, :-1], block[:, 1:]
            key, age = marks_np(x)
            active = (age >= 4) & (y > 1)
            packed = (key | y.astype(np.uint64))[active]
            table[ptr : ptr + packed.size] = packed
            ptr += packed.size
            prefix = lex.keys(x)
            ed = prefix * VOCAB + np.where(lex.more[y], y, 0)
            pool = _sorted_unique(ed[prefix > 0])
            level = 0
            while level in levels:
                pool = _sorted_unique(np.concatenate([pool, levels.pop(level)]))
                level += 1
            levels[level] = pool
            done += hi - lo
            if (done // 50_000) > ((done - (hi - lo)) // 50_000) or done == total_rows:
                print(f"[phrase_no_L4] indexed {done}/{total_rows} rows ({time.monotonic() - t0:.1f}s)", flush=True)
            lo = hi

    table[:ptr].sort()
    ed_all = _sorted_unique(np.concatenate(list(levels.values())))
    tensors = dict(
        rules,
        br_index=torch.from_numpy(table[:ptr].view(np.int64)),
        br_edges=torch.from_numpy(ed_all),
    )
    tmp = out_dir / "prefijo_500000_no_L4.tmp"
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    tmp.rename(sf_path)
    rec = {
        "ranges": ranges,
        "rows": total_rows,
        "sha256": h.hexdigest(),
        "records": int(ptr),
        "edges": int(ed_all.size),
        "bytes": int(sf_path.stat().st_size),
        "sec": round(time.monotonic() - t0, 1),
    }
    js_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[phrase_no_L4] saved {sf_path.name}: records={ptr:,} edges={ed_all.size:,} ({rec['sec']}s)", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", type=Path, required=True)
    ap.add_argument("--tokens-bin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = build_phrase_no_l4(args.tok, args.tokens_bin, args.out)
    print("PHRASE_NO_L4_DONE:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
