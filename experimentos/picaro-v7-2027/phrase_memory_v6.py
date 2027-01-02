"""Single-occurrence phrase memory + sticky causal HMM + BPE/lexical support for Picaro V6.

Directly adapted from and crediting `Baciyelmo v2` (fj-blanco, PR #264/#265, Apache-2.0):
  - Hierarchical packed 64-bit suffix keys for LENS=(4, 5, 7, 11, 19) covering even single-occurrence
    corpus phrases strictly within each cut's seen training rows (`75840`, `189600`, `379200`, `500000`).
  - Causal sticky HMM tracker (`persistence=0.94`) + exact causal Bayesian model averaging over
    `[base, phrase_proposal]` with explicit document resets on `<bos>`/`<eos>`.
  - Certified incompatible-BPE pair suppression (`1/256`) + observed lexical continuation prior (`1.65x`).
  - Zero extra training FLOPs and zero extra optimization steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

VOCAB = 16384
LENS = (4, 5, 7, 11, 19)
SHIFT = (24, 21, 18, 16, 14)
MASK = VOCAB - 1
SEQ_LEN = 1000


def byte_words(tok_path: Path):
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    model = raw["model"]
    v = model["vocab"]
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    inv = {chr(i): i for i in visible}
    inv.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in visible)})
    words = [b""] * len(v)
    for token, j in v.items():
        if j > 1:
            words[j] = bytes(inv[c] for c in token)
    return words, [(v[a], v[b], v[a + b]) for a, b in model["merges"]]


def _category(token: bytes, leading: bool) -> int:
    try:
        s = token.decode("utf8")
    except UnicodeDecodeError:
        return 0
    if leading:
        s = s.removeprefix(" ")
    chars = {unicodedata.category(c)[0] for c in s}
    if chars == {"L"}:
        return 1
    return 2 if chars == {"N"} else 0


def _edges(merges, index: int):
    users = [[] for _ in range(VOCAB)]
    for i in range(2, VOCAB):
        node = i
        death = VOCAB
        while True:
            users[node].append((i, death))
            if node < 258:
                break
            death = node
            node = merges[node - 258][index]
    return users


def build_bpe_conflicts(merges, tokens) -> np.ndarray:
    ends = _edges(merges, 1)
    starts = _edges(merges, 0)
    out = np.zeros((VOCAB, VOCAB), dtype=np.uint8)
    lhs = np.array([_category(tok, True) for tok in tokens], dtype=np.int8)
    rhs = np.array([_category(tok, False) for tok in tokens], dtype=np.int8)
    for k, (a, b) in enumerate(merges, 258):
        ii = np.array([i for i, death in ends[a] if k < death], dtype=np.int32)
        jj = np.array([j for j, death in starts[b] if k <= death], dtype=np.int32)
        for offset in range(0, len(ii), 256):
            I = ii[offset : offset + 256, None]
            certified = (lhs[I] != 0) & (lhs[I] == rhs[jj])
            out[I, jj] = 1 + certified
    return out


class ContinuationsBuilder:
    def __init__(self, words):
        self.letters = np.array([w.decode(errors="replace").removeprefix(" ").isalpha() for w in words])
        self.more = self.letters & np.array([not w.startswith(b" ") for w in words])

    def keys(self, x: np.ndarray) -> np.ndarray:
        cur = np.where(self.letters[x], x, 0).astype(np.int64)
        key = cur
        for _ in range(3):
            prev = np.pad(key[:, :-1], ((0, 0), (1, 0)))
            key = np.where(self.more[x], prev * VOCAB + cur, cur)
        return np.where(key < VOCAB**3, key, 0)


def marks_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x.astype(np.uint64)
    h = np.zeros_like(x)
    key = np.zeros_like(x)
    age = np.arange(x.shape[1])[None, :]
    age = age - np.maximum.accumulate(np.where(x <= 1, age, -1), axis=1)
    for i in range(1, LENS[-1] + 1):
        if i > x.shape[1]:
            break
        h[:, i - 1 :] = h[:, i - 1 :] * np.uint64(1000003) + x[:, : x.shape[1] - i + 1] + 1
        if i in LENS:
            j = LENS.index(i)
            z = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z ^= z >> np.uint64(31)
            w = (SHIFT[j - 1] if j else 64) - SHIFT[j]
            key |= np.where(age >= i, (z >> np.uint64(64 - w)) << np.uint64(SHIFT[j]), np.uint64(0))
    return key, age


def _sorted_unique(a: np.ndarray) -> np.ndarray:
    a.sort()
    if not len(a):
        return a
    return a[np.r_[True, a[1:] != a[:-1]]]


def build_phrase_memories(tok_path: Path, tokens_bin: Path, caps: list[int], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    caps = sorted(set(int(c) for c in caps))
    assert 0 < caps[0] <= caps[-1] <= 500_000, f"Invalid caps: {caps}"

    n_rows = tokens_bin.stat().st_size // (2 * (SEQ_LEN + 1))
    rows = np.memmap(tokens_bin, dtype="<u2", mode="r", shape=(n_rows, SEQ_LEN + 1))

    words, merges = byte_words(tok_path)
    raw = build_bpe_conflicts([(i, j) for i, j, _ in merges], words)
    safe = raw == 2
    assert int(safe.sum()) == 8840096, f"Unexpected BPE safe count: {safe.sum()}"
    lex = ContinuationsBuilder(words)
    apostrophe = np.array([b"'" in w for w in words])
    assert int(apostrophe.sum()) == 6
    rules = {
        "br_flags": torch.from_numpy(np.stack([apostrophe, lex.letters, lex.more]).astype(np.uint8)),
        "br_bpe": torch.from_numpy(np.packbits(safe, axis=1)),
    }
    del safe, raw

    table = np.empty(caps[-1] * SEQ_LEN, dtype=np.uint64)
    h = hashlib.sha256()
    ptr = 0
    levels: dict[int, np.ndarray] = {}
    lo = 0
    t0 = time.monotonic()
    summary = {}

    for stop in caps:
        sf_path = out_dir / f"prefijo_{stop}.safetensors"
        js_path = out_dir / f"prefijo_{stop}.json"
        while lo < stop:
            hi = min(lo + 512, stop)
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
            if (hi // 50_000) > (lo // 50_000) or hi == stop:
                print(f"[phrase] indexed {hi}/{stop} rows ({time.monotonic() - t0:.1f}s)", flush=True)
            lo = hi
        if sf_path.is_file() and js_path.is_file():
            summary[str(stop)] = json.loads(js_path.read_text(encoding="utf-8"))
            print(f"[phrase] skip existing {sf_path.name}", flush=True)
            continue
        table[:ptr].sort()
        ed_all = _sorted_unique(np.concatenate(list(levels.values())))
        tensors = dict(
            rules,
            br_index=torch.from_numpy(table[:ptr].view(np.int64)),
            br_edges=torch.from_numpy(ed_all),
        )
        tmp = out_dir / f"prefijo_{stop}.tmp"
        save_file(tensors, str(tmp), metadata={"format": "pt"})
        tmp.rename(sf_path)
        rec = {
            "rows": stop,
            "prefix_sha256": h.hexdigest(),
            "records": int(ptr),
            "edges": int(ed_all.size),
            "bytes": int(sf_path.stat().st_size),
        }
        js_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        summary[str(stop)] = rec
        print(f"[phrase] saved {sf_path.name}: records={ptr:,} edges={ed_all.size:,} ({time.monotonic() - t0:.1f}s)", flush=True)
        del ed_all
    return summary


# Self-contained inference code appended when packaging a checkpoint with single-occurrence phrase memory.
PHRASE_MEM_INFERENCE_ADDON = r'''

# =====================================================================================================
# Single-Occurrence Phrase Memory + Sticky Causal HMM + Certified BPE/Lexical Support
# Adapted from `Baciyelmo v2` (fj-blanco, PR #264/#265, Apache-2.0) on top of Picaro V6 Joint.
# =====================================================================================================
import numpy as _br_np

_BR_VOCAB = 16384
_BR_LENS = (4, 5, 7, 11, 19)
_BR_SHIFT = (24, 21, 18, 16, 14)
_BR_MASK = _BR_VOCAB - 1


def _br_marks(x):
    x = x.astype(_br_np.uint64)
    h = _br_np.zeros_like(x)
    key = _br_np.zeros_like(x)
    age = _br_np.arange(x.shape[1])[None, :]
    age = age - _br_np.maximum.accumulate(_br_np.where(x <= 1, age, -1), axis=1)
    for i in range(1, _BR_LENS[-1] + 1):
        if i > x.shape[1]:
            break
        h[:, i - 1 :] = h[:, i - 1 :] * _br_np.uint64(1000003) + x[:, : x.shape[1] - i + 1] + 1
        if i in _BR_LENS:
            j = _BR_LENS.index(i)
            z = (h ^ (h >> _br_np.uint64(30))) * _br_np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> _br_np.uint64(27))) * _br_np.uint64(0x94D049BB133111EB)
            z ^= z >> _br_np.uint64(31)
            w = (_BR_SHIFT[j - 1] if j else 64) - _BR_SHIFT[j]
            key |= _br_np.where(age >= i, (z >> _br_np.uint64(64 - w)) << _br_np.uint64(_BR_SHIFT[j]), _br_np.uint64(0))
    return key, age


def _br_match(table, x):
    keys, age = _br_marks(x)
    keys = keys.ravel()
    age = age.ravel()
    depth = _br_np.zeros(len(keys), _br_np.int32)
    lo = _br_np.zeros(len(keys), _br_np.int64)
    counts = _br_np.zeros(len(keys), _br_np.int64)
    active = age >= 4
    for j, (length, shift) in enumerate(zip(_BR_LENS, _BR_SHIFT), 1):
        a = _br_np.flatnonzero(active & (age >= length))
        if not len(a):
            break
        start = (keys[a] >> _br_np.uint64(shift)) << _br_np.uint64(shift)
        left = table.searchsorted(start)
        right = table.searchsorted(start | _br_np.uint64((1 << shift) - 1), side="right")
        good = right > left
        active[a] = good
        rows = a[good]
        lo[rows] = left[good]
        counts[rows] = (right - left)[good]
        depth[rows] = j
    counts[counts > 128] = 0
    depth[counts == 0] = 0
    where = _br_np.repeat(_br_np.arange(len(keys)), counts)
    ix = lo[where] + _br_np.arange(len(where)) - (counts.cumsum() - counts)[where]
    ids = (table[ix] & _br_np.uint64(_BR_MASK)).astype(_br_np.int64)
    return depth.reshape(x.shape), counts.reshape(x.shape), where, ids


def _br_tracker(x, depth, counts, observed_base, observed_other, stay=0.94):
    batch, width = x.shape
    start = _br_np.array([0.0, 0.005, 0.014, 0.055, 0.17, 0.34])[depth]
    start = start / _br_np.maximum(counts, 1) ** 0.25
    out = _br_np.empty_like(start)
    state = _br_np.zeros(batch)
    for t in range(width):
        w = _br_np.where(depth[:, t] > 0, start[:, t] + stay * state * (1.0 - start[:, t]), 0.0)
        out[:, t] = w
        if t + 1 == width:
            break
        a = w * observed_other[:, t]
        b = (1.0 - w) * observed_base[:, t]
        state = _br_np.where(x[:, t + 1] > 1, a / _br_np.maximum(a + b, 1e-100), 0.0)
    return out


def _br_bayes(x, observed, prior=(0.5, 0.5)):
    ll = _br_np.log(observed.clip(1e-100))
    ratios = (ll - ll[:, :, :1]) * (x[:, 1:] > 1)[:, :, None]
    accum = _br_np.pad(ratios.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    pos = _br_np.arange(x.shape[1])[None, :]
    resets = _br_np.maximum.accumulate(_br_np.where(x <= 1, pos, 0), axis=1)
    s = accum - accum[_br_np.arange(len(x))[:, None], resets] + _br_np.log(prior)
    z = _br_np.exp(s - s.max(2, keepdims=True))
    return z / z.sum(2, keepdims=True)


class _BrContinuations:
    def keys(self, x):
        cur = _br_np.where(self.letters[x], x, 0).astype(_br_np.int64)
        key = cur
        for _ in range(3):
            prev = _br_np.pad(key[:, :-1], ((0, 0), (1, 0)))
            key = _br_np.where(self.more[x], prev * _BR_VOCAB + cur, cur)
        return _br_np.where(key < _BR_VOCAB**3, key, 0)

    def locations(self, x):
        key = self.keys(x).ravel()
        start = _br_np.searchsorted(self.edges, key * _BR_VOCAB)
        counts = _br_np.searchsorted(self.edges, (key + 1) * _BR_VOCAB) - start
        row = _br_np.repeat(_br_np.arange(len(key)), counts)
        col = self.edges[(start + counts - counts.cumsum())[row] + _br_np.arange(len(row))] % _BR_VOCAB
        stops = _br_np.zeros(len(key), dtype=bool)
        stops[row[col == 0]] = True
        return stops, row[col > 0], col[col > 0]


def _br_apply_phrase_probs(p: torch.Tensor, ids: torch.Tensor, table, lex_bundle) -> torch.Tensor:
    safe, apo, lexicon = lex_bundle
    x = ids.cpu().numpy()
    device = ids.device
    ok = _br_np.zeros_like(x, dtype=bool)
    ok[:, 2:] = ~(apo[x[:, :-2]] | apo[x[:, 1:-1]] | (x[:, :-2] <= 1) | (x[:, 1:-1] <= 1))
    invalid = safe[ids] & torch.from_numpy(ok).to(device)[:, :, None]
    stops, row, col = lexicon.locations(x)
    seen = (
        torch.from_numpy(stops).to(device)[:, None]
        & torch.from_numpy(~lexicon.more).to(device)[None, :]
    )
    seen[torch.from_numpy(row).to(device), torch.from_numpy(col).to(device)] = True
    seen = seen.view_as(invalid)

    q = torch.where(invalid, p * (1.0 / 256.0), p)
    q = q / q.sum(dim=-1, keepdim=True)
    q = torch.where(seen, 1.65 * q, q)
    q = q / q.sum(dim=-1, keepdim=True)
    del invalid, seen

    depth, n, where, candidates = _br_match(table, x)
    mass = _br_np.pad(x[:, 1:], ((0, 0), (0, 1))).ravel()
    hits = _br_np.bincount(where, weights=(candidates == mass[where]).astype(float), minlength=x.size)
    follow = (hits.reshape(x.shape) / _br_np.maximum(n, 1))[:, :-1]
    indx = torch.from_numpy(where * p.size(-1) + candidates).to(q.device)

    actual = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1).double().cpu().numpy()
    rate = _br_tracker(x, depth, n, actual, follow, 0.94)
    proposal = actual + rate[:, :-1] * (follow - actual)
    weights = _br_bayes(x, _br_np.stack([actual, proposal], axis=-1), (0.5, 0.5))
    w = rate * weights[:, :, 1]

    rate_t = torch.from_numpy(w).to(q.device, dtype=q.dtype)
    v = (q * (1.0 - rate_t[:, :, None])).contiguous()
    add = (w / _br_np.maximum(n, 1)).ravel()[where]
    v.view(-1).scatter_add_(0, indx, torch.from_numpy(add).to(v.device, dtype=v.dtype))
    return v


class PicaroV6PhraseConfig(PicaroV6JointConfig):
    model_type = "picaro_v6_phrase"

    def __init__(self, br_records: int = 0, br_edges: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.br_records = int(br_records)
        self.br_edges = int(br_edges)


class PicaroV6PhraseForCausalLM(PicaroV6JointForCausalLM):
    config_class = PicaroV6PhraseConfig

    def __init__(self, config: PicaroV6PhraseConfig):
        super().__init__(config)
        v = config.vocab_size
        self.register_buffer("br_index", torch.empty(config.br_records, dtype=torch.int64))
        self.register_buffer("br_edges", torch.empty(config.br_edges, dtype=torch.int64))
        self.register_buffer("br_bpe", torch.empty((v, (v + 7) // 8), dtype=torch.uint8))
        self.register_buffer("br_flags", torch.empty((3, v), dtype=torch.uint8))
        self._br_readonly = None

    def _br_memory(self):
        if self._br_readonly is None or self._br_readonly[1][0].device != self.br_bpe.device:
            raw = _br_np.unpackbits(self.br_bpe.cpu().numpy(), axis=1, count=self.config.vocab_size).view(_br_np.bool_)
            safe = torch.from_numpy(raw).to(self.br_bpe.device)
            apo, letters, more = self.br_flags.cpu().numpy().astype(bool)
            lex = _BrContinuations()
            lex.letters, lex.more = letters, more
            lex.edges = self.br_edges.cpu().numpy()
            table = self.br_index.cpu().numpy().view(_br_np.uint64)
            self._br_readonly = (table, (safe, apo, lex))
        return self._br_readonly

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        # 1) Joint neural + r3..r7 exact count memory + optional UTF-8 DFA logprobs
        lp = super().forward(input_ids).logits.float()
        # 2) Post-hoc single-occurrence phrase memory + sticky causal HMM + BPE/lexical support
        if self.config.br_records > 0:
            probs = _br_apply_phrase_probs(lp.exp(), input_ids, *self._br_memory())
            lp = probs.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
            if self.config.use_utf8_dfa:
                lp = self._apply_utf8_dfa_mask(lp, input_ids)
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


PicaroV6PhraseConfig.register_for_auto_class()
PicaroV6PhraseForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", type=Path, required=True)
    ap.add_argument("--tokens-bin", type=Path, required=True)
    ap.add_argument("--caps", type=str, default="75840,189600,379200,500000")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    caps = [int(x) for x in args.caps.split(",") if x.strip()]
    summary = build_phrase_memories(args.tok, args.tokens_bin, caps, args.out)
    print("PHRASE_MEM_DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
