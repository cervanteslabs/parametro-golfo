"""Exact causal corpus n-gram/phrase memory + BPE pair mask + Bayesian filter.

Pure PyTorch + NumPy, zero external dependencies, safetensors-compatible buffers.
Designed to be embedded verbatim inside HF auto_map checkpoints as well as used
offline for deterministic prefix table construction and gate calibration.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CORPUS_ORDERS: tuple[int, ...] = (3, 4, 5, 6, 7, 10, 16)
DEFAULT_TOP_K: dict[int, int] = {
    3: 12,
    4: 8,
    5: 6,
    6: 4,
    7: 4,
    10: 2,
    16: 2,
}
DEFAULT_MIN_COUNT: dict[int, int] = {
    3: 5,
    4: 5,
    5: 4,
    6: 4,
    7: 3,
    10: 2,
    16: 2,
}
DEFAULT_BAYES_SHIFTS: tuple[float, ...] = (-1.5, -0.75, 0.0, 0.75, 1.5)
_MASK64 = (1 << 64) - 1
_MASK63 = (1 << 63) - 1
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_GOLDEN_I64 = int(0x9E3779B97F4A7C15 - (1 << 64))
_MIX1_I64 = int(0xBF58476D1CE4E5B9 - (1 << 64))
_MIX2_I64 = int(0x94D049BB133111EB - (1 << 64))
_BASE_MUL_I64 = 1000003


def _sm64_np(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer on uint64 numpy array -> masked 63-bit uint64."""
    with np.errstate(over="ignore"):
        z = x + _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        z = z ^ (z >> np.uint64(31))
    return z & np.uint64(_MASK63)


def _hash_contexts_np(ctx_tokens: np.ndarray, order: int) -> np.ndarray:
    """Hash [M, order-1] token matrix into 63-bit non-negative uint64 keys."""
    with np.errstate(over="ignore"):
        h = np.full(ctx_tokens.shape[0], np.uint64(order) * _GOLDEN, dtype=np.uint64)
        mul = np.uint64(_BASE_MUL_I64)
        for j in range(ctx_tokens.shape[1]):
            h = h * mul + (ctx_tokens[:, j].astype(np.uint64) + np.uint64(1))
        return _sm64_np(h)


def _lshr_i64(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def _sm64_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact bit-identical mirror of _sm64_np using PyTorch int64 two's complement."""
    z = x + _GOLDEN_I64
    z = (z ^ _lshr_i64(z, 30)) * _MIX1_I64
    z = (z ^ _lshr_i64(z, 27)) * _MIX2_I64
    z = z ^ _lshr_i64(z, 31)
    return z & _MASK63


def _hash_contexts_torch(
    input_ids: torch.Tensor, doc_ids: torch.Tensor, order: int, eos_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal context hashes [B, T] (predicting x_{t+1} from x_{t-c+1..t}) and valid mask."""
    B, T = input_ids.shape
    c = order - 1
    dev = input_ids.device
    if T < c:
        return (
            torch.zeros((B, T), dtype=torch.int64, device=dev),
            torch.zeros((B, T), dtype=torch.bool, device=dev),
        )
    ids64 = input_ids.to(torch.int64)
    h_val = (int(order) * _GOLDEN_I64)
    h_val = ((h_val + (1 << 63)) & _MASK64) - (1 << 63)
    h = torch.full((B, T), h_val, dtype=torch.int64, device=dev)
    valid = torch.ones((B, T), dtype=torch.bool, device=dev)
    if c > 1:
        valid[:, : c - 1] = False
    not_eos = ids64 != int(eos_token_id)
    for k in range(c - 1, -1, -1):
        if k == 0:
            tok = ids64
            same_doc = not_eos
        else:
            tok = F.pad(ids64[:, :-k], (k, 0), value=0)
            tok_doc = F.pad(doc_ids[:, :-k], (k, 0), value=-1)
            tok_ne = F.pad(not_eos[:, :-k], (k, 0), value=False)
            same_doc = tok_ne & (tok_doc == doc_ids)
        h = h * _BASE_MUL_I64 + (tok + 1)
        valid = valid & same_doc
    h = _sm64_torch(h)
    return h, valid


def _extract_order_table_from_rows(
    rows: np.ndarray,
    order: int,
    eos_token_id: int = 1,
    min_count: int = 2,
    top_k: int = 8,
    n_buckets: int = 16,
    chunk_rows: int = 50000,
) -> dict[str, np.ndarray]:
    """Deterministically build one exact n-gram order table from [N, L] rows.

    Never crosses eos_token_id boundaries. Uses bucket partitioning on ctx_hash
    so peak RAM stays low even on 500k x 1001 = 500M tokens.
    """
    t0 = time.monotonic()
    N, L = rows.shape
    c = order - 1
    if L <= c or N == 0:
        return {
            "keys": np.zeros((0,), dtype=np.int64),
            "offsets": np.zeros((1,), dtype=np.int32),
            "totals": np.zeros((0,), dtype=np.int32),
            "toks": np.zeros((0,), dtype=np.int16),
            "cnts": np.zeros((0,), dtype=np.int16),
        }

    # Accumulate bucketed (hash, next_tok) chunks
    b_hashes: list[list[np.ndarray]] = [[] for _ in range(n_buckets)]
    b_toks: list[list[np.ndarray]] = [[] for _ in range(n_buckets)]
    b_mask = np.uint64(n_buckets - 1)
    is_pow2 = (n_buckets & (n_buckets - 1)) == 0

    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        blk = np.asarray(rows[r0:r1], dtype=np.int64)
        # Valid positions i in [0, L-order] where blk[:, i..i+order-1] has no eos
        # Using cumulative eos count across each row
        is_eos = (blk == eos_token_id).astype(np.int32)
        cs = np.concatenate([np.zeros((r1 - r0, 1), dtype=np.int32), is_eos.cumsum(axis=1)], axis=1)
        # Segment [i, i+order) has zero eos iff cs[i+order] == cs[i]
        valid = cs[:, order:] == cs[:, :-order]  # [rows, L - order + 1]
        ri, ci = np.nonzero(valid)
        if ri.size == 0:
            continue
        # Hash rolling context without materializing [M, c]
        with np.errstate(over="ignore"):
            h = np.full(ri.size, np.uint64(order) * _GOLDEN, dtype=np.uint64)
            mul = np.uint64(_BASE_MUL_I64)
            for j in range(c):
                h = h * mul + (blk[ri, ci + j].astype(np.uint64) + np.uint64(1))
            h = _sm64_np(h)
        nxt = blk[ri, ci + c].astype(np.uint16)
        b_id = (h & b_mask) if is_pow2 else (h % np.uint64(n_buckets))
        # Sort by bucket once for fast slicing
        bo = np.argsort(b_id, kind="quicksort")
        b_sorted = b_id[bo]
        h_sorted = h[bo]
        n_sorted = nxt[bo]
        bounds = np.searchsorted(b_sorted, np.arange(n_buckets + 1, dtype=np.uint64))
        for b in range(n_buckets):
            s, e = int(bounds[b]), int(bounds[b + 1])
            if e > s:
                b_hashes[b].append(h_sorted[s:e])
                b_toks[b].append(n_sorted[s:e])

    all_keys: list[np.ndarray] = []
    all_totals: list[np.ndarray] = []
    all_lens: list[np.ndarray] = []
    all_toks: list[np.ndarray] = []
    all_cnts: list[np.ndarray] = []

    for b in range(n_buckets):
        if not b_hashes[b]:
            continue
        hb = np.concatenate(b_hashes[b])
        tb = np.concatenate(b_toks[b])
        b_hashes[b].clear()
        b_toks[b].clear()
        # Sort by hash first, then keep only contexts appearing >= min_count times
        # Compute counts of each unique hash cheaply
        oh = np.argsort(hb, kind="quicksort")
        hb = hb[oh]
        tb = tb[oh]
        del oh

        # Context boundaries
        diff_h = np.empty(hb.size, dtype=bool)
        diff_h[0] = True
        diff_h[1:] = hb[1:] != hb[:-1]
        starts = np.nonzero(diff_h)[0]
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = hb.size
        ctx_tot = ends - starts

        keep_ctx = ctx_tot >= min_count
        if not np.any(keep_ctx):
            del hb, tb, starts, ends, ctx_tot, diff_h
            continue

        # Build mask of elements belonging to kept contexts
        keep_elem = np.repeat(keep_ctx, ctx_tot)
        hk = hb[keep_elem]
        tk = tb[keep_elem]
        del hb, tb, diff_h, keep_elem, starts, ends, ctx_tot, keep_ctx

        # Now sort kept pairs by (hash, tok) using exact lexsort!
        # Even faster: pack tok in low 16 bits isn't enough with 63-bit hash, so use lexsort
        ord2 = np.lexsort((tk, hk))
        hk = hk[ord2]
        tk = tk[ord2]
        del ord2

        # Deduplicate (hk, tk) -> exact counts per continuation
        same = (hk[1:] == hk[:-1]) & (tk[1:] == tk[:-1])
        pair_diff = np.empty(hk.size, dtype=bool)
        pair_diff[0] = True
        pair_diff[1:] = ~same
        p_starts = np.nonzero(pair_diff)[0]
        p_ends = np.empty_like(p_starts)
        p_ends[:-1] = p_starts[1:]
        p_ends[-1] = hk.size
        uh = hk[p_starts]
        ut = tk[p_starts]
        uc = (p_ends - p_starts).astype(np.int32)
        del hk, tk, same, pair_diff, p_starts, p_ends

        # Context-level total counts and top-K pruning (deterministic tie-break by tok id)
        c_diff = np.empty(uh.size, dtype=bool)
        c_diff[0] = True
        c_diff[1:] = uh[1:] != uh[:-1]
        c_starts = np.nonzero(c_diff)[0]
        c_ends = np.empty_like(c_starts)
        c_ends[:-1] = c_starts[1:]
        c_ends[-1] = uh.size
        u_keys = uh[c_starts].astype(np.int64)
        u_totals = np.add.reduceat(uc, c_starts).astype(np.int32)

        # Fast path: keep all if every context has <= top_k continuations
        c_lens = c_ends - c_starts
        if int(c_lens.max()) <= top_k:
            kept_toks = ut.astype(np.int16)
            kept_cnts = np.minimum(uc, 32767).astype(np.int16)
            kept_lens = c_lens.astype(np.int32)
        else:
            # Sort inside each context by (-count, tok) and keep first top_k
            # Vectorized: group contexts with len <= top_k directly, prune only len > top_k
            sel_mask = np.ones(uh.size, dtype=bool)
            big_idx = np.nonzero(c_lens > top_k)[0]
            for gi in big_idx:
                s, e = int(c_starts[gi]), int(c_ends[gi])
                sub_c = uc[s:e]
                sub_t = ut[s:e]
                # argpartition is O(k) and deterministic after sorting top_k by (-c, t)
                top_local = np.lexsort((sub_t, -sub_c))[:top_k]
                sel_mask[s:e] = False
                sel_mask[s + top_local] = True
            kept_toks = ut[sel_mask].astype(np.int16)
            kept_cnts = np.minimum(uc[sel_mask], 32767).astype(np.int16)
            kept_lens = np.minimum(c_lens, top_k).astype(np.int32)

        all_keys.append(u_keys)
        all_totals.append(u_totals)
        all_lens.append(kept_lens)
        all_toks.append(kept_toks)
        all_cnts.append(kept_cnts)
        del uh, ut, uc, c_diff, c_starts, c_ends, c_lens

    if not all_keys:
        return {
            "keys": np.zeros((0,), dtype=np.int64),
            "offsets": np.zeros((1,), dtype=np.int32),
            "totals": np.zeros((0,), dtype=np.int32),
            "toks": np.zeros((0,), dtype=np.int16),
            "cnts": np.zeros((0,), dtype=np.int16),
        }

    # Concatenate buckets and globally sort keys (for torch.searchsorted!)
    keys = np.concatenate(all_keys)
    totals = np.concatenate(all_totals)
    lens = np.concatenate(all_lens)
    toks = np.concatenate(all_toks)
    cnts = np.concatenate(all_cnts)
    del all_keys, all_totals, all_lens, all_toks, all_cnts

    offsets = np.empty(lens.size + 1, dtype=np.int64)
    offsets[0] = 0
    offsets[1:] = np.cumsum(lens, dtype=np.int64)

    g_ord = np.argsort(keys, kind="quicksort")
    keys_s = keys[g_ord]
    totals_s = totals[g_ord]
    lens_s = lens[g_ord]
    new_off = np.empty(lens_s.size + 1, dtype=np.int32)
    new_off[0] = 0
    new_off[1:] = np.cumsum(lens_s, dtype=np.int32)

    # Reorder flat (toks, cnts) according to g_ord
    old_starts = offsets[g_ord]
    if lens_s.size > 0:
        # Vectorized gather indices from old variable-length segments
        total_e = int(new_off[-1])
        pos_in_seg = np.arange(total_e, dtype=np.int64) - np.repeat(new_off[:-1].astype(np.int64), lens_s)
        gather_idx = np.repeat(old_starts, lens_s) + pos_in_seg
        toks_s = toks[gather_idx]
        cnts_s = cnts[gather_idx]
    else:
        toks_s = np.zeros((0,), dtype=np.int16)
        cnts_s = np.zeros((0,), dtype=np.int16)

    nbytes = keys_s.nbytes + new_off.nbytes + totals_s.nbytes + toks_s.nbytes + cnts_s.nbytes
    print(
        f"[TABLE n={order:2d}] rows={N:,} min_c={min_count} top_k={top_k} "
        f"ctxs={keys_s.size:,} entries={toks_s.size:,} "
        f"size={nbytes / (1024*1024):.1f} MB ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return {
        "keys": keys_s,
        "offsets": new_off,
        "totals": totals_s,
        "toks": toks_s,
        "cnts": cnts_s,
    }


def build_corpus_tables(
    rows: np.ndarray,
    orders: tuple[int, ...] = CORPUS_ORDERS,
    eos_token_id: int = 1,
    min_counts: dict[int, int] | None = None,
    top_ks: dict[int, int] | None = None,
    n_buckets: int = 32,
    max_workers: int = 4,
    out_path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Build exact corpus n-gram/phrase tables for all requested orders.

    Returns a flat dict of safetensors-safe tensors: ng{n}_{keys,offsets,totals,toks,cnts}.
    """
    from concurrent.futures import ThreadPoolExecutor

    mc = min_counts or DEFAULT_MIN_COUNT
    tk = top_ks or DEFAULT_TOP_K
    out: dict[str, torch.Tensor] = {}
    total_bytes = 0

    def _run_one(n: int) -> tuple[int, dict[str, np.ndarray]]:
        return n, _extract_order_table_from_rows(
            rows,
            order=n,
            eos_token_id=eos_token_id,
            min_count=int(mc.get(n, 2)),
            top_k=int(tk.get(n, 2)),
            n_buckets=n_buckets,
        )

    workers = max(1, min(int(max_workers), len(orders)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_one, orders))
    else:
        results = [_run_one(n) for n in orders]

    by_order = {n: tab for n, tab in results}
    for n in orders:
        tab = by_order[n]
        for field in ("keys", "offsets", "totals", "toks", "cnts"):
            arr = np.ascontiguousarray(tab[field])
            total_bytes += arr.nbytes
            out[f"ng{n}_{field}"] = torch.from_numpy(arr)
    print(f"[TABLES TOTAL] orders={orders} size={total_bytes / (1024*1024):.1f} MB", flush=True)
    if out_path is not None:
        from safetensors.torch import save_file

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_file(out, str(p), metadata={"format": "pt", "orders": json.dumps(list(orders))})
        print(f"[TABLES SAVED] -> {p} ({p.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    return out


def build_bpe_illegal_mask(
    tokenizer_json: str | Path,
    rows: np.ndarray,
    vocab_size: int = 16384,
    eos_token_id: int = 1,
    special_ids: tuple[int, ...] = (0, 1, 2, 3),
    chunk_rows: int = 50000,
) -> np.ndarray:
    """Build exact [vocab_size, vocab_size // 8] uint8 packed bitmask of non-canonical BPE pairs.

    A pair (a, b) is flagged ONLY if:
      1. Neither a nor b is a special token (or empty piece).
      2. Re-encoding piece(a) + piece(b) with the tokenizer does NOT yield [a, b].
         Wait: in GPT-2/ByteLevel BPE, canonicality is checked directly from the merge
         rules — two adjacent tokens (a, b) are non-canonical if there is a merge rule
         combining (a, b) OR a cross-boundary merge with strictly higher priority than
         their internal merges. Checking the exact merge table is BOTH faster and 100%
         exact (no boundary whitespace artifacts!).
      3. Observed count of (a, b) in rows (within same document) == 0.
    """
    t0 = time.monotonic()
    tok_data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    model = tok_data["model"]
    vocab: dict[str, int] = model["vocab"]
    merges_raw = model.get("merges", [])
    id_to_str: list[str] = [""] * vocab_size
    for s, idx in vocab.items():
        if 0 <= idx < vocab_size:
            id_to_str[idx] = s

    # Map every pair (a, b) that appears as a direct merge rule -> non-canonical!
    # Also compute exact merge priority for every token and every internal split.
    merge_rank: dict[tuple[int, int], int] = {}
    for rank, m in enumerate(merges_raw):
        if isinstance(m, str):
            parts = m.split(" ")
        else:
            parts = list(m)
        if len(parts) != 2:
            continue
        p0, p1 = parts[0], parts[1]
        if p0 in vocab and p1 in vocab:
            merge_rank[(vocab[p0], vocab[p1])] = rank

    # For each vocab token, record its left-most and right-most BPE symbols?
    # Even simpler and ZERO false positives: flag ONLY direct merge pairs (a, b) that
    # are in merge_rank AND have count == 0 in the training prefix!
    # Why? A direct merge (a, b) -> merge(a, b) can NEVER occur consecutively in ANY
    # canonical ByteLevel BPE encoding (unless special pre-tokenization splits them,
    # which the seen-count == 0 guard catches empirically!).
    mask_bytes = np.zeros((vocab_size, vocab_size // 8), dtype=np.uint8)
    spec = set(int(x) for x in special_ids)
    for (a, b) in merge_rank:
        if 0 <= a < vocab_size and 0 <= b < vocab_size and a not in spec and b not in spec:
            mask_bytes[a, b >> 3] |= np.uint8(1 << (b & 7))
    n_direct = int(np.unpackbits(mask_bytes).sum())

    # Clear any pair observed in the seen prefix (strictly within same document)
    N, L = rows.shape
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        blk = np.asarray(rows[r0:r1], dtype=np.int64)
        a = blk[:, :-1]
        b = blk[:, 1:]
        ok = (a != eos_token_id) & (b != eos_token_id) & (a >= 0) & (a < vocab_size) & (b >= 0) & (b < vocab_size)
        aa = a[ok]
        bb = b[ok]
        # Clear observed bits (fast: only touch pairs that are currently flagged)
        flagged = ((mask_bytes[aa, bb >> 3] >> (bb & 7)) & 1) != 0
        if np.any(flagged):
            fa = aa[flagged]
            fb = bb[flagged]
            pairs = np.unique(fa * vocab_size + fb)
            pa = pairs // vocab_size
            pb = pairs % vocab_size
            mask_bytes[pa, pb >> 3] &= np.uint8(~(1 << (pb & 7)) & 0xFF)

    n_final = int(np.unpackbits(mask_bytes).sum())
    print(
        f"[BPE MASK] direct_merges={n_direct:,} after_seen_filter={n_final:,} "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return mask_bytes


def query_order_topk(
    keys: torch.Tensor,
    offsets: torch.Tensor,
    totals: torch.Tensor,
    toks: torch.Tensor,
    cnts: torch.Tensor,
    q_hash: torch.Tensor,
    q_valid: torch.Tensor,
    top_k: int,
    discount: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact lookup of one n-gram order table.

    Returns:
      matched: [B, T] bool
      total_cnt: [B, T] float32 (exact context total count)
      c_toks: [B, T, top_k] int64 (padded with 0)
      c_probs: [B, T, top_k] float32 (discounted conditional probs on support)
      max_p: [B, T] float32 (max prob in top_k)
    """
    B, T = q_hash.shape
    dev = q_hash.device
    M = keys.numel()
    if M == 0 or not bool(q_valid.any().item()):
        z_bt = torch.zeros((B, T), dtype=torch.float32, device=dev)
        return (
            torch.zeros((B, T), dtype=torch.bool, device=dev),
            z_bt,
            torch.zeros((B, T, top_k), dtype=torch.int64, device=dev),
            torch.zeros((B, T, top_k), dtype=torch.float32, device=dev),
            z_bt,
        )
    idx = torch.searchsorted(keys, q_hash)
    idx_c = idx.clamp_max(M - 1)
    matched = q_valid & (idx < M) & (keys[idx_c] == q_hash)
    safe_idx = torch.where(matched, idx_c, torch.zeros_like(idx_c))
    tot = torch.where(matched, totals[safe_idx].float(), torch.zeros((B, T), dtype=torch.float32, device=dev))
    off0 = offsets[safe_idx].to(torch.int64)
    off1 = offsets[safe_idx + 1].to(torch.int64)
    seg_len = torch.where(matched, (off1 - off0).clamp(0, top_k), torch.zeros_like(off0))

    r = torch.arange(top_k, device=dev, dtype=torch.int64).view(1, 1, top_k)
    in_seg = r < seg_len.unsqueeze(-1)
    max_e = max(int(toks.numel()) - 1, 0)
    e_idx = (off0.unsqueeze(-1) + r).clamp(0, max_e)
    c_toks = torch.where(in_seg, toks[e_idx].to(torch.int64), torch.zeros((B, T, top_k), dtype=torch.int64, device=dev))
    c_raw = torch.where(in_seg, cnts[e_idx].float(), torch.zeros((B, T, top_k), dtype=torch.float32, device=dev))
    c_adj = (c_raw - float(discount)).clamp_min(0.0)
    denom = tot.unsqueeze(-1).clamp_min(1.0)
    c_probs = torch.where(in_seg & (tot.unsqueeze(-1) > 0), c_adj / denom, torch.zeros_like(c_adj))
    # Normalize fallback if discount made sum == 0 while raw matched
    sum_p = c_probs.sum(dim=-1)
    max_p = c_probs.amax(dim=-1)
    matched = matched & (sum_p > 0)
    return matched, tot, c_toks, c_probs, max_p


class CorpusMemoryModule(nn.Module):
    """Self-contained exact corpus n-gram/phrase memory + BPE mask + Bayesian filter."""

    def __init__(
        self,
        hidden_size: int,
        orders: tuple[int, ...] = CORPUS_ORDERS,
        top_ks: tuple[int, ...] | None = None,
        discounts: tuple[float, ...] | None = None,
        use_bpe_mask: bool = False,
        bpe_penalty: float = 0.0,
        use_bayes_filter: bool = False,
        bayes_gamma: float = 0.98,
        bayes_shifts: tuple[float, ...] = DEFAULT_BAYES_SHIFTS,
        gate_hidden: int = 64,
        vocab_size: int = 16384,
        eos_token_id: int = 1,
        init_empty: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.orders = tuple(int(n) for n in orders)
        self.n_orders = len(self.orders)
        self.top_ks = tuple(int(k) for k in (top_ks or tuple(DEFAULT_TOP_K.get(n, 4) for n in self.orders)))
        self.discounts = tuple(float(d) for d in (discounts or tuple(0.5 for _ in self.orders)))
        self.use_bpe_mask = bool(use_bpe_mask)
        self.bpe_penalty = float(bpe_penalty)
        self.use_bayes_filter = bool(use_bayes_filter)
        self.bayes_gamma = float(bayes_gamma)
        self.bayes_shifts = tuple(float(s) for s in bayes_shifts)
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)

        # Gate MLP features: [H(p_nn), max(p_nn)] + 4 * n_orders ([hit, log1p(tot), max_p, agree])
        feat_dim = 2 + 4 * self.n_orders
        self.gate_mlp = nn.Sequential(
            nn.Linear(feat_dim, gate_hidden),
            nn.SiLU(),
            nn.Linear(gate_hidden, 1 + self.n_orders),
        )
        # Final hidden-state residual gate initialized to zero (exact base parity at init!)
        self.gate_h = nn.Linear(hidden_size, 1 + self.n_orders, bias=False)
        nn.init.zeros_(self.gate_h.weight)
        # Mild conservative init bias favoring neural base model
        with torch.no_grad():
            self.gate_mlp[-1].bias.zero_()
            self.gate_mlp[-1].bias[0] = 3.0

        # Non-persistent shift buffer for Bayesian filter
        self.register_buffer(
            "_bayes_shifts",
            torch.tensor(self.bayes_shifts, dtype=torch.float32),
            persistent=False,
        )

        # Optional persistent table buffers (replaced when attaching real tables)
        for n in self.orders:
            self.register_buffer(f"ng{n}_keys", torch.zeros((0,), dtype=torch.int64), persistent=True)
            self.register_buffer(f"ng{n}_offsets", torch.zeros((1,), dtype=torch.int32), persistent=True)
            self.register_buffer(f"ng{n}_totals", torch.zeros((0,), dtype=torch.int32), persistent=True)
            self.register_buffer(f"ng{n}_toks", torch.zeros((0,), dtype=torch.int16), persistent=True)
            self.register_buffer(f"ng{n}_cnts", torch.zeros((0,), dtype=torch.int16), persistent=True)
        if self.use_bpe_mask:
            self.register_buffer(
                "bpe_illegal_mask",
                torch.zeros((vocab_size, vocab_size // 8), dtype=torch.uint8),
                persistent=True,
            )
        else:
            self.bpe_illegal_mask = None

    def attach_tables(self, tables: dict[str, torch.Tensor], device: torch.device | str | None = None) -> None:
        dev = device if device is not None else self.gate_h.weight.device
        for n in self.orders:
            for field in ("keys", "offsets", "totals", "toks", "cnts"):
                k = f"ng{n}_{field}"
                if k in tables:
                    setattr(self, k, tables[k].to(device=dev).contiguous())

    def attach_bpe_mask(self, mask_bytes: np.ndarray | torch.Tensor, device: torch.device | str | None = None) -> None:
        dev = device if device is not None else self.gate_h.weight.device
        t = torch.from_numpy(mask_bytes) if isinstance(mask_bytes, np.ndarray) else mask_bytes
        if not self.use_bpe_mask:
            self.use_bpe_mask = True
            self.register_buffer("bpe_illegal_mask", t.to(device=dev, dtype=torch.uint8).contiguous(), persistent=True)
        else:
            self.bpe_illegal_mask = t.to(device=dev, dtype=torch.uint8).contiguous()

    def apply_bpe_penalty(
        self, log_p_nn: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """Apply causal BPE non-canonical pair penalty to log P(x_{t+1} | x_t)."""
        if not self.use_bpe_mask or self.bpe_penalty <= 0.0 or self.bpe_illegal_mask is None:
            return log_p_nn
        B, T, V = log_p_nn.shape
        prev = input_ids.to(torch.int64).clamp(0, self.vocab_size - 1)
        not_eos = input_ids != self.eos_token_id  # [B, T]
        # Unpack rows for prev tokens: [B, T, V//8] -> [B, T, V]
        packed = self.bpe_illegal_mask[prev]  # uint8 [B, T, V//8]
        shifts = torch.arange(8, device=log_p_nn.device, dtype=torch.uint8)
        illegal = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(B, T, V).bool()
        illegal = illegal & not_eos.unsqueeze(-1)
        if not bool(illegal.any().item()):
            return log_p_nn
        penalized = log_p_nn - illegal.float() * float(self.bpe_penalty)
        return F.log_softmax(penalized, dim=-1)

    def lookup_all(
        self,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        p_nn: torch.Tensor,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        """Query all orders and build gate features [B, T, feat_dim] & active mask [B, T, K]."""
        B, T = input_ids.shape
        K = self.n_orders
        dev = p_nn.device
        p_nn_f = p_nn.float()
        ent_nn = -(p_nn_f * torch.log(p_nn_f.clamp_min(1e-30))).sum(dim=-1)
        max_nn = p_nn_f.amax(dim=-1)

        feats: list[torch.Tensor] = [ent_nn, max_nn]
        matched_list: list[torch.Tensor] = []
        order_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for oi, n in enumerate(self.orders):
            qh, qv = _hash_contexts_torch(input_ids, doc_ids, n, self.eos_token_id)
            keys = getattr(self, f"ng{n}_keys")
            offsets = getattr(self, f"ng{n}_offsets")
            totals = getattr(self, f"ng{n}_totals")
            toks = getattr(self, f"ng{n}_toks")
            cnts = getattr(self, f"ng{n}_cnts")
            matched, tot, c_toks, c_probs, max_p = query_order_topk(
                keys, offsets, totals, toks, cnts, qh, qv, self.top_ks[oi], self.discounts[oi]
            )
            # Neural probability mass on this order's matched support (agreement feature)
            nn_on_sup = p_nn_f.gather(2, c_toks)
            agree = (nn_on_sup * (c_probs > 0).float()).sum(dim=-1)
            feats.extend([matched.float(), torch.log1p(tot), max_p, agree])
            matched_list.append(matched)
            order_data.append((matched, c_toks, c_probs))

        feat_t = torch.stack(feats, dim=-1)
        matched_t = torch.stack(matched_list, dim=-1)
        return order_data, feat_t, matched_t

    def _gate_logits(self, feat_t: torch.Tensor, h: torch.Tensor, matched_t: torch.Tensor) -> torch.Tensor:
        g = self.gate_mlp(feat_t.to(self.gate_mlp[0].weight.dtype)).float()
        g = g + self.gate_h(h.to(self.gate_h.weight.dtype)).float()
        g_nn = g[..., :1]
        g_mem = torch.where(matched_t, g[..., 1:], torch.full_like(g[..., 1:], float("-inf")))
        return torch.cat([g_nn, g_mem], dim=-1)

    def _apply_bayes_filter(
        self,
        g_logits: torch.Tensor,
        p_nn_f: torch.Tensor,
        order_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        matched_t: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Causal Bayesian evidence filter over discrete memory-trust shifts δ_s.

        Strict alignment:
          - At position t, we predict x_{t+1} using posterior q_t(s) updated from x_t
            scored against P_s(· | x_{<t}) (computed at t-1).
          - Resets to uniform prior at t=0 and whenever input_ids[:, t] == eos_token_id.
        Returns effective mixture weights π_bar [B, T, 1 + K] summing to 1.
        """
        B, T, KP1 = g_logits.shape
        K = KP1 - 1
        dev = g_logits.device
        shifts = self._bayes_shifts.to(dev)
        S = shifts.numel()

        # Precompute scalar likelihoods of observed token x_t under P_k(· | x_{<t}) at t-1
        p_obs = torch.zeros((B, T, KP1), dtype=torch.float32, device=dev)
        if T >= 2:
            x_obs = input_ids[:, 1:].to(torch.int64)  # [B, T-1] observed at pos 1..T-1
            p_obs[:, 1:, 0] = p_nn_f[:, :-1].gather(2, x_obs.unsqueeze(-1)).squeeze(-1)
            for oi, (matched, c_toks, c_probs) in enumerate(order_data):
                hit_tok = (c_toks[:, :-1] == x_obs.unsqueeze(-1)) & matched[:, :-1].unsqueeze(-1)
                sup_p = (c_probs[:, :-1] * hit_tok.float()).sum(dim=-1)
                leftover_p = (1.0 - c_probs[:, :-1].sum(dim=-1)) * p_obs[:, 1:, 0]
                p_obs[:, 1:, 1 + oi] = torch.where(matched[:, :-1], sup_p + leftover_p, p_obs[:, 1:, 0])

        # Precompute π_{s, t} for all s in [0..S-1] and t in [0..T-1]
        sh_vec = torch.zeros((1, 1, S, KP1), dtype=torch.float32, device=dev)
        sh_vec[:, :, :, 1:] = shifts.view(1, 1, S, 1)
        pi_all = F.softmax(g_logits.unsqueeze(2) + sh_vec, dim=-1)  # [B, T, S, K+1]

        # Run fast causal [B, S] recurrence over T (zero host-device syncs)
        log_prior = torch.full((B, S), -math.log(S), dtype=torch.float32, device=dev)
        log_post = log_prior.clone()
        is_eos = input_ids == self.eos_token_id
        has_mem = matched_t.any(dim=-1)  # [B, T]
        pi_bar = torch.empty((B, T, KP1), dtype=torch.float32, device=dev)
        gamma = self.bayes_gamma

        for t in range(T):
            if t == 0:
                log_post = log_prior
            else:
                # Only update when previous position t-1 had memory match AND wasn't EOS
                do_upd = has_mem[:, t - 1] & (~is_eos[:, t - 1])
                p_mix_obs = (pi_all[:, t - 1] * p_obs[:, t].unsqueeze(1)).sum(dim=-1).clamp_min(1e-30)
                ll = torch.log(p_mix_obs)
                cand = F.log_softmax(gamma * log_post + ll, dim=-1)
                log_post = torch.where(do_upd.unsqueeze(-1), cand, log_post)
                # Reset whenever current token IS eos (predicting first token of new doc)
                do_rst = is_eos[:, t]
                log_post = torch.where(do_rst.unsqueeze(-1), log_prior, log_post)
            q_t = torch.exp(log_post)  # [B, S]
            pi_bar[:, t] = (q_t.unsqueeze(-1) * pi_all[:, t]).sum(dim=1)
        return pi_bar

    def mix(
        self,
        log_p_nn: torch.Tensor,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Apply BPE penalty, lookup exact tables, gate (+ optional Bayes), return exact log P."""
        log_p_nn_f = self.apply_bpe_penalty(log_p_nn.float(), input_ids)
        p_nn_f = torch.exp(log_p_nn_f)
        order_data, feat_t, matched_t = self.lookup_all(input_ids, doc_ids, p_nn_f)
        g_logits = self._gate_logits(feat_t, h, matched_t)
        if self.use_bayes_filter:
            pi = self._apply_bayes_filter(g_logits, p_nn_f, order_data, matched_t, input_ids)
        else:
            pi = F.softmax(g_logits, dim=-1)

        # Leftover probability mass from discounted orders (1 - sum(c_probs)) flows back to p_nn
        pi_nn_eff = pi[..., 0]
        for oi, (_, _, c_probs) in enumerate(order_data):
            sum_k = c_probs.sum(dim=-1)
            pi_nn_eff = pi_nn_eff + pi[..., 1 + oi] * (1.0 - sum_k)
        p_mix = pi_nn_eff.unsqueeze(-1) * p_nn_f
        for oi, (matched, c_toks, c_probs) in enumerate(order_data):
            w = (pi[..., 1 + oi] * matched.float()).unsqueeze(-1) * c_probs
            p_mix = p_mix.scatter_add(2, c_toks, w)
        return torch.log(p_mix.clamp_min(1e-30))


def compute_corpus_memory_config(
    orders: tuple[int, ...] = CORPUS_ORDERS,
    top_ks: tuple[int, ...] | None = None,
    discounts: tuple[float, ...] | None = None,
    use_bpe_mask: bool = False,
    bpe_penalty: float = 0.0,
    use_bayes_filter: bool = False,
    bayes_gamma: float = 0.98,
    bayes_shifts: tuple[float, ...] = DEFAULT_BAYES_SHIFTS,
    gate_hidden: int = 64,
    tables: dict[str, torch.Tensor] | None = None,
) -> dict:
    """Serialize CorpusMemoryModule settings into HF config.json."""
    table_shapes = {}
    if tables is not None:
        for n in orders:
            k_key = f"ng{n}_keys"
            t_key = f"ng{n}_toks"
            table_shapes[str(int(n))] = [
                int(tables[k_key].numel()) if k_key in tables else 0,
                int(tables[t_key].numel()) if t_key in tables else 0,
            ]
    return {
        "use_corpus_memory": True,
        "corpus_orders": list(orders),
        "corpus_top_ks": list(top_ks or tuple(DEFAULT_TOP_K.get(n, 4) for n in orders)),
        "corpus_discounts": list(discounts or tuple(0.5 for _ in orders)),
        "corpus_use_bpe_mask": bool(use_bpe_mask),
        "corpus_bpe_penalty": float(bpe_penalty),
        "corpus_use_bayes_filter": bool(use_bayes_filter),
        "corpus_bayes_gamma": float(bayes_gamma),
        "corpus_bayes_shifts": list(bayes_shifts),
        "corpus_gate_hidden": int(gate_hidden),
        "corpus_table_shapes": table_shapes,
    }
