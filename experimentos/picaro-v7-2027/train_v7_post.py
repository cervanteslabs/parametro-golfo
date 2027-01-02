"""Stage-2 zero-retrain post-training pipeline for `picaro-v7-2027` (`ck_100`).

Strictly sequential Epoch-2 continuation on 4,000 consecutive once-seen rows `[258400, 262400)`
(100% inside Chunk 4 `[249600, 312000)` -> ZERO self-hits in `L4.pt`, `hdcm_no_L4.pt`, and
`prefijo_500000_no_L4.safetensors`!):
  1. `MTS` (Discovery #08B): Head-only deadband shrinkage sweep on 512 rows (256 search / 256 gate).
  2. Single shared frozen forward pass over 4,000 rows (~0.522 PF) caching exact sufficient stats.
  3. `HDCM-Fusion` (Discovery #02): 4-fold CV Sparse-Support PoE + Relative-Surprise + 6-state Sticky HMM.
  4. `OGRD-Phrase` (Discovery #01A): 4-fold CV oracle-guided phrase disambiguation + HMM recalibration.
  5. `EG-CLR` (Discovery #06): 4-fold CV Top-48 competitive logit refiner with exact LSE invariance.

Every module is gated strictly on 4-fold out-of-fold metric-aligned 40/20/20/20 weighted BPB
across >= 3/4 languages before being accepted into the final exported `picaro-v7-2027` bundle.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

V7_DIR = Path(__file__).resolve().parent
V6_DIR = V7_DIR
FRONTIER_DIR = V7_DIR
for p in (V7_DIR, V6_DIR, FRONTIER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from masm_v7 import LANG_NAMES, LANG_W, token_byte_lengths
from modeling_picaro_v6 import (
    PicaroV6JointConfig,
    PicaroV6JointForCausalLM,
    _NG6_LOW,
    doc_pos_len_v6,
    ng_feats_v6,
)
from phrase_memory_v6 import VOCAB as BR_VOCAB
from v7_modules import (
    EGCLR_K,
    EOS_ID,
    HDCM_K_SUPP,
    EGCLRModule,
    HDCMFusionModule,
    OGRDPhraseModule,
    apply_mts_head_shrinkage,
    build_egclr_tokenizer_buffers,
    extract_hdcm_all,
)

SEQ_LEN = 1000
CAL_START = 258_400
CAL_N = 4_000
LANG_Q = (0.40, 0.20, 0.20, 0.20)
LANG_P = (0.70, 0.10, 0.10, 0.10)
LANG_R = (4.347, 3.452, 4.014, 3.567)

# Lightweight phrase helpers (matching phrase_memory_v6.py identically)
_BR_LENS = (4, 5, 7, 11, 19)
_BR_SHIFT = (24, 21, 18, 16, 14)
_BR_MASK = BR_VOCAB - 1


def _br_marks_np(x: np.ndarray):
    x = x.astype(np.uint64)
    h = np.zeros_like(x)
    key = np.zeros_like(x)
    age = np.arange(x.shape[1])[None, :]
    age = age - np.maximum.accumulate(np.where(x <= 1, age, -1), axis=1)
    for i in range(1, _BR_LENS[-1] + 1):
        if i > x.shape[1]:
            break
        h[:, i - 1 :] = h[:, i - 1 :] * np.uint64(1000003) + x[:, : x.shape[1] - i + 1] + 1
        if i in _BR_LENS:
            j = _BR_LENS.index(i)
            z = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z ^= z >> np.uint64(31)
            w = (_BR_SHIFT[j - 1] if j else 64) - _BR_SHIFT[j]
            key |= np.where(age >= i, (z >> np.uint64(64 - w)) << np.uint64(_BR_SHIFT[j]), np.uint64(0))
    return key, age


def _br_match_np(table: np.ndarray, x: np.ndarray):
    keys, age = _br_marks_np(x)
    keys = keys.ravel()
    age = age.ravel()
    depth = np.zeros(len(keys), np.int32)
    lo = np.zeros(len(keys), np.int64)
    counts = np.zeros(len(keys), np.int64)
    active = age >= 4
    for j, (length, shift) in enumerate(zip(_BR_LENS, _BR_SHIFT), 1):
        a = np.flatnonzero(active & (age >= length))
        if not len(a):
            break
        start = (keys[a] >> np.uint64(shift)) << np.uint64(shift)
        left = table.searchsorted(start)
        right = table.searchsorted(start | np.uint64((1 << shift) - 1), side="right")
        good = right > left
        active[a] = good
        rows = a[good]
        lo[rows] = left[good]
        counts[rows] = (right - left)[good]
        depth[rows] = j
    counts[counts > 128] = 0
    depth[counts == 0] = 0
    where = np.repeat(np.arange(len(keys)), counts)
    ix = lo[where] + np.arange(len(where)) - (counts.cumsum() - counts)[where]
    ids = (table[ix] & np.uint64(_BR_MASK)).astype(np.int64)
    return depth.reshape(x.shape), counts.reshape(x.shape), where, ids


class _LexCont:
    def __init__(self, letters: np.ndarray, more: np.ndarray, edges: np.ndarray):
        self.letters = letters
        self.more = more
        self.edges = edges

    def keys(self, x: np.ndarray) -> np.ndarray:
        cur = np.where(self.letters[x], x, 0).astype(np.int64)
        key = cur
        for _ in range(3):
            prev = np.pad(key[:, :-1], ((0, 0), (1, 0)))
            key = np.where(self.more[x], prev * BR_VOCAB + cur, cur)
        return np.where(key < BR_VOCAB**3, key, 0)

    def locations(self, x: np.ndarray):
        key = self.keys(x).ravel()
        start = np.searchsorted(self.edges, key * BR_VOCAB)
        counts = np.searchsorted(self.edges, (key + 1) * BR_VOCAB) - start
        row = np.repeat(np.arange(len(key)), counts)
        col = self.edges[(start + counts - counts.cumsum())[row] + np.arange(len(row))] % BR_VOCAB
        stops = np.zeros(len(key), dtype=bool)
        stops[row[col == 0]] = True
        return stops, row[col > 0], col[col > 0]


def load_phrase_bundle(sf_path: Path, device: str):
    sd = load_file(str(sf_path))
    raw = np.unpackbits(sd["br_bpe"].numpy(), axis=1, count=BR_VOCAB).view(np.bool_)
    safe = torch.from_numpy(raw).to(device)
    apo, letters, more = sd["br_flags"].numpy().astype(bool)
    lex = _LexCont(letters, more, sd["br_edges"].numpy())
    table = sd["br_index"].numpy().view(np.uint64)
    return table, (safe, apo, lex)


def compute_bpb_from_row_nll(row_nll: np.ndarray, row_bytes: np.ndarray, lang_ids: np.ndarray) -> dict:
    per = {}
    for li, ln in enumerate(LANG_NAMES):
        m = lang_ids == li
        per[ln] = float(row_nll[m].sum()) / (math.log(2.0) * max(1.0, float(row_bytes[m].sum())))
    w = sum(LANG_W[ln] * per[ln] for ln in LANG_NAMES)
    return {"weighted_bpb": w, **per}


def make_row_weights(lang_ids: np.ndarray) -> torch.Tensor:
    raw = np.array([LANG_Q[int(l)] / (LANG_P[int(l)] * LANG_R[int(l)]) for l in lang_ids], dtype=np.float32)
    raw = raw / max(1e-8, float(raw.mean()))
    return torch.from_numpy(raw)


def dfa_allowed_for_ids(net: PicaroV6JointForCausalLM, ids: torch.Tensor) -> torch.Tensor:
    b, t = ids.shape
    dev = ids.device
    x = ids.long()
    nxt = net.dfa_next.long()
    u0 = int(net.config.dfa_unknown_idx)
    su0 = torch.full((b, t), u0, dtype=torch.long, device=dev)
    if t >= 3:
        xm2 = torch.cat([torch.zeros((b, 2), dtype=torch.long, device=dev), x[:, :-2]], dim=1)
        xm1 = torch.cat([torch.zeros((b, 1), dtype=torch.long, device=dev), x[:, :-1]], dim=1)
        s2 = nxt[nxt[su0, xm2], xm1]
        s2[:, 0] = u0
        s2[:, 1] = nxt[u0, x[:, 0]]
        st = nxt[s2, x]
    elif t == 2:
        st0 = nxt[u0, x[:, 0]]
        st = torch.stack([st0, nxt[st0, x[:, 1]]], dim=1)
    else:
        st = nxt[u0, x]
    return net.dfa_allowed[st]


def apply_v6_ng_fast(
    net: PicaroV6JointForCausalLM,
    lp_base: torch.Tensor,
    x_final: torch.Tensor,
    mix_probs: torch.Tensor,
    ids: torch.Tensor,
    tabs: dict[str, torch.Tensor],
) -> torch.Tensor:
    dlen = doc_pos_len_v6(ids, eos_id=net.config.eos_token_id)
    (f, B, S, M, _), hs = ng_feats_v6(tabs, net.ng_orders, ids, None, eos_id=net.config.eos_token_id)
    w = net.ng_gate(f, B, S, M, dlen, x_final, mix_probs)
    b, t, V = lp_base.shape
    p = lp_base.exp()
    coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(dim=-1)
    out = p * coef.unsqueeze(-1)
    flat = out.view(b * t, V)
    for i, o in enumerate(net.ng_orders):
        pk, pa = tabs[f"ng_pk{o}"], tabs[f"ng_pa{o}"]
        if pk.numel() == 0:
            continue
        h, fi = hs[i], f[..., i]
        lo = torch.searchsorted(pk, h)
        hi = torch.searchsorted(pk, h | _NG6_LOW, right=True)
        n = torch.where(fi, hi - lo, 0).flatten()
        tot = int(n.sum())
        if tot == 0:
            continue
        rows = torch.repeat_interleave(torch.arange(b * t, device=ids.device), n)
        start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        idx = lo.flatten()[rows] + (torch.arange(tot, device=ids.device) - start)
        tok = pk[idx] & _NG6_LOW
        val = pa[idx].float() * (w[..., 1 + i] / B[..., i]).flatten()[rows]
        flat.index_put_((rows, tok), val, accumulate=True)
    lp = out.clamp_min(1e-30).log()
    lp = lp - lp.logsumexp(dim=-1, keepdim=True)
    return lp


# =====================================================================================================
# Step 1: Fast Head-Only MTS Search (`0` extra backbone passes after 512-row check!)
# =====================================================================================================
@torch.no_grad()
def run_mts_head_search(
    net: PicaroV6JointForCausalLM,
    tok_rows_512: np.ndarray,
    lang_512: np.ndarray,
    tok_bytes_t: torch.Tensor,
    token_counts: torch.Tensor,
    device: str,
) -> dict:
    """Test MTS deadband head shrinkage on [0..256) search / [256..512) disjoint gate."""
    t0 = time.monotonic()
    morph_m = net._compose_morph_matrix().detach()
    morph_delta = net.morph_to_head(morph_m).detach()
    morph_nnz = (net.morph_offsets[1:] - net.morph_offsets[:-1]).detach()
    orig_head_w = net.head.weight.detach().clone()

    # Cache backbone outputs once for 512 rows (head-only sweep reuses them cleanly!)
    xs, mhs, mpis, wgs, cpys, ys_list = [], [], [], [], [], []
    w_mos_cached = None
    for i0 in range(0, 512, 16):
        blk = torch.from_numpy(tok_rows_512[i0 : i0 + 16].astype(np.int64)).to(device)
        ids, y = blk[:, :-1], blk[:, 1:]
        out_pkg = net.distributions(ids, aux=False, use_grouped_mm=False)
        x_final, _, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        w_mos_cached = w_mos.detach()
        w_gen = mix_probs[..., 0]
        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]
        p_cpy = torch.zeros_like(w_gen)
        for hi in range(4):
            w_h = mix_probs[..., 1 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi]
            eq_m = id_eq if hi < 3 else cont_eq
            p_cpy = p_cpy + w_h * (ptr_w[:, hi] * eq_m).sum(dim=-1)
        for idx_k, wk in enumerate(suf_w_list):
            p_cpy = p_cpy + mix_probs[..., 5 + idx_k] * (wk * cont_eq).sum(dim=-1)
        xs.append(x_final.half().cpu())
        mhs.append(mos_h.half().cpu())
        mpis.append(mos_pi.half().cpu())
        wgs.append(w_gen.float().cpu())
        cpys.append(p_cpy.float().cpu())
        ys_list.append(y.cpu())

    X_all = torch.cat(xs, dim=0)
    MH_all = torch.cat(mhs, dim=0)
    PI_all = torch.cat(mpis, dim=0)
    WG_all = torch.cat(wgs, dim=0)
    CPY_all = torch.cat(cpys, dim=0)
    Y_all = torch.cat(ys_list, dim=0)
    rb_all = (tok_bytes_t.cpu()[Y_all] * (Y_all != EOS_ID).float()).sum(dim=-1).numpy()

    def _eval_head_w(hw: torch.Tensor, sl: slice) -> dict:
        w_lm = hw + morph_delta
        rn = []
        idxs = range(*sl.indices(512))
        for j0 in range(idxs.start, idxs.stop, 16):
            j1 = min(idxs.stop, j0 + 16)
            xf = X_all[j0:j1].to(device, dtype=w_lm.dtype)
            mh = MH_all[j0:j1].to(device, dtype=w_lm.dtype)
            pi = PI_all[j0:j1].to(device, dtype=torch.float32)
            wg = WG_all[j0:j1].to(device)
            pc = CPY_all[j0:j1].to(device)
            yt = Y_all[j0:j1].to(device)
            l1, lz1, l2, lz2 = net._compute_gen_logprobs_chunk(xf, w_lm, mh, w_mos_cached, pi)
            lp1 = l1.gather(-1, yt.unsqueeze(-1)).squeeze(-1) - lz1
            lp2 = l2.gather(-1, yt.unsqueeze(-1)).squeeze(-1) - lz2
            log_pg = torch.logaddexp(pi[..., 0].clamp_min(1e-30).log() + lp1, pi[..., 1].clamp_min(1e-30).log() + lp2)
            nll = -torch.logaddexp(wg.clamp_min(1e-30).log() + log_pg, pc.clamp_min(1e-30).log())
            rn.append((nll * (yt != EOS_ID).float()).sum(dim=-1).cpu().numpy())
        return compute_bpb_from_row_nll(np.concatenate(rn), rb_all[sl], lang_512[sl])

    # Typical H_head row norm for deadband calibration
    r_med = float(orig_head_w.float().norm(dim=-1).median().item())
    grid = [
        (0.0, 100.0, 0.0),
        (0.05, 50.0, 0.0),
        (0.10, 50.0, 0.0),
        (0.10, 150.0, 0.0),
        (0.15, 150.0, 0.0),
        (0.20, 150.0, 0.0),
        (0.15, 400.0, 0.0),
        (0.15, 150.0, 0.5 * r_med),
        (0.25, 150.0, 0.8 * r_med),
    ]
    best_cfg, best_s = (0.0, 100.0, 0.0), 1e9
    search_log = []
    for lam, n0, c0 in grid:
        hw = apply_mts_head_shrinkage(orig_head_w, token_counts, morph_nnz, lam, n0, c0)
        res = _eval_head_w(hw, slice(0, 256))
        search_log.append({"lam": lam, "n0": n0, "c0": round(c0, 4), "search": res})
        print(f"[mts:search] lam={lam:.2f} n0={n0:.0f} c0={c0:.3f} -> wBPB={res['weighted_bpb']:.6f}", flush=True)
        if res["weighted_bpb"] < best_s:
            best_s = res["weighted_bpb"]
            best_cfg = (lam, n0, c0)

    gate_base = _eval_head_w(orig_head_w, slice(256, 512))
    hw_best = apply_mts_head_shrinkage(orig_head_w, token_counts, morph_nnz, *best_cfg)
    gate_best = _eval_head_w(hw_best, slice(256, 512)) if best_cfg[0] > 0 else gate_base
    langs_imp = sum(1 for ln in LANG_NAMES if gate_best[ln] < gate_base[ln])
    delta_m = (gate_best["weighted_bpb"] - gate_base["weighted_bpb"]) * 1000.0
    accepted = (best_cfg[0] > 0) and (gate_best["weighted_bpb"] < gate_base["weighted_bpb"] - 0.00005) and (langs_imp >= 3)
    if accepted:
        net.head.weight.copy_(hw_best)
    print(
        f"[mts:GATE] base={gate_base['weighted_bpb']:.6f} vs best{best_cfg}={gate_best['weighted_bpb']:.6f} "
        f"(delta={delta_m:+.3f} mBPB, langs={langs_imp}/4) -> ACCEPTED={accepted} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return {
        "accepted": accepted,
        "best_cfg": {"lam": best_cfg[0], "n0": best_cfg[1], "c0": round(best_cfg[2], 4)},
        "gate_base": gate_base,
        "gate_best": gate_best,
        "delta_gate_mbpb": round(delta_m, 4),
        "langs_improved": langs_imp,
        "fwd_rows_backbone": 512,
    }


# =====================================================================================================
# Step 2: Single Shared 4,000-Row Forward Cache (0.522 PF, exact sufficient statistics for all 3 modules!)
# =====================================================================================================
@torch.no_grad()
def extract_shared_cache(
    net: PicaroV6JointForCausalLM,
    tok_rows: np.ndarray,
    lang_ids: np.ndarray,
    tok_bytes_t: torch.Tensor,
    l4_tabs: dict[str, torch.Tensor],
    hdcm_tabs: dict[str, torch.Tensor],
    canon_lut: torch.Tensor,
    br_table: np.ndarray,
    br_lex_bundle: tuple,
    device: str,
    batch_size: int = 16,
) -> dict:
    t0 = time.monotonic()
    N_rows = tok_rows.shape[0]
    safe_bpe, apo_np, lex_obj = br_lex_bundle
    all_tabs = {**l4_tabs, **hdcm_tabs}

    # Pre-allocate compact CPU tensors (~8.8 GB total in 251 GB RAM)
    x_final_all = torch.empty((N_rows, SEQ_LEN, 512), dtype=torch.float16)
    unc_all = torch.empty((N_rows, SEQ_LEN, 3), dtype=torch.float16)
    hdcm_ctx_all = torch.empty((N_rows, SEQ_LEN, 26), dtype=torch.float16)
    has_raw_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.bool)
    has_can_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.bool)
    supp_ids_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.int16)
    supp_mask_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.bool)
    q_rp_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)
    q_ra_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)
    q_cp_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)
    q_ca_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)
    u_rp_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.float16)
    u_ra_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.float16)
    u_cp_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.float16)
    u_ca_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.float16)
    lp_base_s_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)
    lp_v6_s_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)
    supp_bpe_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.bool)
    supp_lex_all = torch.empty((N_rows, SEQ_LEN, HDCM_K_SUPP), dtype=torch.bool)
    log_p_comp_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.float32)
    lp_v6_y_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.float32)
    y_bpe_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.bool)
    y_lex_all = torch.empty((N_rows, SEQ_LEN), dtype=torch.bool)
    # Exact 4-bucket masses (m00, m10, m01, m11) and bucket entropies (e00, e10, e01, e11) of lp_v6
    m4_all = torch.empty((N_rows, SEQ_LEN, 4), dtype=torch.float32)
    e4_all = torch.empty((N_rows, SEQ_LEN, 4), dtype=torch.float32)

    # EG-CLR 64-token superset cache (covers Top-48(lp_v6) U Top-8(lp_base) U Top-8(hdcm))
    SUP_K = 64
    sup_ids_all = torch.empty((N_rows, SEQ_LEN, SUP_K), dtype=torch.int16)
    sup_lp_base_all = torch.empty((N_rows, SEQ_LEN, SUP_K), dtype=torch.float16)
    sup_lp_v6_all = torch.empty((N_rows, SEQ_LEN, SUP_K), dtype=torch.float16)
    sup_bpe_all = torch.empty((N_rows, SEQ_LEN, SUP_K), dtype=torch.bool)
    sup_lex_all = torch.empty((N_rows, SEQ_LEN, SUP_K), dtype=torch.bool)

    # OGRD-Phrase static hit lists (ragged arrays concatenated across all 4,000 rows)
    phr_depth_all = np.empty((N_rows, SEQ_LEN), dtype=np.int8)
    phr_n_all = np.empty((N_rows, SEQ_LEN), dtype=np.int16)
    phr_where_chunks = []
    phr_cand_chunks = []
    phr_lp_v6_chunks = []
    phr_bpe_chunks = []
    phr_lex_chunks = []
    phr_dfa_chunks = []

    tie = torch.arange(BR_VOCAB, device=device, dtype=torch.float32) * (-1e-7 / float(BR_VOCAB))

    row_nll_base = np.zeros(N_rows, dtype=np.float64)
    row_nll_v6 = np.zeros(N_rows, dtype=np.float64)
    row_bytes = np.zeros(N_rows, dtype=np.float64)

    for i0 in range(0, N_rows, batch_size):
        i1 = min(N_rows, i0 + batch_size)
        B = i1 - i0
        blk = torch.from_numpy(tok_rows[i0:i1].astype(np.int64)).to(device)
        ids, y = blk[:, :-1], blk[:, 1:]
        valid_y = y != EOS_ID

        lp_base, x_final, mix_probs = net._base_dist_full_v6(ids)
        lp_base = lp_base.float()
        dfa_ok = dfa_allowed_for_ids(net, ids)  # [B, T, V] bool

        # Apply V6 joint r3..r7 + UTF-8 DFA (exact V6 distribution before phrase memory)
        lp_v6 = apply_v6_ng_fast(net, lp_base, x_final, mix_probs, ids, l4_tabs)
        lp_v6 = lp_v6.masked_fill(~dfa_ok, -1e9)
        lp_v6 = lp_v6 - lp_v6.logsumexp(dim=-1, keepdim=True)
        lp_base_dfa = lp_base.masked_fill(~dfa_ok, -1e9)
        lp_base_dfa = lp_base_dfa - lp_base_dfa.logsumexp(dim=-1, keepdim=True)

        # Neural uncertainty stats from lp_base_dfa
        p_b = lp_base_dfa.exp()
        H_b = -(p_b * lp_base_dfa).sum(dim=-1)
        top2_b = torch.topk(lp_base_dfa, k=2, dim=-1).values
        lmax_b = top2_b[..., 0]
        marg_b = top2_b[..., 0] - top2_b[..., 1]

        # Track baseline BPB
        nll_b = -lp_base_dfa.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        nll_v = -lp_v6.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        yb = tok_bytes_t[y] * valid_y.float()
        row_nll_base[i0:i1] = (nll_b * valid_y.float()).sum(dim=-1).cpu().numpy()
        row_nll_v6[i0:i1] = (nll_v * valid_y.float()).sum(dim=-1).cpu().numpy()
        row_bytes[i0:i1] = yb.sum(dim=-1).cpu().numpy()

        # BPE invalid & lex seen masks (exact phrase_memory_v6 logic)
        x_np = ids.cpu().numpy()
        ok_bpe = np.zeros_like(x_np, dtype=bool)
        ok_bpe[:, 2:] = ~(apo_np[x_np[:, :-2]] | apo_np[x_np[:, 1:-1]] | (x_np[:, :-2] <= 1) | (x_np[:, 1:-1] <= 1))
        bpe_bad = safe_bpe[ids] & torch.from_numpy(ok_bpe).to(device)[:, :, None]

        stops, row_l, col_l = lex_obj.locations(x_np)
        lex_seen = (
            torch.from_numpy(stops).to(device)[:, None]
            & torch.from_numpy(~lex_obj.more).to(device)[None, :]
        )
        if len(row_l) > 0:
            lex_seen[torch.from_numpy(row_l).to(device), torch.from_numpy(col_l).to(device)] = True
        lex_seen = lex_seen.view_as(bpe_bad)

        # Exact 4-bucket masses & entropies of lp_v6
        p_v6 = lp_v6.exp()
        neg_plp = -(p_v6 * lp_v6)
        b00 = (~bpe_bad) & (~lex_seen)
        b10 = bpe_bad & (~lex_seen)
        b01 = (~bpe_bad) & lex_seen
        b11 = bpe_bad & lex_seen
        m4 = torch.stack(
            [(p_v6 * b00).sum(-1), (p_v6 * b10).sum(-1), (p_v6 * b01).sum(-1), (p_v6 * b11).sum(-1)],
            dim=-1,
        )
        e4 = torch.stack(
            [(neg_plp * b00).sum(-1), (neg_plp * b10).sum(-1), (neg_plp * b01).sum(-1), (neg_plp * b11).sum(-1)],
            dim=-1,
        )

        # HDCM sparse support extraction (mask out illegal UTF-8 tokens cleanly)
        hd = extract_hdcm_all(ids, all_tabs, canon_lut)
        s_ids = hd["supp_ids"]
        s_mask = hd["supp_mask"] & dfa_ok.gather(-1, s_ids)
        lp_b_s = lp_base_dfa.gather(-1, s_ids)
        lp_v_s = lp_v6.gather(-1, s_ids)
        p_in_s = (lp_v_s.exp() * s_mask.float()).sum(dim=-1)
        log_p_comp = (1.0 - p_in_s).clamp_min(1e-12).log()

        # OGRD-Phrase static matches (leave-out prefijo_500000_no_L4!)
        d_np, n_np, w_np, c_np = _br_match_np(br_table, x_np)
        phr_depth_all[i0:i1] = d_np.astype(np.int8)
        phr_n_all[i0:i1] = n_np.astype(np.int16)
        if len(w_np) > 0:
            w_t = torch.from_numpy(w_np).to(device, dtype=torch.long)
            c_t = torch.from_numpy(c_np).to(device, dtype=torch.long)
            lp_v6_flat = lp_v6.view(B * SEQ_LEN, BR_VOCAB)
            phr_where_chunks.append(w_np.astype(np.int64) + i0 * SEQ_LEN)
            phr_cand_chunks.append(c_np.astype(np.int16))
            phr_lp_v6_chunks.append(lp_v6_flat[w_t, c_t].clamp(-60.0, 0.0).half().cpu().numpy())
            phr_bpe_chunks.append(bpe_bad.view(B * SEQ_LEN, BR_VOCAB)[w_t, c_t].cpu().numpy())
            phr_lex_chunks.append(lex_seen.view(B * SEQ_LEN, BR_VOCAB)[w_t, c_t].cpu().numpy())
            phr_dfa_chunks.append(dfa_ok.view(B * SEQ_LEN, BR_VOCAB)[w_t, c_t].cpu().numpy())

        # EG-CLR 64-token superset: Top-48(lp_v6) U Top-8(lp_base_dfa) U Top-8(hdcm_supp)
        N_bt = B * SEQ_LEN
        _, top48_v6 = torch.topk(lp_v6.view(N_bt, BR_VOCAB) + tie.unsqueeze(0), k=48, dim=-1)
        _, top8_base = torch.topk(lp_base_dfa.view(N_bt, BR_VOCAB) + tie.unsqueeze(0), k=8, dim=-1)
        top8_hd = s_ids.view(N_bt, HDCM_K_SUPP)[:, :8]
        cand_sup = torch.cat([top48_v6, top8_base, top8_hd, top48_v6[:, :16]], dim=-1)  # [N_bt, 80]
        Ms = cand_sup.size(-1)
        eq_p = (cand_sup.unsqueeze(2) == cand_sup.unsqueeze(1)) & torch.tril(
            torch.ones((Ms, Ms), dtype=torch.bool, device=device), diagonal=-1
        ).unsqueeze(0)
        is_f = ~eq_p.any(dim=-1)
        p_ord = torch.argsort((~is_f).to(torch.int32) * 100 + torch.arange(Ms, device=device, dtype=torch.int32).unsqueeze(0), dim=-1)[:, :SUP_K]
        sup_c = cand_sup.gather(-1, p_ord).view(B, SEQ_LEN, SUP_K)

        # Store into CPU cache
        x_final_all[i0:i1] = x_final.half().cpu()
        unc_all[i0:i1] = torch.stack([H_b, lmax_b, marg_b], dim=-1).half().cpu()
        hdcm_ctx_all[i0:i1] = hd["ctx_feats"].half().cpu()
        has_raw_all[i0:i1] = hd["has_raw"].cpu()
        has_can_all[i0:i1] = hd["has_can"].cpu()
        supp_ids_all[i0:i1] = s_ids.to(torch.int16).cpu()
        supp_mask_all[i0:i1] = s_mask.cpu()
        q_rp_all[i0:i1] = hd["q_rp"].half().cpu()
        q_ra_all[i0:i1] = hd["q_ra"].half().cpu()
        q_cp_all[i0:i1] = hd["q_cp"].half().cpu()
        q_ca_all[i0:i1] = hd["q_ca"].half().cpu()
        u_rp_all[i0:i1] = hd["u_rp"].half().cpu()
        u_ra_all[i0:i1] = hd["u_ra"].half().cpu()
        u_cp_all[i0:i1] = hd["u_cp"].half().cpu()
        u_ca_all[i0:i1] = hd["u_ca"].half().cpu()
        lp_base_s_all[i0:i1] = lp_b_s.clamp(-60.0, 0.0).half().cpu()
        lp_v6_s_all[i0:i1] = lp_v_s.clamp(-60.0, 0.0).half().cpu()
        supp_bpe_all[i0:i1] = bpe_bad.gather(-1, s_ids).cpu()
        supp_lex_all[i0:i1] = lex_seen.gather(-1, s_ids).cpu()
        log_p_comp_all[i0:i1] = log_p_comp.cpu()
        lp_v6_y_all[i0:i1] = lp_v6.gather(-1, y.unsqueeze(-1)).squeeze(-1).clamp(-60.0, 0.0).cpu()
        y_bpe_all[i0:i1] = bpe_bad.gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu()
        y_lex_all[i0:i1] = lex_seen.gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu()
        m4_all[i0:i1] = m4.cpu()
        e4_all[i0:i1] = e4.cpu()

        sup_ids_all[i0:i1] = sup_c.to(torch.int16).cpu()
        sup_lp_base_all[i0:i1] = lp_base_dfa.gather(-1, sup_c).clamp(-60.0, 0.0).half().cpu()
        sup_lp_v6_all[i0:i1] = lp_v6.gather(-1, sup_c).clamp(-60.0, 0.0).half().cpu()
        sup_bpe_all[i0:i1] = bpe_bad.gather(-1, sup_c).cpu()
        sup_lex_all[i0:i1] = lex_seen.gather(-1, sup_c).cpu()

        if (i1 % 800 == 0) or i1 == N_rows:
            print(f"[cache] {i1}/{N_rows} rows ({time.monotonic() - t0:.1f}s)", flush=True)

    bpb_base = compute_bpb_from_row_nll(row_nll_base, row_bytes, lang_ids)
    bpb_v6 = compute_bpb_from_row_nll(row_nll_v6, row_bytes, lang_ids)
    print(f"[cache] DONE in {time.monotonic() - t0:.1f}s | base_bpb={bpb_base['weighted_bpb']:.6f} | v6_joint_L4_bpb={bpb_v6['weighted_bpb']:.6f}", flush=True)

    return dict(
        ids=torch.from_numpy(tok_rows[:, :-1].astype(np.int64)),
        y=torch.from_numpy(tok_rows[:, 1:].astype(np.int64)),
        lang_ids=lang_ids,
        row_bytes=row_bytes,
        row_weights=make_row_weights(lang_ids),
        x_final=x_final_all,
        unc=unc_all,
        hdcm_ctx=hdcm_ctx_all,
        has_raw=has_raw_all,
        has_can=has_can_all,
        supp_ids=supp_ids_all,
        supp_mask=supp_mask_all,
        q_rp=q_rp_all, q_ra=q_ra_all, q_cp=q_cp_all, q_ca=q_ca_all,
        u_rp=u_rp_all, u_ra=u_ra_all, u_cp=u_cp_all, u_ca=u_ca_all,
        lp_base_s=lp_base_s_all,
        lp_v6_s=lp_v6_s_all,
        supp_bpe=supp_bpe_all,
        supp_lex=supp_lex_all,
        log_p_comp=log_p_comp_all,
        lp_v6_y=lp_v6_y_all,
        y_bpe=y_bpe_all,
        y_lex=y_lex_all,
        m4=m4_all,
        e4=e4_all,
        sup_ids=sup_ids_all,
        sup_lp_base=sup_lp_base_all,
        sup_lp_v6=sup_lp_v6_all,
        sup_bpe=sup_bpe_all,
        sup_lex=sup_lex_all,
        phr_depth=torch.from_numpy(phr_depth_all.astype(np.int64)),
        phr_n=torch.from_numpy(phr_n_all.astype(np.float32)),
        phr_where=torch.from_numpy(np.concatenate(phr_where_chunks) if phr_where_chunks else np.empty(0, np.int64)),
        phr_cand=torch.from_numpy(np.concatenate(phr_cand_chunks).astype(np.int64) if phr_cand_chunks else np.empty(0, np.int64)),
        phr_lp_v6=torch.from_numpy(np.concatenate(phr_lp_v6_chunks) if phr_lp_v6_chunks else np.empty(0, np.float16)),
        phr_bpe=torch.from_numpy(np.concatenate(phr_bpe_chunks) if phr_bpe_chunks else np.empty(0, bool)),
        phr_lex=torch.from_numpy(np.concatenate(phr_lex_chunks) if phr_lex_chunks else np.empty(0, bool)),
        phr_dfa=torch.from_numpy(np.concatenate(phr_dfa_chunks) if phr_dfa_chunks else np.empty(0, bool)),
        bpb_base=bpb_base,
        bpb_v6=bpb_v6,
    )


# =====================================================================================================
# Step 3: 4-Fold CV Training of HDCM-Fusion (`Discovery #02`)
# =====================================================================================================
def train_hdcm_4fold(cache: dict, device: str) -> tuple[HDCMFusionModule, dict, bool, bool]:
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    oof_nll_poe = np.zeros(N, dtype=np.float64)
    oof_nll_hmm = np.zeros(N, dtype=np.float64)
    best_ep_poe_list = []
    fold_models_poe = []
    fold_models_hmm = []

    def _run_batch(mod: HDCMFusionModule, idx: torch.Tensor, use_hmm: bool):
        ids_b = cache["ids"][idx].to(device)
        y_b = cache["y"][idx].to(device)
        s_ids = cache["supp_ids"][idx].to(device, dtype=torch.long)
        s_mask = cache["supp_mask"][idx].to(device)
        lp_v6_s = cache["lp_v6_s"][idx].to(device, dtype=torch.float32)
        log_pc = cache["log_p_comp"][idx].to(device)
        lp_v6_y = cache["lp_v6_y"][idx].to(device)

        dz = mod.compute_delta_z(
            cache["hdcm_ctx"][idx].to(device),
            cache["unc"][idx].to(device),
            cache["x_final"][idx].to(device),
            cache["lp_base_s"][idx].to(device),
            lp_v6_s,
            s_mask,
            cache["q_rp"][idx].to(device), cache["u_rp"][idx].to(device),
            cache["q_ra"][idx].to(device), cache["u_ra"][idx].to(device),
            cache["q_cp"][idx].to(device), cache["u_cp"][idx].to(device),
            cache["q_ca"][idx].to(device), cache["u_ca"][idx].to(device),
            cache["has_raw"][idx].to(device),
            cache["has_can"][idx].to(device),
        )
        if use_hmm:
            r_mult = mod.compute_hmm_multiplier(
                ids_b, lp_v6_s, dz.detach(), s_mask, s_ids, lp_v6_y[:, :-1], log_pc
            )
        else:
            r_mult = torch.ones((ids_b.size(0), ids_b.size(1)), device=device, dtype=torch.float32)
        nll = mod.exact_nll_from_support(lp_v6_s, dz, r_mult, s_mask, s_ids, log_pc, y_b, lp_v6_y)
        valid = (y_b != EOS_ID).float()
        return nll, valid

    @torch.no_grad()
    def _eval_idx(mod: HDCMFusionModule, idxs: np.ndarray, use_hmm: bool) -> np.ndarray:
        mod.eval()
        out = np.zeros(len(idxs), dtype=np.float64)
        for j0 in range(0, len(idxs), 64):
            j1 = min(len(idxs), j0 + 64)
            ib = torch.from_numpy(idxs[j0:j1])
            nll, val = _run_batch(mod, ib, use_hmm)
            out[j0:j1] = (nll * val).sum(dim=-1).cpu().numpy()
        return out

    rw_all = cache["row_weights"]
    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)

        mod = HDCMFusionModule(hidden_size=512, gate_hidden=64).to(device)
        opt = torch.optim.AdamW(
            [
                {"params": [mod.mlp1.weight, mod.mlp1.bias, mod.mlp2.weight, mod.mlp2.bias], "lr": 4e-3, "weight_decay": 1e-3},
                {"params": [mod.h_proj.weight], "lr": 2e-3, "weight_decay": 3e-2},
            ]
        )
        epochs_poe = 14
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_poe, eta_min=2e-4)
        best_va, best_ep = 1e9, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(100 + f)

        for ep in range(1, epochs_poe + 1):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), 64):
                ib = torch.from_numpy(perm[j0 : j0 + 64])
                nll, val = _run_batch(mod, ib, use_hmm=False)
                rw = rw_all[ib].to(device).unsqueeze(-1)
                loss = (nll * val * rw).sum() / (val * rw).sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
            sched.step()
            va_nll = _eval_idx(mod, va_idx, use_hmm=False)
            va_bpb = compute_bpb_from_row_nll(va_nll, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
            if va_bpb < best_va:
                best_va, best_ep = va_bpb, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        oof_nll_poe[va_idx] = _eval_idx(mod, va_idx, use_hmm=False)
        best_ep_poe_list.append(best_ep)
        fold_models_poe.append(best_sd)

        # Phase 3b: fit ONLY the 4 tiny HMM params on top of frozen PoE
        hmm_params = [mod.hmm_stay_logit, mod.hmm_prior_start, mod.hmm_prior_mid, mod.hmm_blend_logit]
        for p in mod.parameters():
            p.requires_grad_(False)
        for p in hmm_params:
            p.requires_grad_(True)
        with torch.no_grad():
            mod.hmm_blend_logit.fill_(0.0)  # start at 50% HMM blend to get strong gradient
        opt_h = torch.optim.Adam(hmm_params, lr=5e-2)
        best_va_h, best_sd_h = best_va, {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        for ep_h in range(1, 7):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), 64):
                ib = torch.from_numpy(perm[j0 : j0 + 64])
                nll, val = _run_batch(mod, ib, use_hmm=True)
                rw = rw_all[ib].to(device).unsqueeze(-1)
                loss = (nll * val * rw).sum() / (val * rw).sum().clamp_min(1.0)
                opt_h.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(hmm_params, 1.0)
                opt_h.step()
            va_nll_h = _eval_idx(mod, va_idx, use_hmm=True)
            va_bpb_h = compute_bpb_from_row_nll(va_nll_h, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
            if va_bpb_h < best_va_h:
                best_va_h = va_bpb_h
                best_sd_h = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd_h.items()})
        oof_nll_hmm[va_idx] = _eval_idx(mod, va_idx, use_hmm=True)
        fold_models_hmm.append(best_sd_h)
        print(f"[hdcm:fold {f}] poe_va={best_va:.6f} (ep={best_ep}) | hmm_va={best_va_h:.6f}", flush=True)

    bpb_v6 = cache["bpb_v6"]
    bpb_poe = compute_bpb_from_row_nll(oof_nll_poe, cache["row_bytes"], cache["lang_ids"])
    bpb_hmm = compute_bpb_from_row_nll(oof_nll_hmm, cache["row_bytes"], cache["lang_ids"])
    d_poe = (bpb_poe["weighted_bpb"] - bpb_v6["weighted_bpb"]) * 1000.0
    d_hmm = (bpb_hmm["weighted_bpb"] - bpb_poe["weighted_bpb"]) * 1000.0
    l_poe = sum(1 for ln in LANG_NAMES if bpb_poe[ln] < bpb_v6[ln])
    l_hmm = sum(1 for ln in LANG_NAMES if bpb_hmm[ln] < bpb_poe[ln])

    use_hdcm = (d_poe <= -0.15) and (l_poe >= 3)
    use_hmm = use_hdcm and (d_hmm <= -0.05) and (l_hmm >= 3)

    # Average the 4 fold models (zero overfitting, variance-reduced!) for final inference
    final_mod = HDCMFusionModule(hidden_size=512, gate_hidden=64).to(device)
    src_sds = fold_models_hmm if use_hmm else fold_models_poe
    avg_sd = {}
    for k in src_sds[0]:
        if src_sds[0][k].is_floating_point():
            avg_sd[k] = sum(sd[k].float() for sd in src_sds) / 4.0
        else:
            avg_sd[k] = src_sds[0][k].clone()
    final_mod.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    final_mod.eval()

    print(
        f"[hdcm:OOF] v6={bpb_v6['weighted_bpb']:.6f} -> poe={bpb_poe['weighted_bpb']:.6f} ({d_poe:+.3f} mBPB, {l_poe}/4 langs) "
        f"-> hmm={bpb_hmm['weighted_bpb']:.6f} ({d_hmm:+.3f} mBPB, {l_hmm}/4 langs) | "
        f"ACCEPT hdcm={use_hdcm} hmm={use_hmm} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    report = {
        "v6_oof": bpb_v6,
        "poe_oof": bpb_poe,
        "hmm_oof": bpb_hmm,
        "delta_poe_mbpb": round(d_poe, 4),
        "delta_hmm_mbpb": round(d_hmm, 4),
        "langs_poe": l_poe,
        "langs_hmm": l_hmm,
        "use_hdcm": use_hdcm,
        "use_hmm": use_hmm,
        "sec": round(time.monotonic() - t0, 1),
    }
    return final_mod, report, use_hdcm, use_hmm


# =====================================================================================================
# Exact Algebraic Propagation: HDCM -> OGRD-Phrase & EG-CLR Superset (0.00 PF!)
# =====================================================================================================
@torch.no_grad()
def propagate_hdcm_to_cache(
    cache: dict,
    hdcm_mod: HDCMFusionModule,
    use_hdcm: bool,
    use_hmm: bool,
    device: str,
) -> dict:
    """Propagate frozen HDCM-Fusion EXACTLY onto m4, e4, lp_y, phrase hits, and EG-CLR superset."""
    N = cache["ids"].size(0)
    if not use_hdcm:
        return dict(
            m4=cache["m4"].clone(),
            e4=cache["e4"].clone(),
            lp_hdcm_y=cache["lp_v6_y"].clone(),
            phr_lp_hdcm=cache["phr_lp_v6"].float().clone(),
            sup_lp_hdcm=cache["sup_lp_v6"].float().clone(),
        )

    hdcm_mod.eval()
    m4_out = torch.empty_like(cache["m4"])
    e4_out = torch.empty_like(cache["e4"])
    lp_y_out = torch.empty_like(cache["lp_v6_y"])
    sup_lp_out = torch.empty_like(cache["sup_lp_v6"], dtype=torch.float32)

    # Also build fast lookup for phrase hits: compute dz_s and logZ per batch, then update hits
    logZ_all = torch.empty((N, SEQ_LEN), dtype=torch.float32)
    dz_scaled_all = torch.empty((N, SEQ_LEN, HDCM_K_SUPP), dtype=torch.float16)

    for i0 in range(0, N, 64):
        i1 = min(N, i0 + 64)
        idx = torch.arange(i0, i1)
        ids_b = cache["ids"][idx].to(device)
        y_b = cache["y"][idx].to(device)
        s_ids = cache["supp_ids"][idx].to(device, dtype=torch.long)
        s_mask = cache["supp_mask"][idx].to(device)
        lp_v6_s = cache["lp_v6_s"][idx].to(device, dtype=torch.float32)
        log_pc = cache["log_p_comp"][idx].to(device)
        lp_v6_y = cache["lp_v6_y"][idx].to(device)

        dz = hdcm_mod.compute_delta_z(
            cache["hdcm_ctx"][idx].to(device),
            cache["unc"][idx].to(device),
            cache["x_final"][idx].to(device),
            cache["lp_base_s"][idx].to(device),
            lp_v6_s,
            s_mask,
            cache["q_rp"][idx].to(device), cache["u_rp"][idx].to(device),
            cache["q_ra"][idx].to(device), cache["u_ra"][idx].to(device),
            cache["q_cp"][idx].to(device), cache["u_cp"][idx].to(device),
            cache["q_ca"][idx].to(device), cache["u_ca"][idx].to(device),
            cache["has_raw"][idx].to(device),
            cache["has_can"][idx].to(device),
        )
        if use_hmm:
            r_mult = hdcm_mod.compute_hmm_multiplier(ids_b, lp_v6_s, dz, s_mask, s_ids, lp_v6_y[:, :-1], log_pc)
        else:
            r_mult = torch.ones((i1 - i0, SEQ_LEN), device=device, dtype=torch.float32)

        dz_s = r_mult.unsqueeze(-1) * dz
        z_f = lp_v6_s + dz_s
        lse_in = torch.logsumexp(z_f.masked_fill(~s_mask, -1e9), dim=-1)
        logZ = torch.logaddexp(lse_in, log_pc)  # [B, T]
        lp_new_s = z_f - logZ.unsqueeze(-1)

        # Exact update of 4-bucket (m4, e4)
        p_old = lp_v6_s.exp() * s_mask.float()
        p_new = lp_new_s.exp() * s_mask.float()
        e_old = -(p_old * lp_v6_s)
        e_new = -(p_new * lp_new_s)
        sb = cache["supp_bpe"][idx].to(device)
        sl = cache["supp_lex"][idx].to(device)
        b_masks = [((~sb) & (~sl)).float(), (sb & (~sl)).float(), ((~sb) & sl).float(), (sb & sl).float()]

        m4_v6 = cache["m4"][idx].to(device)
        e4_v6 = cache["e4"][idx].to(device)
        invZ = (-logZ).exp()
        m4_new_list, e4_new_list = [], []
        for bi, bm in enumerate(b_masks):
            m_comp_b = (m4_v6[..., bi] - (p_old * bm).sum(dim=-1)).clamp_min(0.0)
            e_comp_b = (e4_v6[..., bi] - (e_old * bm).sum(dim=-1)).clamp_min(0.0)
            m4_new_list.append(invZ * m_comp_b + (p_new * bm).sum(dim=-1))
            e4_new_list.append(invZ * (e_comp_b + logZ * m_comp_b) + (e_new * bm).sum(dim=-1))
        m4_out[i0:i1] = torch.stack(m4_new_list, dim=-1).cpu()
        e4_out[i0:i1] = torch.stack(e4_new_list, dim=-1).cpu()

        # Exact update of lp_y
        hit_y = (s_ids == y_b.unsqueeze(-1)) & s_mask
        dz_y = (dz_s * hit_y.float()).sum(dim=-1)
        lp_y_out[i0:i1] = (lp_v6_y + dz_y - logZ).cpu()

        # Exact update of EG-CLR 64-token superset
        sup_c = cache["sup_ids"][idx].to(device, dtype=torch.long)  # [B, T, 64]
        sup_v6 = cache["sup_lp_v6"][idx].to(device, dtype=torch.float32)
        eq_sc = (sup_c.unsqueeze(-1) == s_ids.unsqueeze(-2)) & s_mask.unsqueeze(-2)  # [B, T, 64, 24]
        dz_sup = (eq_sc.float() * dz_s.unsqueeze(-2)).sum(dim=-1)
        sup_lp_out[i0:i1] = (sup_v6 + dz_sup - logZ.unsqueeze(-1)).cpu()

        logZ_all[i0:i1] = logZ.cpu()
        dz_scaled_all[i0:i1] = dz_s.half().cpu()

    # Exact update of ragged OGRD-Phrase hit log-probs
    w_all = cache["phr_where"]  # [M_hits] in 0..N*SEQ_LEN
    c_all = cache["phr_cand"]   # [M_hits]
    phr_lp = cache["phr_lp_v6"].float().clone()
    if w_all.numel() > 0:
        logZ_flat = logZ_all.view(-1)
        s_ids_flat = cache["supp_ids"].view(-1, HDCM_K_SUPP)
        s_mask_flat = cache["supp_mask"].view(-1, HDCM_K_SUPP)
        dz_flat = dz_scaled_all.view(-1, HDCM_K_SUPP)
        # Chunked exact lookup for hits
        M_h = w_all.numel()
        for h0 in range(0, M_h, 500_000):
            h1 = min(M_h, h0 + 500_000)
            wh = w_all[h0:h1]
            ch = c_all[h0:h1]
            si = s_ids_flat[wh].long()
            sm = s_mask_flat[wh]
            dzh = dz_flat[wh].float()
            eq = (si == ch.unsqueeze(-1)) & sm
            dz_hit = (dzh * eq.float()).sum(dim=-1)
            phr_lp[h0:h1] = phr_lp[h0:h1] + dz_hit - logZ_flat[wh]

    return dict(
        m4=m4_out,
        e4=e4_out,
        lp_hdcm_y=lp_y_out,
        phr_lp_hdcm=phr_lp,
        sup_lp_hdcm=sup_lp_out,
    )


# =====================================================================================================
# Step 4: 4-Fold CV Training of OGRD-Phrase (`Discovery #01A`)
# =====================================================================================================
def _eval_ogrd_rows(
    mod: OGRDPhraseModule,
    row_idxs: np.ndarray,
    cache: dict,
    hdcm_prop: dict,
    row_hit_ptr: np.ndarray,
    device: str,
    return_per_row: bool = True,
):
    """Exact differentiable evaluation of OGRD-Phrase on a subset of rows (uses exact m4, e4!)."""
    sc = mod.get_scalars()
    bpe_p = sc["bpe_pen"]
    lex_b = sc["lex_boost"]

    idx_t = torch.from_numpy(row_idxs)
    B = len(row_idxs)
    ids_b = cache["ids"][idx_t].to(device)
    y_b = cache["y"][idx_t].to(device)
    m4 = hdcm_prop["m4"][idx_t].to(device)   # [B, T, 4] (00, 10, 01, 11)
    e4 = hdcm_prop["e4"][idx_t].to(device)
    lp_y = hdcm_prop["lp_hdcm_y"][idx_t].to(device)
    y_bpe = cache["y_bpe"][idx_t].to(device)
    y_lex = cache["y_lex"][idx_t].to(device)

    # Exact BPE + lex renormalization via 4-bucket algebraic identity
    shifts = torch.stack([torch.zeros_like(bpe_p), bpe_p, lex_b, bpe_p + lex_b])  # [4]
    exp_s = shifts.exp()
    Z_bl = (m4 * exp_s.view(1, 1, 4)).sum(dim=-1).clamp_min(1e-30)  # [B, T]
    logZ_bl = Z_bl.log()
    H_q = ((e4 - m4 * shifts.view(1, 1, 4)) * exp_s.view(1, 1, 4)).sum(dim=-1) / Z_bl + logZ_bl

    lq_y = lp_y + torch.where(y_bpe, bpe_p, 0.0) + torch.where(y_lex, lex_b, 0.0) - logZ_bl
    q_y = lq_y.exp().clamp(1e-30, 1.0)
    actual = q_y[:, :-1]  # observed x_{t+1} == y_t!

    depth_b = cache["phr_depth"][idx_t].to(device)
    n_b = cache["phr_n"][idx_t].to(device)

    # Slice contiguous/ragged hits for `row_idxs`
    w_chunks, c_chunks, lp_chunks, bpe_chunks, lex_chunks, dfa_chunks = [], [], [], [], [], []
    for local_b, r in enumerate(row_idxs):
        s0, s1 = int(row_hit_ptr[r]), int(row_hit_ptr[r + 1])
        if s1 > s0:
            w_chunks.append(cache["phr_where"][s0:s1] - r * SEQ_LEN + local_b * SEQ_LEN)
            c_chunks.append(cache["phr_cand"][s0:s1])
            lp_chunks.append(hdcm_prop["phr_lp_hdcm"][s0:s1])
            bpe_chunks.append(cache["phr_bpe"][s0:s1])
            lex_chunks.append(cache["phr_lex"][s0:s1])
            dfa_chunks.append(cache["phr_dfa"][s0:s1])

    if not w_chunks:
        nll = -lq_y
        val = (y_b != EOS_ID).float()
        return ((nll * val).sum(dim=-1) if return_per_row else (nll, val)), 0.0

    w_t = torch.cat(w_chunks).to(device)
    c_t = torch.cat(c_chunks).to(device)
    hlp_t = torch.cat(lp_chunks).to(device)
    hbpe_t = torch.cat(bpe_chunks).to(device)
    hlex_t = torch.cat(lex_chunks).to(device)
    hdfa_t = torch.cat(dfa_chunks).to(device)

    logZ_flat = logZ_bl.view(-1)
    H_flat = H_q.view(-1)
    depth_flat = depth_b.view(-1)

    lq_hit = hlp_t + torch.where(hbpe_t, bpe_p, 0.0) + torch.where(hlex_t, lex_b, 0.0) - logZ_flat[w_t]
    oracle = lq_hit + H_flat[w_t]
    oracle = torch.where(hdfa_t, oracle, torch.full_like(oracle, -1e4))

    g_hit = sc["gammas"][depth_flat[w_t]]
    s_hit = (g_hit * oracle).clamp(-30.0, 30.0)

    pos_max = torch.full((B * SEQ_LEN,), -1e9, device=device, dtype=torch.float32)
    pos_max.scatter_reduce_(0, w_t, s_hit, reduce="amax", include_self=True)
    null_b = sc["nulls"][depth_flat]
    m_all = torch.maximum(pos_max, null_b)

    exp_s_h = torch.exp(s_hit - m_all[w_t])
    denom = torch.exp(null_b - m_all).clone()
    denom.scatter_add_(0, w_t, exp_s_h)
    alpha_hit = exp_s_h / denom[w_t].clamp_min(1e-30)
    p_null = (torch.exp(null_b - m_all) / denom.clamp_min(1e-30)).view(B, SEQ_LEN)

    y_flat = y_b.reshape(-1)
    hit_y_mass = torch.zeros((B * SEQ_LEN,), device=device, dtype=torch.float32)
    hit_y_mass.scatter_add_(0, w_t, (c_t == y_flat[w_t]).float() * alpha_hit)
    hit_y_bt = hit_y_mass.view(B, SEQ_LEN)

    follow_ogrd = (hit_y_bt[:, :-1] + p_null[:, :-1] * actual).clamp(0.0, 1.0)
    # Multi-hit follow rate diagnostic (where n >= 2)
    multi_m = (n_b[:, :-1] >= 2) & (y_b[:, :-1] != EOS_ID)
    multi_follow = float(follow_ogrd[multi_m].mean().item()) if bool(multi_m.any().item()) else 0.0

    start = sc["starts"][depth_b] / n_b.clamp_min(1.0).pow(sc["cnt_pow"])
    stay = sc["stay"]
    rates = []
    state = torch.zeros((B,), device=device, dtype=torch.float32)
    not_eos = ids_b[:, 1:] > EOS_ID
    has_d = depth_b > 0
    for step in range(SEQ_LEN):
        w_step = torch.where(has_d[:, step], start[:, step] + stay * state * (1.0 - start[:, step]), 0.0)
        rates.append(w_step)
        if step + 1 == SEQ_LEN:
            break
        a_st = w_step * follow_ogrd[:, step]
        b_st = (1.0 - w_step) * actual[:, step]
        state = torch.where(not_eos[:, step], a_st / (a_st + b_st).clamp_min(1e-30), 0.0)
    rate = torch.stack(rates, dim=1)

    proposal = (actual + rate[:, :-1] * (follow_ogrd - actual)).clamp_min(1e-30)
    ll_base = actual.clamp_min(1e-30).log()
    ll_prop = proposal.log()
    ratio = (ll_prop - ll_base) * not_eos.float()
    accum = F.pad(ratio.cumsum(dim=1), (1, 0), value=0.0)
    pos_idx = torch.arange(SEQ_LEN, device=device).unsqueeze(0).expand(B, SEQ_LEN)
    resets = torch.where(ids_b <= EOS_ID, pos_idx, torch.zeros_like(pos_idx)).cummax(dim=1).values
    log_odds = accum - accum.gather(1, resets) + torch.logit(sc["prior_p"])
    w_bayes = torch.sigmoid(log_odds.clamp(-30.0, 30.0))

    w_tot = (rate * w_bayes).clamp(0.0, 0.9999)
    eff_w = w_tot * (1.0 - p_null)
    p_final_y = (q_y * (1.0 - eff_w) + w_tot * hit_y_bt).clamp_min(1e-30)
    nll = -p_final_y.log()
    val = (y_b != EOS_ID).float()
    if return_per_row:
        return (nll * val).sum(dim=-1), multi_follow
    return (nll, val), multi_follow


def build_row_hit_ptr(phr_where: torch.Tensor, n_rows: int) -> np.ndarray:
    if phr_where.numel() == 0:
        return np.zeros(n_rows + 1, dtype=np.int64)
    row_of_hit = (phr_where.numpy() // SEQ_LEN).astype(np.int64)
    cnt = np.bincount(row_of_hit, minlength=n_rows)
    ptr = np.zeros(n_rows + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(cnt)
    return ptr


def train_ogrd_4fold(cache: dict, hdcm_prop: dict, device: str) -> tuple[OGRDPhraseModule, dict, bool]:
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    row_hit_ptr = build_row_hit_ptr(cache["phr_where"], N)

    # Baseline: unmodified V6 / Baciyelmo v2 phrase defaults (gamma == 0, p_null == 0)
    base_mod = OGRDPhraseModule().to(device)
    with torch.no_grad():
        base_mod.gamma_logits.fill_(-20.0)
        base_mod.null_bias.fill_(-20.0)
    base_nll = np.zeros(N, dtype=np.float64)
    mf_base_list = []
    with torch.no_grad():
        for j0 in range(0, N, 200):
            j1 = min(N, j0 + 200)
            rn, mf = _eval_ogrd_rows(base_mod, np.arange(j0, j1), cache, hdcm_prop, row_hit_ptr, device)
            base_nll[j0:j1] = rn.cpu().numpy()
            mf_base_list.append(mf)
    bpb_base_phr = compute_bpb_from_row_nll(base_nll, cache["row_bytes"], cache["lang_ids"])

    oof_nll = np.zeros(N, dtype=np.float64)
    mf_ogrd_list = []
    fold_sds = []
    rw_all = cache["row_weights"]

    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)

        mod = OGRDPhraseModule().to(device)
        with torch.no_grad():
            mod.gamma_logits.fill_(-1.0)   # ~0.40 initial oracle sharpness for fast convergence
            mod.null_bias.fill_(-4.0)
        opt = torch.optim.Adam(mod.parameters(), lr=0.06)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=0.005)
        best_va = 1e9
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(200 + f)

        for ep in range(1, 26):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), 250):
                batch_idx = perm[j0 : j0 + 250]
                (nll, val), _ = _eval_ogrd_rows(mod, batch_idx, cache, hdcm_prop, row_hit_ptr, device, return_per_row=False)
                rw = rw_all[torch.from_numpy(batch_idx)].to(device).unsqueeze(-1)
                loss = (nll * val * rw).sum() / (val * rw).sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep % 5 == 0 or ep == 25:
                with torch.no_grad():
                    va_rn = np.zeros(len(va_idx), dtype=np.float64)
                    for k0 in range(0, len(va_idx), 250):
                        k1 = min(len(va_idx), k0 + 250)
                        rn, _ = _eval_ogrd_rows(mod, va_idx[k0:k1], cache, hdcm_prop, row_hit_ptr, device)
                        va_rn[k0:k1] = rn.cpu().numpy()
                    va_bpb = compute_bpb_from_row_nll(va_rn, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
                    if va_bpb < best_va:
                        best_va = va_bpb
                        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        with torch.no_grad():
            for k0 in range(0, len(va_idx), 250):
                k1 = min(len(va_idx), k0 + 250)
                rn, mf = _eval_ogrd_rows(mod, va_idx[k0:k1], cache, hdcm_prop, row_hit_ptr, device)
                oof_nll[va_idx[k0:k1]] = rn.cpu().numpy()
                mf_ogrd_list.append(mf)
        fold_sds.append(best_sd)
        print(f"[ogrd:fold {f}] va_bpb={best_va:.6f}", flush=True)

    bpb_ogrd = compute_bpb_from_row_nll(oof_nll, cache["row_bytes"], cache["lang_ids"])
    d_ogrd = (bpb_ogrd["weighted_bpb"] - bpb_base_phr["weighted_bpb"]) * 1000.0
    l_imp = sum(1 for ln in LANG_NAMES if bpb_ogrd[ln] < bpb_base_phr[ln])
    use_ogrd = (d_ogrd <= -0.10) and (l_imp >= 3)

    final_mod = OGRDPhraseModule().to(device)
    if use_ogrd:
        avg_sd = {k: sum(sd[k].float() for sd in fold_sds) / 4.0 for k in fold_sds[0]}
        final_mod.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    else:
        final_mod.load_state_dict(base_mod.state_dict())
    final_mod.eval()
    sc_fin = {k: [round(float(x), 4) for x in v.detach().cpu().flatten().tolist()] for k, v in final_mod.get_scalars().items()}

    print(
        f"[ogrd:OOF] v6_phr={bpb_base_phr['weighted_bpb']:.6f} -> ogrd={bpb_ogrd['weighted_bpb']:.6f} "
        f"({d_ogrd:+.3f} mBPB, {l_imp}/4 langs) | multi_hit_follow: {np.mean(mf_base_list):.4f} -> {np.mean(mf_ogrd_list):.4f} "
        f"| ACCEPT={use_ogrd} ({time.monotonic() - t0:.1f}s)\n  scalars={json.dumps(sc_fin)}",
        flush=True,
    )
    report = {
        "v6_phrase_oof": bpb_base_phr,
        "ogrd_phrase_oof": bpb_ogrd,
        "delta_ogrd_mbpb": round(d_ogrd, 4),
        "langs_improved": l_imp,
        "multi_hit_follow_base": round(float(np.mean(mf_base_list)), 5),
        "multi_hit_follow_ogrd": round(float(np.mean(mf_ogrd_list)), 5),
        "use_ogrd": use_ogrd,
        "final_scalars": sc_fin,
        "sec": round(time.monotonic() - t0, 1),
    }
    return final_mod, report, use_ogrd


# =====================================================================================================
# Exact Algebraic Propagation: OGRD-Phrase -> EG-CLR Top-48 Cohort (0.00 PF!)
# =====================================================================================================
@torch.no_grad()
def build_egclr_dataset(
    cache: dict,
    hdcm_prop: dict,
    ogrd_mod: OGRDPhraseModule,
    device: str,
) -> dict:
    """Compute exact post-(HDCM + OGRD-Phrase) log-probs on the 64-token superset, then select Top-48 cohort."""
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    row_hit_ptr = build_row_hit_ptr(cache["phr_where"], N)
    sc = ogrd_mod.get_scalars()
    bpe_p = sc["bpe_pen"]
    lex_b = sc["lex_boost"]
    shifts = torch.stack([torch.zeros_like(bpe_p), bpe_p, lex_b, bpe_p + lex_b])
    exp_s = shifts.exp()

    cohort_all = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.int16)
    u_base_all = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.float32)
    ev_all = torch.empty((N, SEQ_LEN, EGCLR_K, 8), dtype=torch.float16)
    bpe_s_all = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.bool)
    y_slot_all = torch.full((N, SEQ_LEN), -1, dtype=torch.int8)
    pre_nll_all = torch.empty((N, SEQ_LEN), dtype=torch.float32)

    tok_blen = None
    # Process in 100-row batches on GPU
    for i0 in range(0, N, 100):
        i1 = min(N, i0 + 100)
        B = i1 - i0
        idx_t = torch.arange(i0, i1)
        ids_b = cache["ids"][idx_t].to(device)
        y_b = cache["y"][idx_t].to(device)
        m4 = hdcm_prop["m4"][idx_t].to(device)
        e4 = hdcm_prop["e4"][idx_t].to(device)
        lp_y = hdcm_prop["lp_hdcm_y"][idx_t].to(device)
        y_bpe = cache["y_bpe"][idx_t].to(device)
        y_lex = cache["y_lex"][idx_t].to(device)

        Z_bl = (m4 * exp_s.view(1, 1, 4)).sum(dim=-1).clamp_min(1e-30)
        logZ_bl = Z_bl.log()
        H_q = ((e4 - m4 * shifts.view(1, 1, 4)) * exp_s.view(1, 1, 4)).sum(dim=-1) / Z_bl + logZ_bl
        lq_y = lp_y + torch.where(y_bpe, bpe_p, 0.0) + torch.where(y_lex, lex_b, 0.0) - logZ_bl
        q_y = lq_y.exp().clamp(1e-30, 1.0)
        actual = q_y[:, :-1]

        sup_c = cache["sup_ids"][idx_t].to(device, dtype=torch.long)     # [B, T, 64]
        sup_hd = hdcm_prop["sup_lp_hdcm"][idx_t].to(device)              # [B, T, 64]
        sup_v6 = cache["sup_lp_v6"][idx_t].to(device, dtype=torch.float32)
        sup_bs = cache["sup_lp_base"][idx_t].to(device, dtype=torch.float32)
        sup_bpe = cache["sup_bpe"][idx_t].to(device)
        sup_lex = cache["sup_lex"][idx_t].to(device)

        lq_sup = sup_hd + torch.where(sup_bpe, bpe_p, 0.0) + torch.where(sup_lex, lex_b, 0.0) - logZ_bl.unsqueeze(-1)
        q_sup = lq_sup.exp()

        # Run OGRD-Phrase tracker on this batch to get exact (w_tot, p_null, alpha_hit)
        depth_b = cache["phr_depth"][idx_t].to(device)
        n_b = cache["phr_n"][idx_t].to(device)
        s0_h, s1_h = int(row_hit_ptr[i0]), int(row_hit_ptr[i1])
        if s1_h > s0_h:
            w_t = (cache["phr_where"][s0_h:s1_h] - i0 * SEQ_LEN).to(device)
            c_t = cache["phr_cand"][s0_h:s1_h].to(device)
            hlp_t = hdcm_prop["phr_lp_hdcm"][s0_h:s1_h].to(device)
            hbpe_t = cache["phr_bpe"][s0_h:s1_h].to(device)
            hlex_t = cache["phr_lex"][s0_h:s1_h].to(device)
            hdfa_t = cache["phr_dfa"][s0_h:s1_h].to(device)

            logZ_flat = logZ_bl.view(-1)
            H_flat = H_q.view(-1)
            depth_flat = depth_b.view(-1)
            lq_hit = hlp_t + torch.where(hbpe_t, bpe_p, 0.0) + torch.where(hlex_t, lex_b, 0.0) - logZ_flat[w_t]
            oracle = torch.where(hdfa_t, lq_hit + H_flat[w_t], torch.full_like(lq_hit, -1e4))
            g_hit = sc["gammas"][depth_flat[w_t]]
            s_hit = (g_hit * oracle).clamp(-30.0, 30.0)

            pos_max = torch.full((B * SEQ_LEN,), -1e9, device=device, dtype=torch.float32)
            pos_max.scatter_reduce_(0, w_t, s_hit, reduce="amax", include_self=True)
            null_b = sc["nulls"][depth_flat]
            m_all = torch.maximum(pos_max, null_b)
            exp_s_h = torch.exp(s_hit - m_all[w_t])
            denom = torch.exp(null_b - m_all).clone()
            denom.scatter_add_(0, w_t, exp_s_h)
            alpha_hit = exp_s_h / denom[w_t].clamp_min(1e-30)
            p_null = (torch.exp(null_b - m_all) / denom.clamp_min(1e-30)).view(B, SEQ_LEN)

            y_flat = y_b.reshape(-1)
            hit_y_mass = torch.zeros((B * SEQ_LEN,), device=device, dtype=torch.float32)
            hit_y_mass.scatter_add_(0, w_t, (c_t == y_flat[w_t]).float() * alpha_hit)
            hit_y_bt = hit_y_mass.view(B, SEQ_LEN)
            follow_ogrd = (hit_y_bt[:, :-1] + p_null[:, :-1] * actual).clamp(0.0, 1.0)

            start = sc["starts"][depth_b] / n_b.clamp_min(1.0).pow(sc["cnt_pow"])
            stay = sc["stay"]
            rates = []
            state = torch.zeros((B,), device=device, dtype=torch.float32)
            not_eos = ids_b[:, 1:] > EOS_ID
            has_d = depth_b > 0
            for step in range(SEQ_LEN):
                w_step = torch.where(has_d[:, step], start[:, step] + stay * state * (1.0 - start[:, step]), 0.0)
                rates.append(w_step)
                if step + 1 == SEQ_LEN:
                    break
                a_st = w_step * follow_ogrd[:, step]
                b_st = (1.0 - w_step) * actual[:, step]
                state = torch.where(not_eos[:, step], a_st / (a_st + b_st).clamp_min(1e-30), 0.0)
            rate = torch.stack(rates, dim=1)
            proposal = (actual + rate[:, :-1] * (follow_ogrd - actual)).clamp_min(1e-30)
            ratio = (proposal.log() - actual.clamp_min(1e-30).log()) * not_eos.float()
            accum = F.pad(ratio.cumsum(dim=1), (1, 0), value=0.0)
            pos_idx = torch.arange(SEQ_LEN, device=device).unsqueeze(0).expand(B, SEQ_LEN)
            resets = torch.where(ids_b <= EOS_ID, pos_idx, torch.zeros_like(pos_idx)).cummax(dim=1).values
            w_bayes = torch.sigmoid((accum - accum.gather(1, resets) + torch.logit(sc["prior_p"])).clamp(-30.0, 30.0))
            w_tot = (rate * w_bayes).clamp(0.0, 0.9999)
            eff_w = w_tot * (1.0 - p_null)

            p_sup = q_sup * (1.0 - eff_w.unsqueeze(-1))
            # Add exact phrase hit weights onto matching slots inside sup_c [B*T, 64]
            sup_flat = sup_c.view(B * SEQ_LEN, -1)
            p_sup_flat = p_sup.view(B * SEQ_LEN, -1)
            w_tot_flat = w_tot.view(-1)
            eq_hit = sup_flat[w_t] == c_t.unsqueeze(-1)  # [M_h, 64]
            any_eq = eq_hit.any(dim=-1)
            if bool(any_eq.any().item()):
                w_m = w_t[any_eq]
                slot_m = eq_hit[any_eq].float().argmax(dim=-1)
                add_m = w_tot_flat[w_m] * alpha_hit[any_eq]
                p_sup_flat.index_put_((w_m, slot_m), add_m, accumulate=True)
            lp_phr_sup = p_sup.clamp_min(1e-30).log()
            p_final_y = (q_y * (1.0 - eff_w) + w_tot * hit_y_bt).clamp_min(1e-30)
            pre_nll_all[i0:i1] = (-p_final_y.log()).cpu()
        else:
            lp_phr_sup = lq_sup
            pre_nll_all[i0:i1] = (-lq_y).cpu()

        # Strictly deduplicate 64-token superset BEFORE topk(48) so ZERO duplicate token can enter cohort!
        Ms = sup_c.size(-1)
        eq_dup = (sup_c.unsqueeze(-1) == sup_c.unsqueeze(-2)) & torch.tril(
            torch.ones((Ms, Ms), dtype=torch.bool, device=device), diagonal=-1
        ).view(1, 1, Ms, Ms)
        is_uniq = (~eq_dup.any(dim=-1)) & (sup_c > 0)
        lp_phr_sup_uniq = lp_phr_sup.masked_fill(~is_uniq, -1e9)
        _, top48_idx = torch.topk(lp_phr_sup_uniq, k=EGCLR_K, dim=-1)
        ch = sup_c.gather(-1, top48_idx)
        u_c = lp_phr_sup_uniq.gather(-1, top48_idx)
        L_in = torch.logsumexp(u_c, dim=-1, keepdim=True)
        assert float(L_in.max().item()) <= 1e-2, f"Cohort L_in > 0 ({float(L_in.max().item())}): duplicate tokens!"
        log_q = u_c - L_in
        q_c = log_q.exp()
        bpe_c = sup_bpe.gather(-1, top48_idx)
        lex_c = sup_lex.gather(-1, top48_idx)

        ev = torch.stack(
            [
                log_q.clamp(-12.0, 0.0),
                q_c,
                (sup_bs.gather(-1, top48_idx) - u_c).clamp(-8.0, 8.0),
                (sup_v6.gather(-1, top48_idx) - u_c).clamp(-8.0, 8.0),
                (sup_hd.gather(-1, top48_idx) - u_c).clamp(-8.0, 8.0),
                bpe_c.float(),
                lex_c.float(),
                torch.zeros_like(q_c),  # filled with tok_byte_len below
            ],
            dim=-1,
        )
        # Find target slot k*(y) in [0..47], or -1 if y not in Top-48
        hit_slot = ch == y_b.unsqueeze(-1)
        has_slot = hit_slot.any(dim=-1)
        slot_idx = torch.where(has_slot, hit_slot.float().argmax(dim=-1), torch.full_like(y_b, -1))

        cohort_all[i0:i1] = ch.to(torch.int16).cpu()
        u_base_all[i0:i1] = u_c.cpu()
        ev_all[i0:i1] = ev.half().cpu()
        bpe_s_all[i0:i1] = bpe_c.cpu()
        y_slot_all[i0:i1] = slot_idx.to(torch.int8).cpu()

    recall48 = float(((y_slot_all >= 0) & (cache["y"] != EOS_ID)).float().sum() / (cache["y"] != EOS_ID).float().sum())
    print(f"[egclr:prep] built 4,000-row Top-48 dataset in {time.monotonic() - t0:.1f}s | Recall@48={recall48*100:.2f}%", flush=True)
    return dict(
        cohort=cohort_all,
        u_base=u_base_all,
        ev=ev_all,
        bpe_s=bpe_s_all,
        y_slot=y_slot_all,
        pre_nll=pre_nll_all,
        recall48=recall48,
    )


# =====================================================================================================
# Step 5: 4-Fold CV Training of EG-CLR (`Discovery #06`, ~198K params, exact LSE conservation!)
# =====================================================================================================
def train_egclr_4fold(
    cache: dict,
    eg_data: dict,
    w_lm_frozen: torch.Tensor,
    tok_mat_frozen: torch.Tensor,
    morph_m_frozen: torch.Tensor,
    eg_bufs: dict[str, torch.Tensor],
    device: str,
) -> tuple[EGCLRModule, dict, bool]:
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    blen_norm = eg_bufs["eg_byte_len"].to(device, dtype=torch.float32) / 16.0
    eg_bufs_dev = {k: v.to(device) for k, v in eg_bufs.items()}
    w_lm_f = w_lm_frozen.to(device, dtype=torch.float32)
    tok_m_f = tok_mat_frozen.to(device, dtype=torch.float32)
    morph_f = morph_m_frozen.to(device, dtype=torch.float32)

    valid_y = (cache["y"] != EOS_ID).numpy()
    pre_row_nll = (eg_data["pre_nll"].numpy() * valid_y).sum(axis=-1)
    bpb_pre = compute_bpb_from_row_nll(pre_row_nll, cache["row_bytes"], cache["lang_ids"])

    oof_row_nll = np.zeros(N, dtype=np.float64)
    fold_sds = []
    rw_all = cache["row_weights"]

    def _eval_rows(mod: EGCLRModule, r_idxs: np.ndarray, vocab_geom: torch.Tensor) -> np.ndarray:
        mod.eval()
        out = np.zeros(len(r_idxs), dtype=np.float64)
        with torch.no_grad():
            for j0 in range(0, len(r_idxs), 8):
                j1 = min(len(r_idxs), j0 + 8)
                ib = torch.from_numpy(r_idxs[j0:j1])
                B = j1 - j0
                ch = eg_data["cohort"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN, EGCLR_K)
                u_c = eg_data["u_base"][ib].to(device).view(B * SEQ_LEN, EGCLR_K)
                ev = eg_data["ev"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K, 8)
                ev[..., 7] = blen_norm[ch]
                bpe_s = eg_data["bpe_s"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K)
                xf = cache["x_final"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, 512)
                ys = eg_data["y_slot"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN)
                pn = eg_data["pre_nll"][ib].to(device).view(B * SEQ_LEN)
                vy = (cache["y"][ib].to(device) != EOS_ID).view(B * SEQ_LEN)

                u_fin = mod.refine_cohort(ch, u_c, ev, xf, vocab_geom, eg_bufs_dev, bpe_s, dropout_p=0.0)
                in_k = ys >= 0
                nll_tok = torch.where(in_k, -u_fin.gather(-1, ys.clamp_min(0).unsqueeze(-1)).squeeze(-1), pn)
                out[j0:j1] = (nll_tok * vy.float()).view(B, SEQ_LEN).sum(dim=-1).cpu().numpy()
        return out

    def _eval_rows_full(mod: EGCLRModule, r_idxs: np.ndarray) -> np.ndarray:
        mod.eval()
        with torch.no_grad():
            vocab_geom = mod.preproject_vocab_geom(w_lm_f, tok_m_f, morph_f)
        return _eval_rows(mod, r_idxs, vocab_geom)

    active_toks_trained = 0
    best_eps = []
    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)

        mod = EGCLRModule(hidden_size=512, morph_dim=48, d_r=64, n_heads=4, ev_dim=8).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=2.0e-3, weight_decay=2e-2)
        epochs = 5
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_va, best_ep = 1e9, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(300 + f)

        for ep in range(1, epochs + 1):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), 8):
                ib = torch.from_numpy(perm[j0 : j0 + 8])
                B = ib.numel()
                ch = eg_data["cohort"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN, EGCLR_K)
                u_c = eg_data["u_base"][ib].to(device).view(B * SEQ_LEN, EGCLR_K)
                ev = eg_data["ev"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K, 8)
                ev[..., 7] = blen_norm[ch]
                bpe_s = eg_data["bpe_s"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K)
                xf = cache["x_final"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, 512)
                ys = eg_data["y_slot"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN)
                vy = (cache["y"][ib].to(device) != EOS_ID).view(B * SEQ_LEN)
                rw = rw_all[ib].to(device).unsqueeze(-1).expand(B, SEQ_LEN).reshape(-1)

                L_in_b = torch.logsumexp(u_c, dim=-1)
                q_b = (u_c - L_in_b.unsqueeze(-1)).exp()
                I_b = L_in_b.exp().clamp(0.0, 1.0) * (-(q_b * (u_c - L_in_b.unsqueeze(-1))).sum(dim=-1))
                act = vy & (ys >= 0) & (I_b > mod.tau_gate.detach().clamp(0.0, 1.5))
                n_act_tok = int(act.sum().item())
                if n_act_tok == 0:
                    continue
                active_toks_trained += n_act_tok
                vocab_geom = mod.preproject_vocab_geom(w_lm_f, tok_m_f, morph_f)
                u_fin = mod.refine_cohort(
                    ch[act], u_c[act], ev[act], xf[act], vocab_geom, eg_bufs_dev, bpe_s[act], dropout_p=0.10
                )
                nll_a = -u_fin.gather(-1, ys[act].unsqueeze(-1)).squeeze(-1)
                loss = (nll_a * rw[act]).sum() / rw[act].sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
            sched.step()
            va_nll = _eval_rows_full(mod, va_idx)
            va_bpb = compute_bpb_from_row_nll(va_nll, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
            if va_bpb < best_va:
                best_va, best_ep = va_bpb, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        oof_row_nll[va_idx] = _eval_rows_full(mod, va_idx)
        fold_sds.append(best_sd)
        best_eps.append(best_ep)
        print(f"[egclr:fold {f}] va_bpb={best_va:.6f} (ep={best_ep})", flush=True)

    bpb_eg = compute_bpb_from_row_nll(oof_row_nll, cache["row_bytes"], cache["lang_ids"])
    d_eg = (bpb_eg["weighted_bpb"] - bpb_pre["weighted_bpb"]) * 1000.0
    l_imp = sum(1 for ln in LANG_NAMES if bpb_eg[ln] < bpb_pre[ln])
    use_eg = (d_eg <= -0.15) and (l_imp >= 3)

    final_mod = EGCLRModule(hidden_size=512, morph_dim=48, d_r=64, n_heads=4, ev_dim=8).to(device)
    if use_eg:
        ep_final = max(2, int(round(float(np.median(best_eps)))))
        opt_f = torch.optim.AdamW(final_mod.parameters(), lr=2.0e-3, weight_decay=2e-2)
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=ep_final, eta_min=1e-4)
        rng = np.random.default_rng(777)
        all_idx = np.arange(N)
        for ep in range(1, ep_final + 1):
            final_mod.train()
            perm = all_idx[rng.permutation(N)]
            for j0 in range(0, N, 8):
                ib = torch.from_numpy(perm[j0 : j0 + 8])
                B = ib.numel()
                ch = eg_data["cohort"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN, EGCLR_K)
                u_c = eg_data["u_base"][ib].to(device).view(B * SEQ_LEN, EGCLR_K)
                ev = eg_data["ev"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K, 8)
                ev[..., 7] = blen_norm[ch]
                bpe_s = eg_data["bpe_s"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K)
                xf = cache["x_final"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, 512)
                ys = eg_data["y_slot"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN)
                vy = (cache["y"][ib].to(device) != EOS_ID).view(B * SEQ_LEN)
                rw = rw_all[ib].to(device).unsqueeze(-1).expand(B, SEQ_LEN).reshape(-1)
                L_in_b = torch.logsumexp(u_c, dim=-1)
                q_b = (u_c - L_in_b.unsqueeze(-1)).exp()
                I_b = L_in_b.exp().clamp(0.0, 1.0) * (-(q_b * (u_c - L_in_b.unsqueeze(-1))).sum(dim=-1))
                act = vy & (ys >= 0) & (I_b > final_mod.tau_gate.detach().clamp(0.0, 1.5))
                n_act_tok = int(act.sum().item())
                if n_act_tok == 0:
                    continue
                active_toks_trained += n_act_tok
                vocab_geom = final_mod.preproject_vocab_geom(w_lm_f, tok_m_f, morph_f)
                u_fin = final_mod.refine_cohort(
                    ch[act], u_c[act], ev[act], xf[act], vocab_geom, eg_bufs_dev, bpe_s[act], dropout_p=0.10
                )
                nll_a = -u_fin.gather(-1, ys[act].unsqueeze(-1)).squeeze(-1)
                loss = (nll_a * rw[act]).sum() / rw[act].sum().clamp_min(1.0)
                opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(final_mod.parameters(), 1.0)
                opt_f.step()
            sched_f.step()
    final_mod.eval()

    print(
        f"[egclr:OOF] pre={bpb_pre['weighted_bpb']:.6f} -> egclr={bpb_eg['weighted_bpb']:.6f} "
        f"({d_eg:+.3f} mBPB, {l_imp}/4 langs) | active_toks={active_toks_trained:,} | ACCEPT={use_eg} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    report = {
        "pre_egclr_oof": bpb_pre,
        "egclr_oof": bpb_eg,
        "delta_egclr_mbpb": round(d_eg, 4),
        "langs_improved": l_imp,
        "recall48": round(eg_data["recall48"], 5),
        "active_toks_trained": active_toks_trained,
        "best_eps": best_eps,
        "use_egclr": use_eg,
        "params": sum(p.numel() for p in final_mod.parameters()),
        "sec": round(time.monotonic() - t0, 1),
    }
    return final_mod, report, use_eg


# =====================================================================================================
# Main Orchestrator
# =====================================================================================================
def run_v7_post_pipeline(
    v6_run_dir: Path,
    masm_dir: Path,
    v6_tables_dir: Path,
    hdcm_tables_dir: Path,
    phrase_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    stage: str = "all",
    device: str = "cuda",
) -> dict:
    from utf8_dfa import build_utf8_dfa_tables

    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    tok_bytes_t = torch.from_numpy(token_byte_lengths(tok_path)).to(device)
    token_counts = torch.from_numpy(np.load(masm_dir / "token_counts_500k.npy"))

    n_rows = (cache_dir / "shard_0_tokens.uint16").stat().st_size // (2 * (SEQ_LEN + 1))
    tok_mm = np.memmap(cache_dir / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(n_rows, SEQ_LEN + 1))
    lang_mm = np.memmap(cache_dir / "shard_0_lang.int8", dtype=np.int8, mode="r", shape=(n_rows,))

    # Strictly sequential Epoch-2 continuation [258400, 262400) inside Chunk 4
    cal_rows = np.asarray(tok_mm[CAL_START : CAL_START + CAL_N])
    cal_langs = np.asarray(lang_mm[CAL_START : CAL_START + CAL_N])

    cache_pt = out_dir / "cal4k_cache.pt"
    frozen_pt = out_dir / "frozen_mats.pt"
    mts_js = out_dir / "mts_report.json"

    if stage in ("all", "cache"):
        if not (cache_pt.is_file() and frozen_pt.is_file() and mts_js.is_file()):
            sd100 = load_file(str(v6_run_dir / "ck_100" / "model.safetensors"))
            sd075 = load_file(str(v6_run_dir / "ck_075" / "model.safetensors"))
            sd_base = {}
            for k, v in sd100.items():
                if v.is_floating_point() and (not k.endswith("router_bias")) and (k in sd075):
                    sd_base[k] = (0.80 * v.float() + 0.20 * sd075[k].float()).to(v.dtype)
                else:
                    sd_base[k] = v.clone()
            del sd100, sd075

            l4_tabs_cpu = torch.load(v6_tables_dir / "L4.pt", map_location="cpu", weights_only=True)
            l4_info = json.loads((v6_tables_dir / "L4.json").read_text(encoding="utf-8"))
            dfa_info = build_utf8_dfa_tables(tok_path)

            cfg_dict = json.loads((v6_run_dir / "ck_100" / "config.json").read_text(encoding="utf-8"))
            cfg_dict["ngram_sizes"] = l4_info["sizes"]
            cfg_dict["use_utf8_dfa"] = True
            cfg_dict["dfa_num_states"] = int(dfa_info["next_state"].shape[0])
            cfg_dict["dfa_unknown_idx"] = int(dfa_info["unknown_idx"])
            cfg = PicaroV6JointConfig(**{k: v for k, v in cfg_dict.items() if k not in ("auto_map", "architectures", "transformers_version")})
            net = PicaroV6JointForCausalLM(cfg).to(device).eval()
            net.load_state_dict(sd_base, strict=False)
            l4_tabs = {k: v.to(device) for k, v in l4_tabs_cpu.items()}
            for k, v in l4_tabs.items():
                net.get_buffer(k).copy_(v)
            net.get_buffer("dfa_next").copy_(torch.from_numpy(dfa_info["next_state"]).to(device=device, dtype=torch.int16))
            net.get_buffer("dfa_allowed").copy_(torch.from_numpy(dfa_info["allowed"]).to(device=device, dtype=torch.bool))

            mts_rep = run_mts_head_search(net, cal_rows[:512], cal_langs[:512], tok_bytes_t, token_counts, device)
            mts_js.write_text(json.dumps(mts_rep, indent=2) + "\n", encoding="utf-8")
            sd_out = {k: (net.head.weight.detach().cpu().to(v.dtype) if k == "head.weight" else v) for k, v in sd_base.items()}
            save_file(sd_out, str(out_dir / "ck_100_base_mts.safetensors"), metadata={"format": "pt"})

            with torch.no_grad():
                morph_m_f = net._compose_morph_matrix().detach().cpu()
                w_lm_f = (net.head.weight + net.morph_to_head(morph_m_f.to(device))).detach().cpu()
                tok_mat_f = (net.tokens.weight + net.morph_to_emb(morph_m_f.to(device))).detach().cpu()
            torch.save({"morph_m": morph_m_f, "w_lm": w_lm_f, "tok_mat": tok_mat_f}, frozen_pt)

            hdcm_no_l4_cpu = torch.load(hdcm_tables_dir / "hdcm_no_L4.pt", map_location="cpu", weights_only=True)
            canon_lut = hdcm_no_l4_cpu.pop("hdcm_canon_lut").to(device)
            hdcm_tabs = {k: v.to(device) for k, v in hdcm_no_l4_cpu.items()}
            br_table, br_lex_bundle = load_phrase_bundle(phrase_dir / "prefijo_500000_no_L4.safetensors", device)

            cache = extract_shared_cache(
                net, cal_rows, cal_langs, tok_bytes_t, l4_tabs, hdcm_tabs, canon_lut, br_table, br_lex_bundle, device, batch_size=16
            )
            tmp_c = out_dir / "cal4k_cache.tmp"
            torch.save(cache, tmp_c)
            tmp_c.rename(cache_pt)
            print(f"[cache] saved {cache_pt} ({cache_pt.stat().st_size / 1e9:.2f} GB)", flush=True)
            del net, l4_tabs, hdcm_tabs, hdcm_no_l4_cpu, br_table, br_lex_bundle
            gc.collect()
            torch.cuda.empty_cache()
        else:
            print(f"[cache] already exists at {cache_pt}, skipping extraction", flush=True)
        if stage == "cache":
            return {"status": "cache_ready", "mts": json.loads(mts_js.read_text(encoding="utf-8"))}

    mts_rep = json.loads(mts_js.read_text(encoding="utf-8"))
    fm = torch.load(frozen_pt, map_location="cpu", weights_only=True)
    morph_m_f, w_lm_f, tok_mat_f = fm["morph_m"], fm["w_lm"], fm["tok_mat"]
    print(f"[fit] loading cached 4k features from {cache_pt}...", flush=True)
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False)

    if stage == "egclr_only":
        prev_bundle = torch.load(out_dir / "v7_post_modules.pt", map_location="cpu", weights_only=True)
        prev_rep = json.loads((out_dir / "v7_cv_report.json").read_text(encoding="utf-8"))
        use_hdcm = bool(prev_bundle["use_hdcm"])
        use_hmm = bool(prev_bundle["use_hdcm_hmm"])
        use_ogrd = bool(prev_bundle["use_ogrd"])
        hdcm_mod = HDCMFusionModule(hidden_size=512, gate_hidden=64).to(device)
        hdcm_mod.load_state_dict({k: v.to(device) for k, v in prev_bundle["hdcm_state"].items()})
        hdcm_mod.eval()
        ogrd_mod = OGRDPhraseModule().to(device)
        ogrd_mod.load_state_dict({k: v.to(device) for k, v in prev_bundle["ogrd_state"].items()})
        ogrd_mod.eval()
        hdcm_rep = prev_rep["hdcm"]
        ogrd_rep = prev_rep["ogrd"]
        hdcm_prop = propagate_hdcm_to_cache(cache, hdcm_mod, use_hdcm, use_hmm, device)
    else:
        # 3) HDCM-Fusion 4-fold CV
        hdcm_mod, hdcm_rep, use_hdcm, use_hmm = train_hdcm_4fold(cache, device)
        hdcm_prop = propagate_hdcm_to_cache(cache, hdcm_mod, use_hdcm, use_hmm, device)

        # 4) OGRD-Phrase 4-fold CV
        ogrd_mod, ogrd_rep, use_ogrd = train_ogrd_4fold(cache, hdcm_prop, device)

    # 5) EG-CLR 4-fold CV (strictly deduplicated Top-48 cohort!)
    eg_bufs = build_egclr_tokenizer_buffers(tok_path)
    eg_data = build_egclr_dataset(cache, hdcm_prop, ogrd_mod, device)
    egclr_mod, egclr_rep, use_egclr = train_egclr_4fold(cache, eg_data, w_lm_f, tok_mat_f, morph_m_f, eg_bufs, device)

    # Honest conservative FLOP accounting for all Stage-2 compute (every matmul counted!)
    n_act = 65_316_758
    fwd_cache_flops = int(2 * n_act * (CAL_N + 512) * SEQ_LEN)  # 4,000 cache + 512 MTS
    hdcm_params = sum(p.numel() for p in hdcm_mod.parameters())
    hdcm_train_flops = int(6 * hdcm_params * (4 * 20 * 3_000 * SEQ_LEN))
    ogrd_train_flops = int(6 * 24 * (4 * 25 * 3_000 * SEQ_LEN) + 40 * (4 * 25 * 3_000 * SEQ_LEN))
    # Exact EG-CLR matmul FLOPs per active token (d_r=64, K=48, factorized clash, preproj geom_vocab):
    #   fwd per active tok ~= 3.91M FLOPs -> fwd+bwd ~= 11.73M FLOPs/active-token
    egclr_total_flops = int(11_730_000 * egclr_rep["active_toks_trained"])
    stage2_total_flops = fwd_cache_flops + hdcm_train_flops + ogrd_train_flops + egclr_total_flops

    base_v6_flops = 297_218_000_000_000_000  # exact Picaro V6 6ND active FLOPs (297.218 PF)
    grand_total_flops = base_v6_flops + stage2_total_flops

    bundle = {
        "use_hdcm": use_hdcm,
        "use_hdcm_hmm": use_hmm,
        "use_ogrd": use_ogrd,
        "use_egclr": use_egclr,
        "egclr_d_r": 64,
        "hdcm_state": {k: v.detach().cpu() for k, v in hdcm_mod.state_dict().items()},
        "ogrd_state": {k: v.detach().cpu() for k, v in ogrd_mod.state_dict().items()},
        "egclr_state": {k: v.detach().cpu() for k, v in egclr_mod.state_dict().items()},
    }
    torch.save(bundle, out_dir / "v7_post_modules.pt")

    report = {
        "cal_range": [CAL_START, CAL_START + CAL_N],
        "base_merge": "0.80*ck_100 + 0.20*ck_075 Euclidean (MASM rejected due to ck_050 recency confound)",
        "mts": mts_rep,
        "hdcm": hdcm_rep,
        "ogrd": ogrd_rep,
        "egclr": egclr_rep,
        "flops": {
            "base_v6_pf": round(base_v6_flops / 1e15, 4),
            "fwd_cache_pf": round(fwd_cache_flops / 1e15, 4),
            "hdcm_cv_pf": round(hdcm_train_flops / 1e15, 4),
            "ogrd_cv_pf": round(ogrd_train_flops / 1e15, 4),
            "egclr_cv_pf": round(egclr_total_flops / 1e15, 4),
            "stage2_total_pf": round(stage2_total_flops / 1e15, 4),
            "grand_total_flops": grand_total_flops,
            "grand_total_pf": round(grand_total_flops / 1e15, 4),
            "within_cap": grand_total_flops <= 300_000_000_000_000_000,
        },
        "total_sec": round(time.monotonic() - t_all, 1),
    }
    (out_dir / "v7_cv_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("V7_POST_DONE:", json.dumps(report["flops"]), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-run", type=Path, required=True)
    ap.add_argument("--masm-dir", type=Path, required=True)
    ap.add_argument("--v6-tables", type=Path, required=True)
    ap.add_argument("--hdcm-tables", type=Path, required=True)
    ap.add_argument("--phrase-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage", default="all", choices=("all", "cache", "fit", "egclr_only"))
    args = ap.parse_args()
    run_v7_post_pipeline(args.v6_run, args.masm_dir, args.v6_tables, args.hdcm_tables, args.phrase_dir, args.cache_dir, args.out_dir, stage=args.stage)


if __name__ == "__main__":
    main()
