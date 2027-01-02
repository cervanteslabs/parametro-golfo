"""Unified Picaro V7 (`picaro-v7-2027`) post-training modules shared identically between
cached 4-fold CV calibration and self-contained Hugging Face FP32 inference (`PicaroV7ForCausalLM`).

Implements four orthogonal zero-retrain discoveries from `discoveries-pretrain`:
  1. `MTS` (`apply_mts_head_shrinkage`): zero-FLOP morphological tail deadband shrinkage on `head.weight`.
  2. `HDCMFusionModule`: `df/B` burst-aware `r2_sel..r8` + canonical `c3..c6` provider/altpred cascade,
     Sparse-Support PoE with relative-surprise boost, and 6-state rolling-window-aware sticky causal HMM.
  3. `OGRDPhraseModule`: entropy-centered base-oracle softmax-1 disambiguation inside `phrase_memory_v6`
     with recalibrated BPE/lexical/sticky-HMM parameters.
  4. `EGCLRModule`: zero-new-vocab-embedding Top-48 competitive logit refiner with deterministic
     48x48x6 lexical-conflict attention, Shannon co-activation gate, and exact `LSE` conservation.

All inference operations are strictly intra-document causal, batch-independent (`B=1 == B>1`),
stateless across calls, and exact FP32 probability-normalized (`|logsumexp| < 1e-5`).
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 16384
EOS_ID = 1
_NG_LOW = (1 << 14) - 1
_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_SIGN = -(1 << 63)

HDCM_K_RAW = 14
HDCM_K_CAN = 10
HDCM_K_SUPP = 24
EGCLR_K = 48


def _v7_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _v7_gpt2_u2b() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _splitmix64_bytes(b: bytes) -> int:
    h = 0x9E3779B97F4A7C15
    for byte in b:
        h = ((h ^ byte) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h = (h ^ (h >> 31)) & 0xFFFFFFFFFFFFFFFF
    if h >= (1 << 63):
        h -= 1 << 64
    return h


def build_egclr_tokenizer_buffers(tok_path: Path) -> dict[str, torch.Tensor]:
    """Build deterministic lexical-conflict lookup buffers from tokenizer.json (0 learnable params)."""
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    u2b = _v7_gpt2_u2b()
    v_size = len(vocab)

    canon_map: dict[str, int] = {}
    pref3_map: dict[str, int] = {}
    suf3_map: dict[str, int] = {}
    nc, np3, ns3 = 2, 2, 2

    canon_id = np.zeros(v_size, dtype=np.int32)
    pref3_id = np.zeros(v_size, dtype=np.int32)
    suf3_id = np.zeros(v_size, dtype=np.int32)
    byte_len = np.zeros(v_size, dtype=np.int8)
    full_hash = np.zeros(v_size, dtype=np.int64)
    pref_hashes = np.full((v_size, 16), -1, dtype=np.int64)

    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            canon_id[tid] = tid
            pref3_id[tid] = tid
            suf3_id[tid] = tid
            continue
        raw_b = bytes(u2b[ch] for ch in tok_s)
        bl = min(16, len(raw_b))
        byte_len[tid] = bl
        full_hash[tid] = _splitmix64_bytes(raw_b)
        for L in range(1, bl + 1):
            pref_hashes[tid, L - 1] = _splitmix64_bytes(raw_b[:L])
        try:
            decoded = raw_b.decode("utf-8", errors="strict")
            s = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold()
            s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn").strip()
            if not s:
                s = decoded.casefold()
            p3 = s[:3] if len(s) >= 3 else s
            s3 = s[-3:] if len(s) >= 3 else s
        except UnicodeDecodeError:
            s = f"__frag_{tid}"
            p3, s3 = s, s
        if s not in canon_map:
            canon_map[s] = nc
            nc += 1
        if p3 not in pref3_map:
            pref3_map[p3] = np3
            np3 += 1
        if s3 not in suf3_map:
            suf3_map[s3] = ns3
            ns3 += 1
        canon_id[tid] = canon_map[s]
        pref3_id[tid] = pref3_map[p3]
        suf3_id[tid] = suf3_map[s3]

    return {
        "eg_canon_id": torch.from_numpy(canon_id),
        "eg_pref3_id": torch.from_numpy(pref3_id),
        "eg_suf3_id": torch.from_numpy(suf3_id),
        "eg_byte_len": torch.from_numpy(byte_len),
        "eg_full_hash": torch.from_numpy(full_hash),
        "eg_pref_hashes": torch.from_numpy(pref_hashes),
    }


# =====================================================================================================
# 1) Morphological Tail Deadband Shrinkage (`MTS`, Discovery #08B — 0 extra params, 0 eval FLOPs)
# =====================================================================================================
def apply_mts_head_shrinkage(
    head_weight: torch.Tensor,
    token_counts: torch.Tensor,
    morph_nnz_per_tok: torch.Tensor,
    lam_max: float,
    n0: float,
    c0: float = 0.0,
) -> torch.Tensor:
    """Deadband frequency-weighted shrinkage on idiosyncratic H_head[v] toward MorphEmbed basis."""
    if lam_max <= 0.0:
        return head_weight.clone()
    w = head_weight.float()
    nv = token_counts.to(w.device, dtype=torch.float32)
    valid = (torch.arange(w.size(0), device=w.device) > 1) & (morph_nnz_per_tok.to(w.device) > 0)
    lam = float(lam_max) * (float(n0) / (nv + float(n0))) * valid.float()
    if c0 > 0.0:
        rv = w.norm(dim=-1)
        psi = ((rv - float(c0)) / (rv + 1e-6)).clamp(0.0, 1.0)
        scale = 1.0 - lam * psi
    else:
        scale = 1.0 - lam
    return (w * scale.unsqueeze(-1)).to(head_weight.dtype)


# =====================================================================================================
# 2) HDCM-Fusion (`Discovery #02`): Exact Sparse Support Extraction + PoE + 6-State Sticky HMM
# =====================================================================================================
def _hdcm_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def _hdcm_hash(ids: torch.Tensor, c: int) -> torch.Tensor:
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c)
    for k in range(c):
        h = h * _NG_P + xp[:, k : k + t]
    h = h ^ _hdcm_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _hdcm_shr(h, 27)
    h = h * _NG_M2
    h = h ^ _hdcm_shr(h, 31)
    return (h & ~_NG_LOW) ^ _NG_SIGN


def _hdcm_dlen(ids: torch.Tensor, eos_id: int = EOS_ID) -> torch.Tensor:
    b, t = ids.shape
    is_eos = ids == eos_id
    pos = torch.arange(t, device=ids.device, dtype=torch.long).view(1, t).expand(b, t)
    last_eos = torch.where(is_eos, pos, torch.full_like(pos, -1)).cummax(dim=1).values
    return pos - last_eos


def _hdcm_find(keys: torch.Tensor, q: torch.Tensor):
    if keys.numel() == 0:
        z = torch.zeros_like(q, dtype=torch.long)
        return z, torch.zeros_like(q, dtype=torch.bool)
    i = torch.searchsorted(keys, q)
    ic = i.clamp_max(keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def _gather_order_topk(
    pk: torch.Tensor,
    pa: torch.Tensor,
    h_flat: torch.Tensor,
    B_flat: torch.Tensor,
    active_flat: torch.Tensor,
    k_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract up to `k_cap` highest-count continuations per active flat position (strictly vectorized).

    Returns:
      toks:  [N, k_cap] int64 (0 where empty)
      probs: [N, k_cap] float32 (A / B, 0 where empty)
      rem_u: [N] float32 (total saved prob mass captured in top-k; escape = 1 - rem_u)
    """
    N = h_flat.numel()
    dev = h_flat.device
    toks = torch.zeros((N, k_cap), dtype=torch.int64, device=dev)
    probs = torch.zeros((N, k_cap), dtype=torch.float32, device=dev)
    if pk.numel() == 0 or not bool(active_flat.any().item()):
        return toks, probs, torch.ones((N,), dtype=torch.float32, device=dev)

    act_idx = torch.nonzero(active_flat, as_tuple=False).squeeze(-1)
    hq = h_flat[act_idx]
    lo = torch.searchsorted(pk, hq)
    hi = torch.searchsorted(pk, hq | _NG_LOW, right=True)
    cnt = (hi - lo).clamp_min(0)
    has = cnt > 0
    if not bool(has.any().item()):
        return toks, probs, torch.ones((N,), dtype=torch.float32, device=dev)

    act_idx = act_idx[has]
    lo = lo[has]
    cnt = cnt[has]
    # Fast vectorized path when max_cnt <= k_cap (almost always), otherwise cap at 64 and sort
    max_take = min(int(cnt.max().item()), 64)
    take = cnt.clamp_max(max_take)
    tot = int(take.sum().item())
    pos_rep = torch.repeat_interleave(torch.arange(act_idx.numel(), device=dev), take)
    offsets = torch.arange(tot, device=dev) - torch.repeat_interleave(torch.cumsum(take, 0) - take, take)
    p_idx = lo[pos_rep] + offsets
    cand_tok = pk[p_idx] & _NG_LOW
    cand_a = pa[p_idx].float()

    # Scatter into dense [M_act, max_take] buffer, then topk to k_cap if needed
    M_act = act_idx.numel()
    if max_take <= k_cap:
        dense_t = torch.zeros((M_act, k_cap), dtype=torch.int64, device=dev)
        dense_p = torch.zeros((M_act, k_cap), dtype=torch.float32, device=dev)
        dense_t[pos_rep, offsets] = cand_tok
        dense_p[pos_rep, offsets] = cand_a / B_flat[act_idx[pos_rep]].clamp_min(1.0)
        toks[act_idx] = dense_t
        probs[act_idx] = dense_p
    else:
        dense_t = torch.zeros((M_act, max_take), dtype=torch.int64, device=dev)
        dense_a = torch.zeros((M_act, max_take), dtype=torch.float32, device=dev)
        dense_t[pos_rep, offsets] = cand_tok
        dense_a[pos_rep, offsets] = cand_a
        # Deterministic tie-break by token id
        sort_key = dense_a - (dense_t.float() * 1e-6)
        _, top_i = torch.topk(sort_key, k=k_cap, dim=-1)
        top_t = dense_t.gather(-1, top_i)
        top_a = dense_a.gather(-1, top_i)
        toks[act_idx] = top_t
        probs[act_idx] = top_a / B_flat[act_idx].clamp_min(1.0).unsqueeze(-1)

    u_esc = (1.0 - probs.sum(dim=-1)).clamp(0.0, 1.0)
    return toks, probs, u_esc


@torch.no_grad()
def extract_hdcm_stream(
    ids: torch.Tensor,
    dlen: torch.Tensor,
    tabs: dict[str, torch.Tensor],
    order_specs: list[tuple[int, str, str]],
    k_cap: int,
    canon_lut: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Select longest-hit `provider` and second-longest `altpred` for one stream (raw or canon).

    order_specs: list of `(order, key_prefix, style)` in ascending order length:
      - style="v6":   ng_ck{o}, ng_cb{o}, ng_df{o}, ng_cs{o}, ng_cm{o}, ng_pk{o}, ng_pa{o}
      - style="hdcm": {prefix}_ck, {prefix}_cb, {prefix}_df, {prefix}_cs, {prefix}_cm, {prefix}_pk, {prefix}_pa
    """
    b, t = ids.shape
    N = b * t
    dev = ids.device
    ctx_ids = canon_lut[ids].long() if canon_lut is not None else ids
    K_ord = len(order_specs)

    hits, Bs, Dfs, Ss, Ms, hs = [], [], [], [], [], []
    ord_vals = []
    for o, pfx, style in order_specs:
        ord_vals.append(float(o))
        h = _hdcm_hash(ctx_ids, o)
        ck = tabs[f"ng_ck{o}" if style == "v6" else f"{pfx}_ck"]
        cb = tabs[f"ng_cb{o}" if style == "v6" else f"{pfx}_cb"]
        cdf = tabs[f"ng_df{o}" if style == "v6" else f"{pfx}_df"]
        cs = tabs[f"ng_cs{o}" if style == "v6" else f"{pfx}_cs"]
        cm = tabs[f"ng_cm{o}" if style == "v6" else f"{pfx}_cm"]
        ic, f = _hdcm_find(ck, h)
        f = f & (dlen >= o)
        B = torch.where(f, cb[ic], 0).float()
        Df = torch.where(f, cdf[ic], 0).float()
        S = torch.where(f, cs[ic], 0).float()
        M = torch.where(f, cm[ic], 0).float()
        f = f & (S > 0)
        Bc = B.clamp_min(1.0)
        Dfc = torch.minimum(Df.clamp_min(1.0), Bc)
        Sc = torch.minimum(S, Bc)
        Mc = torch.minimum(M, Sc)
        hits.append(f.view(N))
        Bs.append(Bc.view(N))
        Dfs.append(Dfc.view(N))
        Ss.append(Sc.view(N))
        Ms.append(Mc.view(N))
        hs.append(h.view(N))

    H_mat = torch.stack(hits, dim=-1)    # [N, K_ord] bool
    B_mat = torch.stack(Bs, dim=-1)      # [N, K_ord]
    Df_mat = torch.stack(Dfs, dim=-1)
    S_mat = torch.stack(Ss, dim=-1)
    M_mat = torch.stack(Ms, dim=-1)
    ord_t = torch.tensor(ord_vals, device=dev, dtype=torch.float32)

    idx_range = torch.arange(1, K_ord + 1, device=dev).unsqueeze(0)  # 1..K_ord (0 = miss)
    masked_idx = torch.where(H_mat, idx_range, torch.zeros_like(idx_range))
    prov_1 = masked_idx.max(dim=-1).values  # [N] in 0..K_ord
    has_prov = prov_1 > 0
    prov_0 = (prov_1 - 1).clamp_min(0)

    # Mask out prov_0 to find altpred (second longest hit)
    alt_mask = H_mat & (idx_range < prov_1.unsqueeze(-1))
    alt_1 = torch.where(alt_mask, idx_range, torch.zeros_like(idx_range)).max(dim=-1).values
    has_alt = alt_1 > 0
    alt_0 = (alt_1 - 1).clamp_min(0)

    ar = torch.arange(N, device=dev)
    p_B = torch.where(has_prov, B_mat[ar, prov_0], torch.ones_like(B_mat[:, 0]))
    p_Df = torch.where(has_prov, Df_mat[ar, prov_0], torch.zeros_like(B_mat[:, 0]))
    p_S = torch.where(has_prov, S_mat[ar, prov_0], torch.zeros_like(B_mat[:, 0]))
    p_M = torch.where(has_prov, M_mat[ar, prov_0], torch.zeros_like(B_mat[:, 0]))
    p_ord = torch.where(has_prov, ord_t[prov_0], torch.zeros_like(p_B))

    a_B = torch.where(has_alt, B_mat[ar, alt_0], torch.ones_like(B_mat[:, 0]))
    a_Df = torch.where(has_alt, Df_mat[ar, alt_0], torch.zeros_like(B_mat[:, 0]))
    a_S = torch.where(has_alt, S_mat[ar, alt_0], torch.zeros_like(B_mat[:, 0]))
    a_M = torch.where(has_alt, M_mat[ar, alt_0], torch.zeros_like(B_mat[:, 0]))
    a_ord = torch.where(has_alt, ord_t[alt_0], torch.zeros_like(a_B))

    # Gather sparse top-k continuations for provider and altpred
    prov_toks = torch.zeros((N, k_cap), dtype=torch.int64, device=dev)
    prov_probs = torch.zeros((N, k_cap), dtype=torch.float32, device=dev)
    prov_u = torch.ones((N,), dtype=torch.float32, device=dev)

    alt_toks = torch.zeros((N, k_cap), dtype=torch.int64, device=dev)
    alt_probs = torch.zeros((N, k_cap), dtype=torch.float32, device=dev)
    alt_u = torch.ones((N,), dtype=torch.float32, device=dev)

    for ki, (o, pfx, style) in enumerate(order_specs):
        pk = tabs[f"ng_pk{o}" if style == "v6" else f"{pfx}_pk"]
        pa = tabs[f"ng_pa{o}" if style == "v6" else f"{pfx}_pa"]
        m_p = has_prov & (prov_0 == ki)
        if bool(m_p.any().item()):
            pt, pp, pu = _gather_order_topk(pk, pa, hs[ki], B_mat[:, ki], m_p, k_cap)
            prov_toks = torch.where(m_p.unsqueeze(-1), pt, prov_toks)
            prov_probs = torch.where(m_p.unsqueeze(-1), pp, prov_probs)
            prov_u = torch.where(m_p, pu, prov_u)
        m_a = has_alt & (alt_0 == ki)
        if bool(m_a.any().item()):
            at, ap, au = _gather_order_topk(pk, pa, hs[ki], B_mat[:, ki], m_a, k_cap)
            alt_toks = torch.where(m_a.unsqueeze(-1), at, alt_toks)
            alt_probs = torch.where(m_a.unsqueeze(-1), ap, alt_probs)
            alt_u = torch.where(m_a, au, alt_u)

    # 12 rich stream features for HDCM gate (per flat pos)
    ctx_feats = torch.stack(
        [
            has_prov.float(),
            p_ord / 8.0,
            has_prov.float() * torch.log1p(p_B),
            has_prov.float() * torch.log1p(p_Df),
            has_prov.float() * (p_Df / p_B),
            has_prov.float() * (p_S / p_B),
            has_prov.float() * (p_M / p_B),
            has_alt.float(),
            a_ord / 8.0,
            has_alt.float() * torch.log1p(a_Df),
            has_alt.float() * (a_Df / a_B),
            has_alt.float() * (a_M / a_B),
        ],
        dim=-1,
    )  # [N, 12]

    return {
        "has_prov": has_prov.view(b, t),
        "has_alt": has_alt.view(b, t),
        "prov_toks": prov_toks.view(b, t, k_cap),
        "prov_probs": prov_probs.view(b, t, k_cap),
        "prov_u": prov_u.view(b, t),
        "alt_toks": alt_toks.view(b, t, k_cap),
        "alt_probs": alt_probs.view(b, t, k_cap),
        "alt_u": alt_u.view(b, t),
        "ctx_feats": ctx_feats.view(b, t, 12),
    }


@torch.no_grad()
def merge_hdcm_support(
    raw_st: dict[str, torch.Tensor],
    can_st: dict[str, torch.Tensor],
    k_supp: int = HDCM_K_SUPP,
) -> dict[str, torch.Tensor]:
    """Build deduplicated active support `supp_ids [B, T, k_supp]` from raw & canon streams and
    align `(q_raw_p, q_raw_a, q_can_p, q_can_a)` onto `supp_ids` cleanly in vectorized FP32."""
    b, t, _ = raw_st["prov_toks"].shape
    N = b * t
    dev = raw_st["prov_toks"].device

    # Combine candidate token IDs & scores (priority: raw_prov > can_prov > raw_alt > can_alt)
    all_t = torch.cat(
        [
            raw_st["prov_toks"].reshape(N, -1),
            can_st["prov_toks"].reshape(N, -1),
            raw_st["alt_toks"].reshape(N, -1),
            can_st["alt_toks"].reshape(N, -1),
        ],
        dim=-1,
    )  # [N, 48]
    all_p = torch.cat(
        [
            raw_st["prov_probs"].reshape(N, -1) * 4.0,
            can_st["prov_probs"].reshape(N, -1) * 2.5,
            raw_st["alt_probs"].reshape(N, -1) * 1.5,
            can_st["alt_probs"].reshape(N, -1) * 1.0,
        ],
        dim=-1,
    )
    M = all_t.size(-1)
    valid = (all_t > 1) & (all_p > 0.0)
    # Sort descending by priority score (with tiny deterministic token tie-break)
    score = torch.where(valid, all_p - all_t.float() * 1e-7, torch.full_like(all_p, -1.0))
    order = torch.argsort(score, dim=-1, descending=True)
    st = all_t.gather(-1, order)
    sv = valid.gather(-1, order)

    # Deduplicate tokens within each row: keep first occurrence of each token ID
    eq_prev = (st.unsqueeze(2) == st.unsqueeze(1)) & torch.tril(
        torch.ones((M, M), dtype=torch.bool, device=dev), diagonal=-1
    ).unsqueeze(0)
    is_first = sv & (~eq_prev.any(dim=-1))
    # Pack kept tokens to the left via stable argsort on (~is_first)
    pack_key = (~is_first).to(torch.int32) * 100 + torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
    p_ord = torch.argsort(pack_key, dim=-1)[:, :k_supp]
    supp_ids = st.gather(-1, p_ord)
    supp_mask = is_first.gather(-1, p_ord)
    supp_ids = torch.where(supp_mask, supp_ids, torch.zeros_like(supp_ids))

    def _align(src_t: torch.Tensor, src_p: torch.Tensor) -> torch.Tensor:
        st_f = src_t.reshape(N, -1)
        sp_f = src_p.reshape(N, -1)
        # [N, k_supp, k_src] exact token match
        eq = (supp_ids.unsqueeze(2) == st_f.unsqueeze(1)) & supp_mask.unsqueeze(2) & (st_f.unsqueeze(1) > 1)
        return (eq.float() * sp_f.unsqueeze(1)).sum(dim=-1)

    q_rp = _align(raw_st["prov_toks"], raw_st["prov_probs"])
    q_ra = _align(raw_st["alt_toks"], raw_st["alt_probs"])
    q_cp = _align(can_st["prov_toks"], can_st["prov_probs"])
    q_ca = _align(can_st["alt_toks"], can_st["alt_probs"])

    # Exact complement escape mass after capping support at k_supp
    u_rp = (1.0 - q_rp.sum(dim=-1)).clamp(0.0, 1.0)
    u_ra = (1.0 - q_ra.sum(dim=-1)).clamp(0.0, 1.0)
    u_cp = (1.0 - q_cp.sum(dim=-1)).clamp(0.0, 1.0)
    u_ca = (1.0 - q_ca.sum(dim=-1)).clamp(0.0, 1.0)

    return {
        "supp_ids": supp_ids.view(b, t, k_supp),
        "supp_mask": supp_mask.view(b, t, k_supp),
        "q_rp": q_rp.view(b, t, k_supp),
        "u_rp": u_rp.view(b, t),
        "q_ra": q_ra.view(b, t, k_supp),
        "u_ra": u_ra.view(b, t),
        "q_cp": q_cp.view(b, t, k_supp),
        "u_cp": u_cp.view(b, t),
        "q_ca": q_ca.view(b, t, k_supp),
        "u_ca": u_ca.view(b, t),
    }


def extract_hdcm_all(
    ids: torch.Tensor,
    tabs: dict[str, torch.Tensor],
    canon_lut: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Full deterministic HDCM table lookup & sparse-support assembly for one batch."""
    dlen = _hdcm_dlen(ids, EOS_ID)
    raw_specs = [
        (2, "hr2", "hdcm"),
        (3, "ng3", "v6"),
        (4, "ng4", "v6"),
        (5, "ng5", "v6"),
        (6, "ng6", "v6"),
        (7, "ng7", "v6"),
        (8, "hr8", "hdcm"),
    ]
    can_specs = [
        (3, "hc3", "hdcm"),
        (4, "hc4", "hdcm"),
        (5, "hc5", "hdcm"),
        (6, "hc6", "hdcm"),
    ]
    raw_st = extract_hdcm_stream(ids, dlen, tabs, raw_specs, HDCM_K_RAW, canon_lut=None)
    can_st = extract_hdcm_stream(ids, dlen, tabs, can_specs, HDCM_K_CAN, canon_lut=canon_lut)
    merged = merge_hdcm_support(raw_st, can_st, k_supp=HDCM_K_SUPP)
    b_mid = (ids[:, 0] != EOS_ID).float().unsqueeze(-1).expand_as(dlen)
    ctx = torch.cat(
        [
            torch.log1p(dlen.float()).unsqueeze(-1),
            b_mid.unsqueeze(-1),
            raw_st["ctx_feats"],
            can_st["ctx_feats"],
        ],
        dim=-1,
    )  # [B, T, 26]
    merged["ctx_feats"] = ctx
    merged["has_raw"] = raw_st["has_prov"]
    merged["has_can"] = can_st["has_prov"]
    return merged


class HDCMFusionModule(nn.Module):
    """Uncertainty-conditioned Sparse-Support PoE + Relative-Surprise Boost + 6-State Sticky HMM.

    Initialized at exact identity with frozen Picaro V6 Joint (`delta_z == 0` at init).
    Total learnable parameters: ~7.5K (MLP + strong-L2 hidden linear + 6-state HMM params).
    """

    def __init__(self, hidden_size: int = 512, gate_hidden: int = 64):
        super().__init__()
        # Input scalars: 26 (dlen, b_mid, 12 raw stats, 12 canon stats) + 3 neural uncertainty (H, lmax, margin) = 29
        self.in_dim = 29
        self.mlp1 = nn.Linear(self.in_dim, gate_hidden)
        # Outputs: [beta_raw, beta_can, kappa_raw, kappa_can, omega_raw, omega_can, gamma_roll] = 7
        self.mlp2 = nn.Linear(gate_hidden, 7)
        self.h_proj = nn.Linear(hidden_size, 7, bias=False)

        # 6-state sticky causal HMM over PoE multiplier r_g
        self.register_buffer("r_grid", torch.tensor([0.0, 0.35, 0.70, 1.0, 1.5, 2.2], dtype=torch.float32))
        self.hmm_stay_logit = nn.Parameter(torch.tensor(2.75))  # sigmoid(2.75) ~= 0.94
        self.hmm_prior_start = nn.Parameter(torch.tensor([-0.6, -0.2, 0.1, 0.4, 0.1, -0.4]))
        self.hmm_prior_mid = nn.Parameter(torch.tensor([-0.3, -0.1, 0.1, 0.3, 0.1, -0.2]))
        self.hmm_blend_logit = nn.Parameter(torch.tensor(-4.0))  # starts near 0 (static 1.0) -> smoothly activates HMM!

        with torch.no_grad():
            nn.init.zeros_(self.mlp2.weight)
            nn.init.zeros_(self.h_proj.weight)
            # Start near exact V6 identity: beta~0, kappa~0, omega~0.85, gamma_roll~0
            self.mlp2.bias.copy_(torch.tensor([-6.0, -6.0, -6.0, -6.0, 1.7, 1.7, 0.0]))

    def compute_delta_z(
        self,
        hdcm_ctx: torch.Tensor,         # [B, T, 26]
        unc_feats: torch.Tensor,        # [B, T, 3] (H_t, lmax, margin)
        x_final: torch.Tensor,          # [B, T, D]
        lp_base_s: torch.Tensor,        # [B, T, K]
        lp_v6_s: torch.Tensor,          # [B, T, K]
        supp_mask: torch.Tensor,        # [B, T, K] bool
        q_rp: torch.Tensor, u_rp: torch.Tensor,
        q_ra: torch.Tensor, u_ra: torch.Tensor,
        q_cp: torch.Tensor, u_cp: torch.Tensor,
        q_ca: torch.Tensor, u_ca: torch.Tensor,
        has_raw: torch.Tensor,          # [B, T] bool
        has_can: torch.Tensor,          # [B, T] bool
    ) -> torch.Tensor:
        """Compute unscaled Sparse-Support PoE logit delta `delta_z [B, T, K]` strictly on active support."""
        inp = torch.cat([hdcm_ctx.float(), unc_feats.float()], dim=-1)
        out = self.mlp2(F.gelu(self.mlp1(inp))) + self.h_proj(_v7_rms_norm(x_final.float()))

        beta_r = torch.sigmoid(out[..., 0]) * has_raw.float()                  # [0, 1]
        beta_c = torch.sigmoid(out[..., 1]) * has_can.float()                  # [0, 1]
        kappa_r = 0.30 * torch.sigmoid(out[..., 2]) * has_raw.float()          # [0, 0.30]
        kappa_c = 0.30 * torch.sigmoid(out[..., 3]) * has_can.float()          # [0, 0.30]
        omega_r = torch.sigmoid(out[..., 4]).unsqueeze(-1)                     # [B, T, 1]
        omega_c = torch.sigmoid(out[..., 5]).unsqueeze(-1)                     # [B, T, 1]
        gamma_roll = 0.80 * torch.tanh(out[..., 6]) * has_raw.float()          # [-0.8, 0.8]

        lp_b = lp_base_s.float().clamp(-60.0, 0.0)
        lp_v = lp_v6_s.float().clamp(-60.0, 0.0)
        p_base = lp_b.exp()
        p_v6 = lp_v.exp().clamp_min(1e-12)

        # Discounted empirical backoff distributions on active support
        tq_rp = (q_rp.float().clamp_min(0.0) + u_rp.float().clamp(0.0, 1.0).unsqueeze(-1) * p_base).clamp_min(1e-12)
        tq_ra = (q_ra.float().clamp_min(0.0) + u_ra.float().clamp(0.0, 1.0).unsqueeze(-1) * p_base).clamp_min(1e-12)
        tq_cp = (q_cp.float().clamp_min(0.0) + u_cp.float().clamp(0.0, 1.0).unsqueeze(-1) * p_base).clamp_min(1e-12)
        tq_ca = (q_ca.float().clamp_min(0.0) + u_ca.float().clamp(0.0, 1.0).unsqueeze(-1) * p_base).clamp_min(1e-12)

        tq_raw = (omega_r * tq_rp + (1.0 - omega_r) * tq_ra).clamp_min(1e-12)
        tq_can = (omega_c * tq_cp + (1.0 - omega_c) * tq_ca).clamp_min(1e-12)

        # Relative-surprise excess of specific provider over coarser altpred/base
        surp_r = torch.log((tq_rp + 1e-5) / (tq_ra + 1e-5)).clamp(-3.0, 3.0)
        surp_c = torch.log((tq_cp + 1e-5) / (tq_ca + 1e-5)).clamp(-3.0, 3.0)

        poe_r = beta_r.unsqueeze(-1) * torch.log(tq_raw / p_v6).clamp(-8.0, 8.0) + kappa_r.unsqueeze(-1) * surp_r
        poe_c = beta_c.unsqueeze(-1) * torch.log(tq_can / p_v6).clamp(-8.0, 8.0) + kappa_c.unsqueeze(-1) * surp_c
        roll = gamma_roll.unsqueeze(-1) * (lp_b - lp_v).clamp(-6.0, 6.0)

        dz = (poe_r + poe_c + roll).clamp(-10.0, 10.0)
        return dz * supp_mask.float()

    def compute_hmm_multiplier(
        self,
        ids: torch.Tensor,              # [B, T]
        lp_v6_s: torch.Tensor,          # [B, T, K]
        delta_z: torch.Tensor,          # [B, T, K]
        supp_mask: torch.Tensor,        # [B, T, K]
        supp_ids: torch.Tensor,         # [B, T, K]
        lp_v6_next: torch.Tensor,       # [B, T-1] exact lp_v6 of observed x_{t+1}
        log_p_comp: torch.Tensor,       # [B, T] log(1 - sum_{v in S_t} exp(lp_v6[v]))
    ) -> torch.Tensor:
        """Strictly causal 6-state rolling-window-aware sticky HMM returning scalar multiplier r_bar [B, T]."""
        b, t, _ = lp_v6_s.shape
        dev = ids.device
        blend = torch.sigmoid(self.hmm_blend_logit)
        if t <= 1:
            return torch.ones((b, t), device=dev, dtype=torch.float32)

        r_g = self.r_grid  # [6]
        G = r_g.numel()
        lp_v6_c = lp_v6_s[:, :-1].float().clamp(-60.0, 0.0)
        # Evaluate log-likelihood of observed x_{t+1} under all 6 states simultaneously (positions 0..T-2)
        z_g = lp_v6_c[:, :, None, :] + r_g.view(1, 1, G, 1) * delta_z[:, :-1, None, :]    # [B, T-1, G, K]
        z_g_masked = z_g.masked_fill(~supp_mask[:, :-1, None, :], -1e4)
        lse_in_g = torch.logsumexp(z_g_masked, dim=-1)                                    # [B, T-1, G]
        logZ_g = torch.logaddexp(lse_in_g, log_p_comp[:, :-1, None])                      # [B, T-1, G]

        y_obs = ids[:, 1:].unsqueeze(-1)                                                  # [B, T-1, 1]
        hit_y = (supp_ids[:, :-1, :] == y_obs) & supp_mask[:, :-1, :]                     # [B, T-1, K]
        has_y = hit_y.any(dim=-1)                                                         # [B, T-1]
        dz_y = (delta_z[:, :-1, :] * hit_y.float()).sum(dim=-1)                           # [B, T-1]
        # Exact log P^{(g)}(x_{t+1} | x_{<=t}) for each state g
        ll_g = lp_v6_next.unsqueeze(-1) + torch.where(has_y.unsqueeze(-1), r_g.view(1, 1, G) * dz_y.unsqueeze(-1), 0.0) - logZ_g
        # Normalize per-step log-likelihoods for FP32 numerical stability
        ll_g = (ll_g - ll_g.max(dim=-1, keepdim=True).values).clamp(-30.0, 0.0)
        like_g = ll_g.exp()  # [B, T-1, G]

        stay = torch.sigmoid(self.hmm_stay_logit)
        off = (1.0 - stay) / float(G - 1)
        pi_start = F.softmax(self.hmm_prior_start, dim=-1)  # [G]
        pi_mid = F.softmax(self.hmm_prior_mid, dim=-1)      # [G]
        is_start = (ids[:, 0] <= EOS_ID).unsqueeze(-1)      # [B, 1]
        pi = torch.where(is_start, pi_start.unsqueeze(0), pi_mid.unsqueeze(0))  # [B, G]

        r_out = []
        not_eos_next = (ids[:, 1:] > EOS_ID)  # [B, T-1]
        for step in range(t):
            r_bar = (pi * r_g.unsqueeze(0)).sum(dim=-1)
            r_out.append(r_bar)
            if step + 1 == t:
                break
            # Transition + observation update (strictly using x_{step+1} -> affects >= step+1 only!)
            pi_pred = stay * pi + off * (1.0 - pi)
            pi_post = pi_pred * like_g[:, step, :]
            pi_post = pi_post / pi_post.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            pi = torch.where(not_eos_next[:, step].unsqueeze(-1), pi_post, pi_start.unsqueeze(0))

        r_seq = torch.stack(r_out, dim=1)  # [B, T]
        return (1.0 - blend) * 1.0 + blend * r_seq

    def exact_nll_from_support(
        self,
        lp_v6_s: torch.Tensor,
        delta_z: torch.Tensor,
        r_mult: torch.Tensor,
        supp_mask: torch.Tensor,
        supp_ids: torch.Tensor,
        log_p_comp: torch.Tensor,
        y: torch.Tensor,
        lp_v6_y: torch.Tensor,
    ) -> torch.Tensor:
        """Exact full-vocabulary NLL in O(K_supp) without materializing [B, T, V]!"""
        dz_scaled = r_mult.unsqueeze(-1) * delta_z
        z_f = lp_v6_s.float().clamp(-60.0, 0.0) + dz_scaled
        lse_in = torch.logsumexp(z_f.masked_fill(~supp_mask, -1e4), dim=-1)
        logZ = torch.logaddexp(lse_in, log_p_comp)
        hit_y = (supp_ids == y.unsqueeze(-1)) & supp_mask
        dz_y = (dz_scaled * hit_y.float()).sum(dim=-1)
        return -(lp_v6_y + dz_y - logZ)

    def apply_full_vocab(
        self,
        lp_v6: torch.Tensor,            # [B, T, V] normalized FP32 log-probs
        supp_ids: torch.Tensor,         # [B, T, K]
        supp_mask: torch.Tensor,        # [B, T, K]
        lp_v6_s: torch.Tensor,          # [B, T, K]
        delta_z: torch.Tensor,          # [B, T, K]
        r_mult: torch.Tensor,           # [B, T]
        log_p_comp: torch.Tensor,       # [B, T]
    ) -> torch.Tensor:
        """Exact O(K_supp) full-vocabulary update preserving exact FP32 normalization."""
        dz_scaled = r_mult.unsqueeze(-1) * delta_z
        z_f = lp_v6_s.float().clamp(-60.0, 0.0) + dz_scaled
        lse_in = torch.logsumexp(z_f.masked_fill(~supp_mask, -1e4), dim=-1)
        logZ = torch.logaddexp(lse_in, log_p_comp)

        out = lp_v6.float() - logZ.unsqueeze(-1)
        # Scatter only valid support positions cleanly
        b, t, k = supp_ids.shape
        V = lp_v6.size(-1)
        flat_out = out.view(b * t, V)
        m_flat = supp_mask.view(b * t, k)
        if bool(m_flat.any().item()):
            pos_idx, slot_idx = torch.nonzero(m_flat, as_tuple=True)
            tok_idx = supp_ids.view(b * t, k)[pos_idx, slot_idx]
            new_lp = (z_f - logZ.unsqueeze(-1)).view(b * t, k)[pos_idx, slot_idx]
            flat_out[pos_idx, tok_idx] = new_lp
        out = out - out.logsumexp(dim=-1, keepdim=True)
        return out


# =====================================================================================================
# 3) OGRD-Phrase (`Discovery #01A`): Oracle-Guided Disambiguation Inside `phrase_memory_v6`
# =====================================================================================================
class OGRDPhraseModule(nn.Module):
    """Differentiable/optimizable OGRD-Phrase parameters (<25 scalars) initialized at exact V6 defaults."""

    def __init__(self):
        super().__init__()
        self.bpe_log_pen = nn.Parameter(torch.tensor(math.log(1.0 / 256.0)))
        self.lex_log_boost = nn.Parameter(torch.tensor(math.log(1.65)))
        # Depth-conditioned oracle sharpness gamma_d in (0, 1.5) & null abstention bias
        self.gamma_logits = nn.Parameter(torch.full((5,), -4.0))
        self.null_bias = nn.Parameter(torch.full((5,), -12.0))
        # Sticky HMM parameters initialized at exact Baciyelmo v2 / V6 constants
        init_starts = torch.tensor([0.005, 0.014, 0.055, 0.17, 0.34], dtype=torch.float32)
        self.start_logits = nn.Parameter(torch.logit(init_starts))
        self.cnt_pow_raw = nn.Parameter(torch.tensor(0.25))
        self.stay_logit = nn.Parameter(torch.logit(torch.tensor(0.94)))
        self.bayes_prior_logit = nn.Parameter(torch.tensor(0.0))

    def get_scalars(self) -> dict[str, torch.Tensor]:
        bpe_pen = self.bpe_log_pen.clamp(-8.0, 0.0)
        lex_boost = self.lex_log_boost.clamp(0.0, 1.5)
        gammas = torch.cat([torch.zeros(1, device=self.gamma_logits.device), 1.5 * torch.sigmoid(self.gamma_logits)])
        nulls = torch.cat([torch.full((1,), -20.0, device=self.null_bias.device), self.null_bias.clamp(-14.0, 4.0)])
        starts = torch.cat([torch.zeros(1, device=self.start_logits.device), 0.70 * torch.sigmoid(self.start_logits)])
        cnt_pow = self.cnt_pow_raw.clamp(0.0, 0.8)
        stay = 0.50 + 0.495 * torch.sigmoid(self.stay_logit)
        prior_p = torch.sigmoid(self.bayes_prior_logit).clamp(0.05, 0.95)
        return dict(
            bpe_pen=bpe_pen, lex_boost=lex_boost, gammas=gammas, nulls=nulls,
            starts=starts, cnt_pow=cnt_pow, stay=stay, prior_p=prior_p,
        )

    def apply_to_logprobs(
        self,
        lp_in: torch.Tensor,            # [B, T, V] normalized FP32 log-probs (post-HDCM + DFA)
        ids: torch.Tensor,              # [B, T]
        br_table_np: np.ndarray,
        br_lex_bundle: tuple,
        br_match_fn,
        dfa_allowed_pos: torch.Tensor | None = None,  # [B, T, V] bool optional
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply OGRD-Phrase in strict FP32; returns `(lp_out, bpe_invalid_btv, lex_seen_btv)`."""
        safe, apo, lexicon = br_lex_bundle
        sc = self.get_scalars()
        b, t, V = lp_in.shape
        dev = lp_in.device
        x_np = ids.cpu().numpy()

        ok = np.zeros_like(x_np, dtype=bool)
        ok[:, 2:] = ~(apo[x_np[:, :-2]] | apo[x_np[:, 1:-1]] | (x_np[:, :-2] <= 1) | (x_np[:, 1:-1] <= 1))
        invalid = safe[ids] & torch.from_numpy(ok).to(dev)[:, :, None]

        stops, row, col = lexicon.locations(x_np)
        seen = (
            torch.from_numpy(stops).to(dev)[:, None]
            & torch.from_numpy(~lexicon.more).to(dev)[None, :]
        )
        if len(row) > 0:
            seen[torch.from_numpy(row).to(dev), torch.from_numpy(col).to(dev)] = True
        seen = seen.view_as(invalid)

        # Log-space BPE penalty + lexical continuation prior (exact FP32!)
        lq = lp_in.float()
        lq = torch.where(invalid, lq + sc["bpe_pen"], lq)
        lq = lq - lq.logsumexp(dim=-1, keepdim=True)
        lq = torch.where(seen, lq + sc["lex_boost"], lq)
        lq = lq - lq.logsumexp(dim=-1, keepdim=True)
        q = lq.exp()

        depth_np, n_np, where_np, cand_np = br_match_fn(br_table_np, x_np)
        depth_t = torch.from_numpy(depth_np).to(dev, dtype=torch.long)
        n_t = torch.from_numpy(n_np).to(dev, dtype=torch.float32)

        if len(where_np) == 0:
            return lq, invalid, seen

        where_t = torch.from_numpy(where_np).to(dev, dtype=torch.long)
        cand_t = torch.from_numpy(cand_np).to(dev, dtype=torch.long)
        depth_flat = depth_t.view(-1)

        # Entropy-centered base oracle functional strictly over matched hits
        ent_flat = -(q * lq).sum(dim=-1).view(-1)
        lq_flat = lq.view(b * t, V)
        oracle = lq_flat[where_t, cand_t] + ent_flat[where_t]
        if dfa_allowed_pos is not None:
            ok_dfa = dfa_allowed_pos.view(b * t, V)[where_t, cand_t]
            oracle = torch.where(ok_dfa, oracle, torch.full_like(oracle, -1e4))

        g_hit = sc["gammas"][depth_flat[where_t]]
        s_hit = (g_hit * oracle).clamp(-30.0, 30.0)

        pos_max = torch.full((b * t,), -1e9, device=dev, dtype=torch.float32)
        pos_max.scatter_reduce_(0, where_t, s_hit, reduce="amax", include_self=True)
        null_b = sc["nulls"][depth_flat]
        m_all = torch.maximum(pos_max, null_b)

        exp_s = torch.exp(s_hit - m_all[where_t])
        denom = torch.exp(null_b - m_all).clone()
        denom.scatter_add_(0, where_t, exp_s)
        alpha_hit = exp_s / denom[where_t].clamp_min(1e-30)
        p_null = (torch.exp(null_b - m_all) / denom.clamp_min(1e-30)).view(b, t)

        # Observed next-token hit mass for strictly causal sticky HMM (`follow^{OGRD}`)
        actual = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)  # [B, T-1]
        y_pad = F.pad(ids[:, 1:], (0, 1), value=0).reshape(-1)
        hit_match = (cand_t == y_pad[where_t]).float() * alpha_hit
        follow_hit = torch.zeros((b * t,), device=dev, dtype=torch.float32)
        follow_hit.scatter_add_(0, where_t, hit_match)
        follow_ogrd = (follow_hit.view(b, t)[:, :-1] + p_null[:, :-1] * actual).clamp(0.0, 1.0)

        # Sticky causal HMM tracker (pure FP32 on GPU/CPU, exact eos reset, B=1 == B>1)
        start = sc["starts"][depth_t] / n_t.clamp_min(1.0).pow(sc["cnt_pow"])
        stay = sc["stay"]
        rates = []
        state = torch.zeros((b,), device=dev, dtype=torch.float32)
        not_eos = ids[:, 1:] > EOS_ID
        has_d = depth_t > 0
        for step in range(t):
            w_step = torch.where(has_d[:, step], start[:, step] + stay * state * (1.0 - start[:, step]), 0.0)
            rates.append(w_step)
            if step + 1 == t:
                break
            a_st = w_step * follow_ogrd[:, step]
            b_st = (1.0 - w_step) * actual[:, step]
            state = torch.where(not_eos[:, step], a_st / (a_st + b_st).clamp_min(1e-30), 0.0)
        rate = torch.stack(rates, dim=1)  # [B, T]

        # Exact causal Bayesian model averaging between [base, phrase_proposal]
        proposal = (actual + rate[:, :-1] * (follow_ogrd - actual)).clamp_min(1e-30)
        ll_base = actual.clamp_min(1e-30).log()
        ll_prop = proposal.log()
        ratio = (ll_prop - ll_base) * not_eos.float()
        accum = F.pad(ratio.cumsum(dim=1), (1, 0), value=0.0)
        pos_idx = torch.arange(t, device=dev).unsqueeze(0).expand(b, t)
        resets = torch.where(ids <= EOS_ID, pos_idx, torch.zeros_like(pos_idx)).cummax(dim=1).values
        log_odds = accum - accum.gather(1, resets) + torch.logit(sc["prior_p"])
        w_bayes = torch.sigmoid(log_odds.clamp(-30.0, 30.0))

        w_tot = (rate * w_bayes).clamp(0.0, 0.9999)
        eff_w = w_tot * (1.0 - p_null)
        v = (q * (1.0 - eff_w.unsqueeze(-1))).contiguous()
        add_hit = w_tot.reshape(-1)[where_t] * alpha_hit
        indx = where_t * V + cand_t
        v.view(-1).scatter_add_(0, indx, add_hit)

        lp_out = v.clamp_min(1e-30).log()
        lp_out = lp_out - lp_out.logsumexp(dim=-1, keepdim=True)
        return lp_out, invalid, seen


# =====================================================================================================
# 4) EG-CLR (`Discovery #06`): Entropy-Gated Top-48 Competitive Logit Refiner (Exact LSE Invariance!)
# =====================================================================================================
@torch.no_grad()
def select_egclr_cohort(
    lp_pre: torch.Tensor,           # [B, T, V]
    lp_base: torch.Tensor,          # [B, T, V]
    k_total: int = EGCLR_K,
    k_primary: int = 40,
) -> torch.Tensor:
    """Deterministic Top-48 cohort = Top-40(lp_pre) U Top-8(lp_base), filled from ranks 41..48 of lp_pre."""
    b, t, V = lp_pre.shape
    N = b * t
    dev = lp_pre.device
    tie = torch.arange(V, device=dev, dtype=torch.float32) * (-1e-7 / float(V))
    _, top_pre = torch.topk(lp_pre.view(N, V).float() + tie.unsqueeze(0), k=k_total, dim=-1)
    _, top_base = torch.topk(lp_base.view(N, V).float() + tie.unsqueeze(0), k=k_total - k_primary, dim=-1)

    cand = torch.cat([top_pre[:, :k_primary], top_base, top_pre[:, k_primary:]], dim=-1)  # [N, 56]
    M = cand.size(-1)
    eq_prev = (cand.unsqueeze(2) == cand.unsqueeze(1)) & torch.tril(
        torch.ones((M, M), dtype=torch.bool, device=dev), diagonal=-1
    ).unsqueeze(0)
    is_first = ~eq_prev.any(dim=-1)
    pack_key = (~is_first).to(torch.int32) * 100 + torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
    p_ord = torch.argsort(pack_key, dim=-1)[:, :k_total]
    return cand.gather(-1, p_ord).view(b, t, k_total)


class EGCLRModule(nn.Module):
    """Zero-new-vocab-embedding Top-48 competitive logit refiner with exact LSE conservation.

    Total learnable parameters: ~122K (d_r=64, H=4, factorized clash, pre-projected frozen vocab geometry).
    Strictly pointwise (fut_diff == 0.0, batch_diff == 0.0).
    """

    def __init__(self, hidden_size: int = 512, morph_dim: int = 48, d_r: int = 64, n_heads: int = 4, ev_dim: int = 8):
        super().__init__()
        self.d_r = d_r
        self.n_heads = n_heads
        self.hd = d_r // n_heads
        c_dim = (d_r * 3) // 4   # 48
        m_dim = d_r - c_dim      # 16

        # Zero new vocab embeddings: project frozen [W_head, W_tok] and MorphEmbed ONCE per batch!
        self.cand_proj = nn.Linear(hidden_size * 2, c_dim, bias=False)
        self.morph_proj = nn.Linear(morph_dim, m_dim, bias=False)
        self.ev_proj = nn.Linear(ev_dim, d_r, bias=True)
        self.ctx_film = nn.Linear(hidden_size, d_r * 2, bias=True)

        # 1-layer 4-head competitive self-attention with 6-channel lexical-conflict bias
        self.qkv = nn.Linear(d_r, d_r * 3, bias=False)
        self.attn_out = nn.Linear(d_r, d_r, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 6))

        # Pre-RMSNorm FFN (64 -> 128 -> 64)
        self.ffn_up = nn.Linear(d_r, d_r * 2, bias=False)
        self.ffn_down = nn.Linear(d_r * 2, d_r, bias=False)

        # Bounded competitive delta + factorized subtractive conflict penalty (zero-init -> exact identity!)
        self.out_head = nn.Linear(d_r, 1, bias=False)
        self.clash_i = nn.Linear(d_r, 1, bias=False)
        self.clash_j = nn.Linear(d_r, 1, bias=False)
        self.clash_r = nn.Linear(6, 1, bias=True)
        self.clash_scale = nn.Parameter(torch.tensor(-3.0))

        # Smooth Shannon co-activation entropy gate
        self.tau_gate = nn.Parameter(torch.tensor(0.25))
        self.delta_gate_raw = nn.Parameter(torch.tensor(0.35))

        with torch.no_grad():
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.clash_i.weight)
            nn.init.zeros_(self.clash_j.weight)
            nn.init.zeros_(self.clash_r.weight)
            nn.init.constant_(self.clash_r.bias, -2.0)
            nn.init.zeros_(self.ctx_film.weight)
            nn.init.zeros_(self.ctx_film.bias)

    def preproject_vocab_geom(
        self,
        w_lm_frozen: torch.Tensor,
        tok_mat_frozen: torch.Tensor,
        morph_m_frozen: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-project frozen [V, 1024] + [V, 48] -> [V, d_r] once per batch (24x faster & cheaper!)."""
        c_v = self.cand_proj(torch.cat([w_lm_frozen, tok_mat_frozen], dim=-1))
        m_v = self.morph_proj(morph_m_frozen)
        return _v7_rms_norm(torch.cat([c_v, m_v], dim=-1))

    @staticmethod
    def build_conflict_tensor(
        cohort: torch.Tensor,           # [N, K] int64
        bpe_bad_s: torch.Tensor,        # [N, K] float32 (0/1)
        eg_canon_id: torch.Tensor,      # [V]
        eg_pref3_id: torch.Tensor,      # [V]
        eg_suf3_id: torch.Tensor,       # [V]
        eg_byte_len: torch.Tensor,      # [V]
        eg_full_hash: torch.Tensor,     # [V]
        eg_pref_hashes: torch.Tensor,   # [V, 16]
    ) -> torch.Tensor:
        """Build deterministic [N, K, K, 6] lexical conflict tensor in pure vectorized PyTorch."""
        N, K = cohort.shape
        dev = cohort.device
        off_diag = ~torch.eye(K, dtype=torch.bool, device=dev).unsqueeze(0)

        cid = eg_canon_id[cohort]
        p3 = eg_pref3_id[cohort]
        s3 = eg_suf3_id[cohort]
        bl = eg_byte_len[cohort].long()
        fh = eg_full_hash[cohort]
        ph = eg_pref_hashes[cohort]  # [N, K, 16]

        same_canon = (cid.unsqueeze(2) == cid.unsqueeze(1)) & off_diag
        same_p3 = (p3.unsqueeze(2) == p3.unsqueeze(1)) & off_diag
        same_s3 = (s3.unsqueeze(2) == s3.unsqueeze(1)) & off_diag

        li = (bl - 1).clamp(0, 15)  # [N, K]
        ph_at_li = ph.unsqueeze(1).expand(-1, K, -1, -1).gather(
            3, li.unsqueeze(2).unsqueeze(3).expand(-1, -1, K, 1)
        ).squeeze(3)
        i_pref_j = (bl.unsqueeze(2) > 0) & (bl.unsqueeze(2) < bl.unsqueeze(1)) & (fh.unsqueeze(2) == ph_at_li) & off_diag
        j_pref_i = i_pref_j.transpose(1, 2)

        bpe_diff = (bpe_bad_s.unsqueeze(2) != bpe_bad_s.unsqueeze(1)) & off_diag
        return torch.stack([same_canon, i_pref_j, j_pref_i, same_p3, same_s3, bpe_diff], dim=-1).float()

    def refine_cohort(
        self,
        cohort: torch.Tensor,           # [N, K] int64
        u_base: torch.Tensor,           # [N, K] float32 pre-refiner log-probs
        ev_feats: torch.Tensor,         # [N, K, 8] float32
        x_final_n: torch.Tensor,        # [N, D] float32
        vocab_geom: torch.Tensor,       # [V, d_r] float32 pre-projected via preproject_vocab_geom
        eg_bufs: dict[str, torch.Tensor],
        bpe_bad_s: torch.Tensor,        # [N, K] float32
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        """Return exact LSE-conserving refined log-probs `u_final [N, K]`."""
        N, K = cohort.shape
        u = u_base.float()
        L_in = torch.logsumexp(u, dim=-1, keepdim=True)                # [N, 1]
        log_q = u - L_in                                               # [N, K]
        q = log_q.exp()                                                # [N, K]
        P_in = L_in.exp().clamp(0.0, 1.0)                              # [N, 1]
        H_in = -(q * log_q).sum(dim=-1, keepdim=True)                  # [N, 1]
        I_t = P_in * H_in                                              # [N, 1]

        tau = self.tau_gate.clamp(0.0, 1.5)
        dgate = F.softplus(self.delta_gate_raw).clamp_min(0.05)
        alpha = ((I_t - tau) / dgate).clamp(0.0, 1.0)                  # [N, 1]

        # Skip work on completely confident tokens (exact 0 delta when alpha == 0!)
        active_mask = alpha.squeeze(-1) > 0.0
        if not bool(active_mask.any().item()):
            return u

        if not bool(active_mask.all().item()):
            idx_a = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            u_sub = self._refine_active(
                cohort[idx_a], u[idx_a], L_in[idx_a], q[idx_a], alpha[idx_a],
                ev_feats[idx_a], x_final_n[idx_a], vocab_geom, eg_bufs, bpe_bad_s[idx_a], dropout_p
            )
            out = u.clone()
            out[idx_a] = u_sub
            return out

        return self._refine_active(
            cohort, u, L_in, q, alpha, ev_feats, x_final_n, vocab_geom, eg_bufs, bpe_bad_s, dropout_p
        )

    def _refine_active(
        self,
        cohort: torch.Tensor,
        u: torch.Tensor,
        L_in: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        ev_feats: torch.Tensor,
        x_final_n: torch.Tensor,
        vocab_geom: torch.Tensor,
        eg_bufs: dict[str, torch.Tensor],
        bpe_bad_s: torch.Tensor,
        dropout_p: float,
    ) -> torch.Tensor:
        N, K = cohort.shape
        e = F.embedding(cohort, vocab_geom) + self.ev_proj(ev_feats.float())

        shift, scale = self.ctx_film(_v7_rms_norm(x_final_n.float())).chunk(2, dim=-1)
        e = e * (1.0 + 0.5 * torch.tanh(scale.unsqueeze(1))) + shift.unsqueeze(1)

        # Deterministic 48x48x6 lexical conflict tensor
        R_t = self.build_conflict_tensor(
            cohort,
            bpe_bad_s,
            eg_bufs["eg_canon_id"],
            eg_bufs["eg_pref3_id"],
            eg_bufs["eg_suf3_id"],
            eg_bufs["eg_byte_len"],
            eg_bufs["eg_full_hash"],
            eg_bufs["eg_pref_hashes"],
        )  # [N, K, K, 6]

        # 1-layer 4-head competitive self-attention
        en = _v7_rms_norm(e)
        qkv = self.qkv(en).view(N, K, 3, self.n_heads, self.hd)
        qh = qkv[:, :, 0].transpose(1, 2)  # [N, H, K, dh]
        kh = qkv[:, :, 1].transpose(1, 2)
        vh = qkv[:, :, 2].transpose(1, 2)
        scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(self.hd)      # [N, H, K, K]
        rel_b = torch.einsum("nijk,hk->nhij", R_t, self.rel_bias)      # [N, H, K, K]
        attn = F.softmax(scores + rel_b, dim=-1)
        if dropout_p > 0.0 and self.training:
            attn = F.dropout(attn, p=dropout_p, training=True)
        h_attn = (attn @ vh).transpose(1, 2).reshape(N, K, self.d_r)
        e = e + self.attn_out(h_attn)

        # Pre-RMSNorm FFN
        e = e + self.ffn_down(F.silu(self.ffn_up(_v7_rms_norm(e))))

        # Competitive delta + factorized subtractive conflict penalty on active lexical rivals
        e_norm = _v7_rms_norm(e)
        d_comp = self.out_head(e_norm).squeeze(-1)                     # [N, K]

        any_rel = R_t.sum(dim=-1) > 0.5                                # [N, K, K]
        ci = self.clash_i(e_norm)                                      # [N, K, 1]
        cj = self.clash_j(e_norm).transpose(1, 2)                      # [N, 1, K]
        cr = self.clash_r(R_t).squeeze(-1)                             # [N, K, K]
        clash_p = torch.sigmoid(ci + cj + cr) * any_rel.float()
        d_clash = -F.softplus(self.clash_scale).clamp_max(1.5) * (clash_p * q.unsqueeze(1)).sum(dim=-1)

        delta = (d_comp + d_clash).clamp(-4.0, 4.0)
        u_tilde = u + alpha * delta
        L_new = torch.logsumexp(u_tilde, dim=-1, keepdim=True)
        # Exact partition conservation: logsumexp(u_final) == logsumexp(u_base) identically!
        return u_tilde - L_new + L_in

    def apply_full_vocab(
        self,
        lp_pre: torch.Tensor,           # [B, T, V]
        lp_base: torch.Tensor,          # [B, T, V]
        lp_v6: torch.Tensor,            # [B, T, V]
        lp_hdcm: torch.Tensor,          # [B, T, V]
        x_final: torch.Tensor,          # [B, T, D]
        bpe_invalid: torch.Tensor,      # [B, T, V] bool
        lex_seen: torch.Tensor,         # [B, T, V] bool
        w_lm_frozen: torch.Tensor,      # [V, D]
        tok_mat_frozen: torch.Tensor,   # [V, D]
        morph_m_frozen: torch.Tensor,   # [V, M]
        eg_bufs: dict[str, torch.Tensor],
        chunk_tokens: int = 4096,
    ) -> torch.Tensor:
        """Apply EG-CLR over full [B, T, V] in memory-safe chunks, preserving exact LSE."""
        b, t, V = lp_pre.shape
        N = b * t
        cohort = select_egclr_cohort(lp_pre, lp_base, k_total=EGCLR_K, k_primary=40).view(N, EGCLR_K)

        lp_pre_f = lp_pre.view(N, V).float().clamp(-60.0, 0.0)
        lp_base_f = lp_base.view(N, V).float().clamp(-60.0, 0.0)
        lp_v6_f = lp_v6.view(N, V).float().clamp(-60.0, 0.0)
        lp_hdcm_f = lp_hdcm.view(N, V).float().clamp(-60.0, 0.0)
        xf_f = x_final.view(N, -1).float()
        bpe_f = bpe_invalid.view(N, V)
        lex_f = lex_seen.view(N, V)
        blen = eg_bufs["eg_byte_len"].float() / 16.0

        out = lp_pre_f.clone()
        vocab_geom = self.preproject_vocab_geom(
            w_lm_frozen.float(), tok_mat_frozen.float(), morph_m_frozen.float()
        )

        for s0 in range(0, N, chunk_tokens):
            s1 = min(N, s0 + chunk_tokens)
            ch = cohort[s0:s1]
            u_c = lp_pre_f[s0:s1].gather(-1, ch)
            L_in = torch.logsumexp(u_c, dim=-1, keepdim=True)
            log_q = u_c - L_in
            q_c = log_q.exp()
            bpe_s = bpe_f[s0:s1].gather(-1, ch).float()
            lex_s = lex_f[s0:s1].gather(-1, ch).float()
            ev = torch.stack(
                [
                    log_q.clamp(-12.0, 0.0),
                    q_c,
                    (lp_base_f[s0:s1].gather(-1, ch) - u_c).clamp(-8.0, 8.0),
                    (lp_v6_f[s0:s1].gather(-1, ch) - u_c).clamp(-8.0, 8.0),
                    (lp_hdcm_f[s0:s1].gather(-1, ch) - u_c).clamp(-8.0, 8.0),
                    bpe_s,
                    lex_s,
                    blen[ch],
                ],
                dim=-1,
            )
            u_fin = self.refine_cohort(
                ch, u_c, ev, xf_f[s0:s1], vocab_geom, eg_bufs, bpe_s, dropout_p=0.0
            )
            out[s0:s1].scatter_(-1, ch, u_fin)

        out = out.view(b, t, V)
        return out - out.logsumexp(dim=-1, keepdim=True)
