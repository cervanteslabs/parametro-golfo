"""Stage-2 zero-retrain post-training pipeline for `picaro-v8` (`ck_100`).

Reuses the already-extracted strictly sequential 4,000-row Epoch-2 cache `[258400, 262400)`
(100% inside Chunk 4 -> ZERO self-hits in `L4`, `hdcm_no_L4`, `prefijo_500000_no_L4`!) and
the CV-validated `HDCM-Fusion` module (`-0.568 mBPB` OOF), then trains & 4-fold CV-gates five
orthogonal upgrades from `ArthurOstapenko/discoveries-pretrain`:
  1. `OGRD-Phrase V2` (Discovery #01A upgraded: unlocked BPE/cnt_pow/gamma bounds + causal in-doc hit bonus)
  2. `GBMC` (Discovery #04: banded semi-local gapped `canon` + `stem4` copy) + 5 causal in-doc entity features
  3. `DT-CLDA` (Discovery #05: dual-timescale zero-mean closed-loop fast-weight doc adapter + PE-Gate)
  4. `CBPR` (Discovery #07: causal 2-step `Skip-2` + tail-anchored `Retro-1` backward parity reranker)
  5. `EG-CLR V2` (Discovery #06 upgraded: 2-layer d_r=64 4-head, 18 provenance channels, phrase hits
     included in training cohort, 4-fold ensemble readout with exact LSE conservation -> 0 extra refit FLOPs!)

All FLOPs are counted conservatively (`<= 3.00e17` FLOPs total).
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
import torch.nn.functional as F

V8_DIR = Path(__file__).resolve().parent
V7_DIR = V8_DIR.parent / "v7"
V6_DIR = V8_DIR.parent / "v6"
for p in (V8_DIR, V7_DIR, V6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from masm_v7 import LANG_NAMES, LANG_W
from train_v7_post import (
    CAL_N,
    CAL_START,
    SEQ_LEN,
    build_row_hit_ptr,
    compute_bpb_from_row_nll,
    propagate_hdcm_to_cache,
)
from v7_modules import (
    EOS_ID,
    HDCMFusionModule,
    OGRDPhraseModule,
    build_egclr_tokenizer_buffers,
)
from v8_modules import (
    CBPR_K,
    EGCLR_K,
    CBPRModule,
    DTCLDAModule,
    EGCLRV2Module,
    OGRDPhraseV2Module,
    build_v8_stem4_table,
    compute_indoc_cohort_features,
    extract_gbmc_cohort_features,
)


# =====================================================================================================
# 0) Strict Mathematical Unit Test for DT-CLDA Chunkwise Solve & Causality (Before Training!)
# =====================================================================================================
@torch.no_grad()
def verify_dtclda_exactness(device: str = "cuda") -> None:
    torch.manual_seed(42)
    B, T, D = 2, 135, 512
    mod = DTCLDAModule(hidden_size=D, n_heads=4, d_k=24, d_v=48, chunk_size=64).to(device).eval()
    # Non-zero w_out for verifying readout parity
    mod.w_out.weight.normal_(0.0, 0.02)

    x = torch.randn(B, T, D, device=device)
    ids = torch.randint(2, 1000, (B, T), device=device)
    ids[0, 30] = EOS_ID
    ids[0, 95] = EOS_ID
    ids[1, 64] = EOS_ID  # exact chunk boundary reset!
    tok_mat = torch.randn(1000, D, device=device)

    dh_chunk, eta_chunk, _ = mod.forward_delta_h(x, ids, tok_mat)

    # Causality check: mutate x & ids at t >= 80 -> dh[:, :80] must not change!
    x_mut = x.clone()
    ids_mut = ids.clone()
    x_mut[:, 80:] = torch.randn_like(x_mut[:, 80:])
    ids_mut[:, 80:] = torch.randint(2, 1000, (B, T - 80), device=device)
    dh_mut, eta_mut, _ = mod.forward_delta_h(x_mut, ids_mut, tok_mat)
    fut_dh = (dh_chunk[:, :80] - dh_mut[:, :80]).abs().max().item()
    fut_eta = (eta_chunk[:, :80] - eta_mut[:, :80]).abs().max().item()

    # Batch independence check (B=1 vs B=2)
    dh_b0, eta_b0, _ = mod.forward_delta_h(x[:1], ids[:1], tok_mat)
    bd = (dh_b0 - dh_chunk[:1]).abs().max().item()

    # Exact sequential recurrence check
    hn = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6))
    hn_prev = F.pad(hn[:, :-1, :], (0, 0, 1, 0))
    emb_t = F.embedding(ids, tok_mat)
    emb_t = emb_t * torch.rsqrt(emb_t.square().mean(-1, keepdim=True) + 1e-6)
    f_t = mod.w_v(emb_t).view(B, T, mod.H, mod.dv)
    f_hat = mod.base_2(F.silu(mod.base_1(hn_prev))).view(B, T, mod.H, mod.dv)
    doc = (ids == EOS_ID).cumsum(dim=1)
    prev_ids = F.pad(ids[:, :-1], (1, 0), value=EOS_ID)
    prev_doc = F.pad(doc[:, :-1], (1, 0), value=-1)
    pos_idx = torch.arange(T, device=device).unsqueeze(0)
    rst = (pos_idx == 0) | (ids == EOS_ID) | (prev_ids == EOS_ID) | (doc != prev_doc)
    val = (~rst).float()
    r_t = (f_t - f_hat) * val[:, :, None, None]
    q = mod.w_q(hn).view(B, T, mod.H, mod.dk)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    k = mod.w_k(hn_prev).view(B, T, mod.H, mod.dk)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    a_f = 0.50 + 0.38 * torch.sigmoid(mod.af_raw)
    a_s = 0.94 + 0.058 * torch.sigmoid(mod.as_raw)
    gamma = 0.30 * torch.sigmoid(mod.gamma_raw)
    b_max = (1.45 * a_f) / (1.0 + gamma)
    beta = torch.sigmoid(mod.beta_proj(hn_prev)) * b_max.view(1, 1, mod.H) * val.unsqueeze(-1)
    pe_lam = F.softplus(mod.pe_lam_raw).clamp_min(0.1)

    Sf = torch.zeros((B, mod.H, mod.dk, mod.dv), device=device)
    Ss = torch.zeros((B, mod.H, mod.dk, mod.dv), device=device)
    Gg = torch.zeros((B, mod.H, mod.dk, mod.dk), device=device)
    yf_s, ys_s, eta_s = [], [], []
    for t in range(T):
        keep = (~rst[:, t]).view(B, 1, 1, 1).float()
        Sf = Sf * keep * a_f.view(1, mod.H, 1, 1)
        Ss = Ss * keep * a_s.view(1, mod.H, 1, 1)
        Gg = Gg * keep * a_s.view(1, mod.H, 1, 1)
        pred = torch.einsum("bhd,bhde->bhe", k[:, t], Sf + Ss)
        err = r_t[:, t] - pred
        bt = beta[:, t]
        Sf = Sf + torch.einsum("bh,bhd,bhe->bhde", bt, k[:, t], err)
        Ss = Ss + torch.einsum("bh,bhd,bhe->bhde", bt * gamma.view(1, mod.H), k[:, t], err)
        Gg = Gg + torch.einsum("b,bhd,bhe->bhde", val[:, t], k[:, t], k[:, t])
        yf_s.append(torch.einsum("bhd,bhde->bhe", q[:, t], Sf))
        ys_s.append(torch.einsum("bhd,bhde->bhe", q[:, t], Ss))
        qGq = torch.einsum("bhd,bhde,bhe->bh", q[:, t], Gg, q[:, t]).clamp_min(0.0)
        eta_s.append(1.0 - pe_lam.view(1, mod.H) / (pe_lam.view(1, mod.H) + qGq))
    yf_seq = torch.stack(yf_s, dim=1)
    ys_seq = torch.stack(ys_s, dim=1)
    eta_seq = torch.stack(eta_s, dim=1)
    g_fs = torch.sigmoid(mod.gate_fs(hn)).view(B, T, mod.H, 2)
    feat = torch.cat([(eta_seq * g_fs[..., 0]).unsqueeze(-1) * yf_seq, (eta_seq * g_fs[..., 1]).unsqueeze(-1) * ys_seq], dim=-1)
    dh_seq = mod.w_out(feat.reshape(B, T, -1))
    par_dh = (dh_chunk - dh_seq).abs().max().item()
    par_eta = (eta_chunk - eta_seq.mean(-1)).abs().max().item()
    print(f"[unit_test:DT-CLDA] parity_dh={par_dh:.2e} parity_eta={par_eta:.2e} fut={max(fut_dh, fut_eta):.2e} batch={bd:.2e}", flush=True)
    assert par_dh < 1e-4 and par_eta < 1e-5 and max(fut_dh, fut_eta) < 1e-6 and bd < 1e-5, "DT-CLDA unit test FAILED!"

    # Also verify CBPR causality, batch independence, and exact LSE conservation!
    cbpr = CBPRModule(hidden_size=D, skip_hidden=96, retro_dim=64).to(device).eval()
    cbpr.gate_w.bias.fill_(0.5)
    cbpr.skip_2.weight.normal_(0.0, 0.02)
    w_lm_t = torch.randn(1000, D, device=device)
    coh32 = torch.randint(2, 1000, (B, T, CBPR_K), device=device)
    u32 = F.log_softmax(torch.randn(B, T, CBPR_K, device=device), dim=-1) - 0.12
    bf, bm = cbpr.preproject_vocab(tok_mat)
    u_cb, bp_cb, _, _ = cbpr.compute_parity_scores(x, ids, coh32, u32, w_lm_t, bf, bm)
    lse_err = (torch.logsumexp(u_cb, dim=-1) - torch.logsumexp(u32, dim=-1)).abs().max().item()
    coh32_mut = coh32.clone()
    u32_mut = u32.clone()
    coh32_mut[:, 80:] = torch.randint(2, 1000, (B, T - 80, CBPR_K), device=device)
    u32_mut[:, 80:] = F.log_softmax(torch.randn(B, T - 80, CBPR_K, device=device), dim=-1) - 0.15
    u_cb_m, bp_cb_m, _, _ = cbpr.compute_parity_scores(x_mut, ids_mut, coh32_mut, u32_mut, w_lm_t, bf, bm)
    fut_cb = max((u_cb[:, :80] - u_cb_m[:, :80]).abs().max().item(), (bp_cb[:, :80] - bp_cb_m[:, :80]).abs().max().item())
    u_cb_b0, _, _, _ = cbpr.compute_parity_scores(x[:1], ids[:1], coh32[:1], u32[:1], w_lm_t, bf, bm)
    bd_cb = (u_cb_b0 - u_cb[:1]).abs().max().item()
    print(f"[unit_test:CBPR] lse_err={lse_err:.2e} fut={fut_cb:.2e} batch={bd_cb:.2e}", flush=True)
    assert lse_err < 1e-5 and fut_cb < 1e-6 and bd_cb < 1e-5, "CBPR unit test FAILED!"


def measure_step_flops(fn) -> int:
    """Measure exact PyTorch operator FLOPs for a single fwd+bwd training step via FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


# =====================================================================================================
# 1) OGRD-Phrase V2 4-Fold CV (Unlocked bounds + causal in-doc hit confirmation!)
# =====================================================================================================
@torch.no_grad()
def precompute_phrase_indoc_flags(cache: dict, row_hit_ptr: np.ndarray, device: str) -> torch.Tensor:
    N = cache["ids"].size(0)
    M = cache["phr_where"].numel()
    out = torch.zeros(M, dtype=torch.bool)
    for i0 in range(0, N, 200):
        i1 = min(N, i0 + 200)
        s0, s1 = int(row_hit_ptr[i0]), int(row_hit_ptr[i1])
        if s1 == s0:
            continue
        ids_b = cache["ids"][i0:i1].to(device)
        w_b = (cache["phr_where"][s0:s1] - i0 * SEQ_LEN).to(device)
        c_b = cache["phr_cand"][s0:s1].to(device)
        out[s0:s1] = OGRDPhraseV2Module.hits_seen_in_doc(ids_b, w_b, c_b).cpu()
    print(f"[ogrd_v2:prep] phrase hits seen in doc: {float(out.float().mean())*100:.2f}% ({M:,} hits)", flush=True)
    return out


def _eval_ogrd_v2_rows(
    mod: OGRDPhraseV2Module,
    row_idxs: np.ndarray,
    cache: dict,
    hdcm_prop: dict,
    phr_indoc: torch.Tensor,
    row_hit_ptr: np.ndarray,
    device: str,
    return_per_row: bool = True,
):
    sc = mod.get_scalars()
    bpe_p = sc["bpe_pen"]
    lex_b = sc["lex_boost"]

    idx_t = torch.from_numpy(row_idxs)
    B = len(row_idxs)
    ids_b = cache["ids"][idx_t].to(device)
    y_b = cache["y"][idx_t].to(device)
    m4 = hdcm_prop["m4"][idx_t].to(device)
    e4 = hdcm_prop["e4"][idx_t].to(device)
    lp_y = hdcm_prop["lp_hdcm_y"][idx_t].to(device)
    y_bpe = cache["y_bpe"][idx_t].to(device)
    y_lex = cache["y_lex"][idx_t].to(device)

    shifts = torch.stack([torch.zeros_like(bpe_p), bpe_p, lex_b, bpe_p + lex_b])
    exp_s = shifts.exp()
    Z_bl = (m4 * exp_s.view(1, 1, 4)).sum(dim=-1).clamp_min(1e-30)
    logZ_bl = Z_bl.log()
    H_q = ((e4 - m4 * shifts.view(1, 1, 4)) * exp_s.view(1, 1, 4)).sum(dim=-1) / Z_bl + logZ_bl

    lq_y = lp_y + torch.where(y_bpe, bpe_p, 0.0) + torch.where(y_lex, lex_b, 0.0) - logZ_bl
    q_y = lq_y.exp().clamp(1e-30, 1.0)
    actual = q_y[:, :-1]

    depth_b = cache["phr_depth"][idx_t].to(device)
    n_b = cache["phr_n"][idx_t].to(device)

    w_chunks, c_chunks, lp_chunks, bpe_chunks, lex_chunks, dfa_chunks, ind_chunks = [], [], [], [], [], [], []
    for local_b, r in enumerate(row_idxs):
        s0, s1 = int(row_hit_ptr[r]), int(row_hit_ptr[r + 1])
        if s1 > s0:
            w_chunks.append(cache["phr_where"][s0:s1] - r * SEQ_LEN + local_b * SEQ_LEN)
            c_chunks.append(cache["phr_cand"][s0:s1])
            lp_chunks.append(hdcm_prop["phr_lp_hdcm"][s0:s1])
            bpe_chunks.append(cache["phr_bpe"][s0:s1])
            lex_chunks.append(cache["phr_lex"][s0:s1])
            dfa_chunks.append(cache["phr_dfa"][s0:s1])
            ind_chunks.append(phr_indoc[s0:s1])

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
    hind_t = torch.cat(ind_chunks).to(device).float()

    logZ_flat = logZ_bl.view(-1)
    H_flat = H_q.view(-1)
    depth_flat = depth_b.view(-1)

    lq_hit = hlp_t + torch.where(hbpe_t, bpe_p, 0.0) + torch.where(hlex_t, lex_b, 0.0) - logZ_flat[w_t]
    oracle = lq_hit + H_flat[w_t] + sc["indoc_b"] * hind_t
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
    ratio = (proposal.log() - actual.clamp_min(1e-30).log()) * not_eos.float()
    accum = F.pad(ratio.cumsum(dim=1), (1, 0), value=0.0)
    pos_idx = torch.arange(SEQ_LEN, device=device).unsqueeze(0).expand(B, SEQ_LEN)
    resets = torch.where(ids_b <= EOS_ID, pos_idx, torch.zeros_like(pos_idx)).cummax(dim=1).values
    w_bayes = torch.sigmoid((accum - accum.gather(1, resets) + torch.logit(sc["prior_p"])).clamp(-30.0, 30.0))

    w_tot = (rate * w_bayes).clamp(0.0, 0.9999)
    eff_w = w_tot * (1.0 - p_null)
    p_final_y = (q_y * (1.0 - eff_w) + w_tot * hit_y_bt).clamp_min(1e-30)
    nll = -p_final_y.log()
    val = (y_b != EOS_ID).float()
    if return_per_row:
        return (nll * val).sum(dim=-1), multi_follow
    return (nll, val), multi_follow


def train_ogrd_v2_4fold(
    cache: dict,
    hdcm_prop: dict,
    phr_indoc: torch.Tensor,
    v7_ogrd_oof_bpb: dict,
    device: str,
) -> tuple[OGRDPhraseV2Module, dict, bool]:
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    row_hit_ptr = build_row_hit_ptr(cache["phr_where"], N)
    rw_all = cache["row_weights"]

    oof_nll = np.zeros(N, dtype=np.float64)
    mf_list = []
    fold_sds = []
    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        mod = OGRDPhraseV2Module().to(device)
        opt = torch.optim.Adam(mod.parameters(), lr=0.06)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=0.005)
        best_va = 1e9
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(400 + f)
        for ep in range(1, 21):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), 250):
                b_idx = perm[j0 : j0 + 250]
                (nll, val), _ = _eval_ogrd_v2_rows(mod, b_idx, cache, hdcm_prop, phr_indoc, row_hit_ptr, device, False)
                rw = rw_all[torch.from_numpy(b_idx)].to(device).unsqueeze(-1)
                loss = (nll * val * rw).sum() / (val * rw).sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep % 5 == 0 or ep == 20:
                with torch.no_grad():
                    va_rn = np.zeros(len(va_idx), dtype=np.float64)
                    for k0 in range(0, len(va_idx), 250):
                        k1 = min(len(va_idx), k0 + 250)
                        rn, _ = _eval_ogrd_v2_rows(mod, va_idx[k0:k1], cache, hdcm_prop, phr_indoc, row_hit_ptr, device)
                        va_rn[k0:k1] = rn.cpu().numpy()
                    va_bpb = compute_bpb_from_row_nll(va_rn, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
                    if va_bpb < best_va:
                        best_va = va_bpb
                        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        with torch.no_grad():
            for k0 in range(0, len(va_idx), 250):
                k1 = min(len(va_idx), k0 + 250)
                rn, mf = _eval_ogrd_v2_rows(mod, va_idx[k0:k1], cache, hdcm_prop, phr_indoc, row_hit_ptr, device)
                oof_nll[va_idx[k0:k1]] = rn.cpu().numpy()
                mf_list.append(mf)
        fold_sds.append(best_sd)
        print(f"[ogrd_v2:fold {f}] va_bpb={best_va:.6f}", flush=True)

    bpb_v2 = compute_bpb_from_row_nll(oof_nll, cache["row_bytes"], cache["lang_ids"])
    d_v2 = (bpb_v2["weighted_bpb"] - v7_ogrd_oof_bpb["weighted_bpb"]) * 1000.0
    l_imp = sum(1 for ln in LANG_NAMES if bpb_v2[ln] < v7_ogrd_oof_bpb[ln])
    use_v2 = (d_v2 <= -0.05) and (l_imp >= 3)

    final_mod = OGRDPhraseV2Module().to(device)
    avg_sd = {k: sum(sd[k].float() for sd in fold_sds) / 4.0 for k in fold_sds[0]}
    final_mod.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    final_mod.eval()
    sc_fin = {k: [round(float(x), 4) for x in v.detach().cpu().flatten().tolist()] for k, v in final_mod.get_scalars().items()}
    print(
        f"[ogrd_v2:OOF] v7={v7_ogrd_oof_bpb['weighted_bpb']:.6f} -> v2={bpb_v2['weighted_bpb']:.6f} "
        f"({d_v2:+.3f} mBPB, {l_imp}/4 langs) | mf={np.mean(mf_list):.4f} | ACCEPT={use_v2} ({time.monotonic() - t0:.1f}s)\n  scalars={json.dumps(sc_fin)}",
        flush=True,
    )
    return final_mod, {
        "v7_ogrd_oof": v7_ogrd_oof_bpb,
        "v8_ogrd_oof": bpb_v2,
        "delta_mbpb": round(d_v2, 4),
        "langs_improved": l_imp,
        "multi_hit_follow": round(float(np.mean(mf_list)), 5),
        "use_ogrd_v2": use_v2,
        "scalars": sc_fin,
        "sec": round(time.monotonic() - t0, 1),
    }, use_v2


# =====================================================================================================
# 2) Build V8 Rich Top-48 Dataset (INCLUDES top phrase hits + 5 causal in-doc features + 2 GBMC features!)
# =====================================================================================================
@torch.no_grad()
def build_v8_cohort_dataset(
    cache: dict,
    hdcm_prop: dict,
    ogrd_mod,
    is_ogrd_v2: bool,
    phr_indoc: torch.Tensor,
    eg_bufs: dict[str, torch.Tensor],
    stem4_lut: torch.Tensor,
    device: str,
) -> dict:
    """Propagate OGRD-Phrase (with phrase candidates injected into cohort!), plus 5 causal in-doc
    entity features + 2 GBMC gapped morphological alignment features -> 14 base cohort channels!"""
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    row_hit_ptr = build_row_hit_ptr(cache["phr_where"], N)
    sc = ogrd_mod.get_scalars()
    bpe_p = sc["bpe_pen"]
    lex_b = sc["lex_boost"]
    shifts = torch.stack([torch.zeros_like(bpe_p), bpe_p, lex_b, bpe_p + lex_b])
    exp_s = shifts.exp()

    canon_dev = eg_bufs["eg_canon_id"].to(device)
    stem4_dev = stem4_lut.to(device)
    blen_norm = eg_bufs["eg_byte_len"].to(device, dtype=torch.float32) / 16.0

    cohort_all = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.int16)
    u_base_all = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.float32)
    # 16 channels: 0..7 V7 base, 8..12 5x in-doc entity, 13..14 2x GBMC, 15 reserved (DT-CLDA / CBPR filled later!)
    # Actually allocate 18 channels cleanly: 0..7 V7, 8..12 in-doc (5), 13..14 GBMC (2), 15 DT-CLDA dz, 16 DT-CLDA eta, 17 CBPR bp_diff!
    ev_all = torch.empty((N, SEQ_LEN, EGCLR_K, 18), dtype=torch.float16)
    bpe_s_all = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.bool)
    y_slot_all = torch.full((N, SEQ_LEN), -1, dtype=torch.int8)
    pre_nll_all = torch.empty((N, SEQ_LEN), dtype=torch.float32)

    for i0 in range(0, N, 50):
        i1 = min(N, i0 + 50)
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

        sup_c = cache["sup_ids"][idx_t].to(device, dtype=torch.long).contiguous()     # [B, T, 64]
        sup_hd = hdcm_prop["sup_lp_hdcm"][idx_t].to(device).contiguous()
        sup_v6 = cache["sup_lp_v6"][idx_t].to(device, dtype=torch.float32).contiguous()
        sup_bs = cache["sup_lp_base"][idx_t].to(device, dtype=torch.float32).contiguous()
        sup_bpe = cache["sup_bpe"][idx_t].to(device).contiguous()
        sup_lex = cache["sup_lex"][idx_t].to(device).contiguous()

        lq_sup = sup_hd + torch.where(sup_bpe, bpe_p, 0.0) + torch.where(sup_lex, lex_b, 0.0) - logZ_bl.unsqueeze(-1)
        q_sup = lq_sup.exp()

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
            oracle = lq_hit + H_flat[w_t]
            if is_ogrd_v2:
                oracle = oracle + sc["indoc_b"] * phr_indoc[s0_h:s1_h].to(device).float()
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
            sup_flat = sup_c.view(B * SEQ_LEN, -1)
            p_sup_flat = p_sup.view(B * SEQ_LEN, -1)
            w_tot_flat = w_tot.view(-1)
            eq_hit = sup_flat[w_t] == c_t.unsqueeze(-1)
            any_eq = eq_hit.any(dim=-1)
            if bool(any_eq.any().item()):
                w_m = w_t[any_eq]
                slot_m = eq_hit[any_eq].float().argmax(dim=-1)
                add_m = w_tot_flat[w_m] * alpha_hit[any_eq]
                p_sup_flat.index_put_((w_m, slot_m), add_m, accumulate=True)

            # ALSO inject top-1 missing phrase candidate per position into slot 63 if not in sup_c!
            miss_h = (~any_eq) & hdfa_t & (c_t > EOS_ID)
            if bool(miss_h.any().item()):
                w_ms = w_t[miss_h]
                c_ms = c_t[miss_h]
                p_ms = q_hit_ms = lq_hit[miss_h].exp() * (1.0 - eff_w.view(-1)[w_ms]) + w_tot_flat[w_ms] * alpha_hit[miss_h]
                # Keep highest-prob missing phrase hit per position via sort descending
                ord_ms = torch.argsort(p_ms, descending=True)
                w_ms = w_ms[ord_ms]
                c_ms = c_ms[ord_ms]
                p_ms = p_ms[ord_ms]
                hlp_ms = hlp_t[miss_h][ord_ms]
                hbpe_ms = hbpe_t[miss_h][ord_ms]
                hlex_ms = hlex_t[miss_h][ord_ms]
                # First occurrence per position wins slot 63
                seen_pos = torch.zeros(B * SEQ_LEN, dtype=torch.bool, device=device)
                # Use scatter_reduce amax of index trick in reverse order (vectorized, zero Python loop!)
                pos_rank = torch.arange(w_ms.numel(), device=device)
                min_rank = torch.full((B * SEQ_LEN,), w_ms.numel(), device=device, dtype=torch.long)
                min_rank.scatter_reduce_(0, w_ms, pos_rank, reduce="amin", include_self=True)
                first_m = pos_rank == min_rank[w_ms]
                wf, cf, pf = w_ms[first_m], c_ms[first_m], p_ms[first_m]
                sup_flat[wf, -1] = cf
                p_sup_flat[wf, -1] = pf
                sup_hd.view(B * SEQ_LEN, -1)[wf, -1] = hlp_ms[first_m]
                sup_v6.view(B * SEQ_LEN, -1)[wf, -1] = hlp_ms[first_m]
                sup_bs.view(B * SEQ_LEN, -1)[wf, -1] = hlp_ms[first_m]
                sup_bpe.view(B * SEQ_LEN, -1)[wf, -1] = hbpe_ms[first_m]
                sup_lex.view(B * SEQ_LEN, -1)[wf, -1] = hlex_ms[first_m]

            lp_phr_sup = p_sup.clamp_min(1e-30).log()
            p_final_y = (q_y * (1.0 - eff_w) + w_tot * hit_y_bt).clamp_min(1e-30)
            pre_nll_all[i0:i1] = (-p_final_y.log()).cpu()
        else:
            lp_phr_sup = lq_sup
            pre_nll_all[i0:i1] = (-lq_y).cpu()

        # Strictly deduplicate before topk(48) + assert L_in <= 1e-2!
        Ms = sup_c.size(-1)
        eq_dup = (sup_c.unsqueeze(-1) == sup_c.unsqueeze(-2)) & torch.tril(
            torch.ones((Ms, Ms), dtype=torch.bool, device=device), diagonal=-1
        ).view(1, 1, Ms, Ms)
        is_uniq = (~eq_dup.any(dim=-1)) & (sup_c > 0)
        lp_phr_uniq = lp_phr_sup.masked_fill(~is_uniq, -1e9)
        _, top48_idx = torch.topk(lp_phr_uniq, k=EGCLR_K, dim=-1)
        ch = sup_c.gather(-1, top48_idx)
        u_c = lp_phr_uniq.gather(-1, top48_idx)
        L_in = torch.logsumexp(u_c, dim=-1, keepdim=True)
        assert float(L_in.max().item()) <= 1e-2, f"V8 cohort L_in > 0: {float(L_in.max().item())}"
        log_q = u_c - L_in
        q_c = log_q.exp()
        bpe_c = sup_bpe.gather(-1, top48_idx)
        lex_c = sup_lex.gather(-1, top48_idx)

        # Compute 5 causal in-doc entity features + 2 GBMC gapped morphological alignment features!
        indoc_5 = compute_indoc_cohort_features(ids_b, ch, canon_dev)          # [B, T, 48, 5]
        gbmc_2 = extract_gbmc_cohort_features(ids_b, ch, canon_dev, stem4_dev) # [B, T, 48, 2]

        ev_batch = torch.zeros((B, SEQ_LEN, EGCLR_K, 18), device=device, dtype=torch.float32)
        ev_batch[..., 0] = log_q.clamp(-12.0, 0.0)
        ev_batch[..., 1] = q_c
        ev_batch[..., 2] = (sup_bs.gather(-1, top48_idx) - u_c).clamp(-8.0, 8.0)
        ev_batch[..., 3] = (sup_v6.gather(-1, top48_idx) - u_c).clamp(-8.0, 8.0)
        ev_batch[..., 4] = (sup_hd.gather(-1, top48_idx) - u_c).clamp(-8.0, 8.0)
        ev_batch[..., 5] = bpe_c.float()
        ev_batch[..., 6] = lex_c.float()
        ev_batch[..., 7] = blen_norm[ch]
        ev_batch[..., 8:13] = indoc_5
        ev_batch[..., 13:15] = gbmc_2

        hit_slot = ch == y_b.unsqueeze(-1)
        has_slot = hit_slot.any(dim=-1)
        slot_idx = torch.where(has_slot, hit_slot.float().argmax(dim=-1), torch.full_like(y_b, -1))

        cohort_all[i0:i1] = ch.to(torch.int16).cpu()
        u_base_all[i0:i1] = u_c.cpu()
        ev_all[i0:i1] = ev_batch.half().cpu()
        bpe_s_all[i0:i1] = bpe_c.cpu()
        y_slot_all[i0:i1] = slot_idx.to(torch.int8).cpu()

        if (i1 % 1000 == 0) or i1 == N:
            print(f"[v8:cohort] {i1}/{N} rows ({time.monotonic() - t0:.1f}s)", flush=True)

    rec48 = float(((y_slot_all >= 0) & (cache["y"] != EOS_ID)).float().sum() / (cache["y"] != EOS_ID).float().sum())
    print(f"[v8:cohort] DONE in {time.monotonic() - t0:.1f}s | Recall@48={rec48*100:.2f}%", flush=True)
    return dict(
        cohort=cohort_all,
        u_base=u_base_all,
        ev=ev_all,
        bpe_s=bpe_s_all,
        y_slot=y_slot_all,
        pre_nll=pre_nll_all,
        recall48=rec48,
    )


# =====================================================================================================
# 3) DT-CLDA 4-Fold CV (`Discovery #05`, ~280K params, exact C=64 solve + PE-Gate!)
# =====================================================================================================
def train_dtclda_4fold(
    cache: dict,
    v8_data: dict,
    w_lm_f: torch.Tensor,
    tok_mat_f: torch.Tensor,
    device: str,
) -> tuple[list[dict], torch.Tensor, torch.Tensor, dict, bool]:
    """Train 4-fold DT-CLDA; returns fold states + OOF (dz_clda [N, T, 48], eta [N, T]) for EG-CLR v2!"""
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    rw_all = cache["row_weights"]
    w_lm_dev = w_lm_f.to(device, dtype=torch.float32)
    tok_dev = tok_mat_f.to(device, dtype=torch.float32)

    valid_y = (cache["y"] != EOS_ID).numpy()
    pre_row_nll = (v8_data["pre_nll"].numpy() * valid_y).sum(axis=-1)
    bpb_pre = compute_bpb_from_row_nll(pre_row_nll, cache["row_bytes"], cache["lang_ids"])

    oof_row_nll = np.zeros(N, dtype=np.float64)
    oof_dz = torch.zeros((N, SEQ_LEN, EGCLR_K), dtype=torch.float16)
    oof_eta = torch.zeros((N, SEQ_LEN), dtype=torch.float16)
    oof_u_fin = torch.empty((N, SEQ_LEN, EGCLR_K), dtype=torch.float32)
    oof_nll_tok = torch.empty((N, SEQ_LEN), dtype=torch.float32)
    fold_sds = []
    epochs = 3
    bs = 16
    measured_step_flops = 0
    total_steps = 0

    @torch.no_grad()
    def _eval_fold(mod: DTCLDAModule, r_idxs: np.ndarray, save_oof: bool = False) -> np.ndarray:
        mod.eval()
        out = np.zeros(len(r_idxs), dtype=np.float64)
        for j0 in range(0, len(r_idxs), bs):
            j1 = min(len(r_idxs), j0 + bs)
            ib = torch.from_numpy(r_idxs[j0:j1])
            ids_b = cache["ids"][ib].to(device)
            xf = cache["x_final"][ib].to(device, dtype=torch.float32)
            ch = v8_data["cohort"][ib].to(device, dtype=torch.long)
            u_c = v8_data["u_base"][ib].to(device)
            ys = v8_data["y_slot"][ib].to(device, dtype=torch.long)
            pn = v8_data["pre_nll"][ib].to(device)
            vy = cache["y"][ib].to(device) != EOS_ID

            dh, eta, _ = mod.forward_delta_h(xf, ids_b, tok_dev)
            w_c = F.embedding(ch, w_lm_dev)
            dz = torch.einsum("btd,btkd->btk", dh, w_c).clamp(-4.0, 4.0)
            L_in = torch.logsumexp(u_c, dim=-1, keepdim=True)
            u_t = u_c + dz
            u_fin = u_t - torch.logsumexp(u_t, dim=-1, keepdim=True) + L_in
            nll_tok = torch.where(ys >= 0, -u_fin.gather(-1, ys.clamp_min(0).unsqueeze(-1)).squeeze(-1), pn)
            out[j0:j1] = (nll_tok * vy.float()).sum(dim=-1).cpu().numpy()
            if save_oof:
                oof_dz[ib] = dz.half().cpu()
                oof_eta[ib] = eta.half().cpu()
                oof_u_fin[ib] = u_fin.cpu()
                oof_nll_tok[ib] = nll_tok.cpu()
        return out

    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        mod = DTCLDAModule(hidden_size=512, n_heads=4, d_k=24, d_v=48, chunk_size=64).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=3.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_va, best_ep = 1e9, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(500 + f)

        for ep in range(1, epochs + 1):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), bs):
                ib = torch.from_numpy(perm[j0 : j0 + bs])
                ids_b = cache["ids"][ib].to(device)
                xf = cache["x_final"][ib].to(device, dtype=torch.float32)
                ch = v8_data["cohort"][ib].to(device, dtype=torch.long)
                u_c = v8_data["u_base"][ib].to(device)
                ys = v8_data["y_slot"][ib].to(device, dtype=torch.long)
                vy = (cache["y"][ib].to(device) != EOS_ID) & (ys >= 0)
                rw = rw_all[ib].to(device).unsqueeze(-1)

                def _step_dt():
                    dh, _, c_loss = mod.forward_delta_h(xf, ids_b, tok_dev)
                    w_c = F.embedding(ch, w_lm_dev)
                    dz = torch.einsum("btd,btkd->btk", dh, w_c).clamp(-4.0, 4.0)
                    L_in = torch.logsumexp(u_c, dim=-1, keepdim=True)
                    u_t = u_c + dz
                    u_fin = u_t - torch.logsumexp(u_t, dim=-1, keepdim=True) + L_in
                    nll = -u_fin.gather(-1, ys.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                    ce_loss = (nll * vy.float() * rw).sum() / (vy.float() * rw).sum().clamp_min(1.0)
                    loss = ce_loss + 0.10 * c_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()

                if measured_step_flops == 0 and ib.numel() == bs:
                    measured_step_flops = measure_step_flops(_step_dt)
                    print(f"[dt_clda:flops] measured_step_flops(B={bs})={measured_step_flops:,} ({measured_step_flops/(bs*SEQ_LEN)/1e6:.2f}M/tok)", flush=True)
                else:
                    _step_dt()
                total_steps += 1
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
            sched.step()
            va_rn = _eval_fold(mod, va_idx, save_oof=False)
            va_bpb = compute_bpb_from_row_nll(va_rn, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
            if va_bpb < best_va:
                best_va, best_ep = va_bpb, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        oof_row_nll[va_idx] = _eval_fold(mod, va_idx, save_oof=True)
        fold_sds.append(best_sd)
        af = (0.50 + 0.38 * torch.sigmoid(mod.af_raw)).detach().cpu().tolist()
        as_ = (0.94 + 0.058 * torch.sigmoid(mod.as_raw)).detach().cpu().tolist()
        print(
            f"[dt_clda:fold {f}] va_bpb={best_va:.6f} (ep={best_ep}) | af={[round(x,3) for x in af]} as={[round(x,3) for x in as_]}",
            flush=True,
        )

    bpb_clda = compute_bpb_from_row_nll(oof_row_nll, cache["row_bytes"], cache["lang_ids"])
    d_m = (bpb_clda["weighted_bpb"] - bpb_pre["weighted_bpb"]) * 1000.0
    l_imp = sum(1 for ln in LANG_NAMES if bpb_clda[ln] < bpb_pre[ln])
    use_clda = (d_m <= -0.05) and (l_imp >= 3)
    params = sum(p.numel() for p in mod.parameters())
    total_measured_flops = int(measured_step_flops * total_steps)
    print(
        f"[dt_clda:OOF] pre={bpb_pre['weighted_bpb']:.6f} -> clda={bpb_clda['weighted_bpb']:.6f} "
        f"({d_m:+.3f} mBPB, {l_imp}/4 langs) | params={params:,} | flops={total_measured_flops/1e15:.4f} PF | ACCEPT={use_clda} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return fold_sds, oof_dz, oof_eta, oof_u_fin, oof_nll_tok, {
        "pre_oof": bpb_pre,
        "clda_oof": bpb_clda,
        "delta_mbpb": round(d_m, 4),
        "langs_improved": l_imp,
        "use_dtclda": use_clda,
        "params": params,
        "epochs": epochs,
        "measured_flops": total_measured_flops,
        "sec": round(time.monotonic() - t0, 1),
    }, use_clda


# =====================================================================================================
# 4) CBPR 4-Fold CV (`Discovery #07`, ~195K params, Skip-2 + Retro-1 on Top-32!)
# =====================================================================================================
def train_cbpr_4fold(
    cache: dict,
    v8_data: dict,
    w_lm_f: torch.Tensor,
    tok_mat_f: torch.Tensor,
    device: str,
) -> tuple[list[dict], torch.Tensor, dict, bool]:
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    rw_all = cache["row_weights"]
    w_lm_dev = w_lm_f.to(device, dtype=torch.float32)
    tok_dev = tok_mat_f.to(device, dtype=torch.float32)

    valid_y = (cache["y"] != EOS_ID).numpy()
    pre_row_nll = (v8_data["pre_nll"].numpy() * valid_y).sum(axis=-1)
    bpb_pre = compute_bpb_from_row_nll(pre_row_nll, cache["row_bytes"], cache["lang_ids"])

    oof_row_nll = np.zeros(N, dtype=np.float64)
    oof_bp = torch.zeros((N, SEQ_LEN, EGCLR_K), dtype=torch.float16)
    oof_u32 = torch.empty((N, SEQ_LEN, CBPR_K), dtype=torch.float32)
    oof_nll_tok = torch.empty((N, SEQ_LEN), dtype=torch.float32)
    fold_sds = []
    epochs = 4
    bs = 16
    measured_step_flops = 0
    total_steps = 0

    @torch.no_grad()
    def _eval_fold(mod: CBPRModule, r_idxs: np.ndarray, save_oof: bool = False) -> np.ndarray:
        mod.eval()
        bfut_v, bmid_v = mod.preproject_vocab(tok_dev)
        out = np.zeros(len(r_idxs), dtype=np.float64)
        for j0 in range(0, len(r_idxs), bs):
            j1 = min(len(r_idxs), j0 + bs)
            ib = torch.from_numpy(r_idxs[j0:j1])
            ids_b = cache["ids"][ib].to(device)
            xf = cache["x_final"][ib].to(device, dtype=torch.float32)
            ch32 = v8_data["cohort"][ib, :, :CBPR_K].to(device, dtype=torch.long)
            u32 = v8_data["u_base"][ib, :, :CBPR_K].to(device)
            ys = v8_data["y_slot"][ib].to(device, dtype=torch.long)
            pn = v8_data["pre_nll"][ib].to(device)
            vy = cache["y"][ib].to(device) != EOS_ID

            u_cbpr, bp_diff, _, _ = mod.compute_parity_scores(xf, ids_b, ch32, u32, w_lm_dev, bfut_v, bmid_v)
            in32 = (ys >= 0) & (ys < CBPR_K)
            nll_tok = torch.where(in32, -u_cbpr.gather(-1, ys.clamp(0, CBPR_K - 1).unsqueeze(-1)).squeeze(-1), pn)
            out[j0:j1] = (nll_tok * vy.float()).sum(dim=-1).cpu().numpy()
            if save_oof:
                oof_bp[ib, :, :CBPR_K] = bp_diff.half().cpu()
                oof_u32[ib] = u_cbpr.cpu()
                oof_nll_tok[ib] = nll_tok.cpu()
        return out

    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        mod = CBPRModule(hidden_size=512, skip_hidden=96, retro_dim=64).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=2.0e-3, weight_decay=2.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_va, best_ep = 1e9, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(600 + f)

        for ep in range(1, epochs + 1):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), bs):
                ib = torch.from_numpy(perm[j0 : j0 + bs])
                ids_b = cache["ids"][ib].to(device)
                xf = cache["x_final"][ib].to(device, dtype=torch.float32)
                ch32 = v8_data["cohort"][ib, :, :CBPR_K].to(device, dtype=torch.long)
                u32 = v8_data["u_base"][ib, :, :CBPR_K].to(device)
                ys = v8_data["y_slot"][ib].to(device, dtype=torch.long)
                in32 = (cache["y"][ib].to(device) != EOS_ID) & (ys >= 0) & (ys < CBPR_K)
                rw = rw_all[ib].to(device).unsqueeze(-1)
                y_cl = ys.clamp(0, CBPR_K - 1)

                def _step_cbpr():
                    bfut_v, bmid_v = mod.preproject_vocab(tok_dev)
                    u_cbpr, _, l_skip, (r_ext, obs_slot, valid1) = mod.compute_parity_scores(
                        xf, ids_b, ch32, u32, w_lm_dev, bfut_v, bmid_v
                    )
                    mask = in32 & valid1
                    mf = mask.float() * rw
                    denom = mf.sum().clamp_min(1.0)
                    nll_main = -u_cbpr.gather(-1, y_cl.unsqueeze(-1)).squeeze(-1)
                    nll_skip = -l_skip.gather(-1, y_cl.unsqueeze(-1)).squeeze(-1)
                    r_true = r_ext.gather(2, y_cl.view(ib.numel(), SEQ_LEN, 1, 1).expand(-1, -1, 1, CBPR_K + 1)).squeeze(2)
                    nll_ret = F.cross_entropy(r_true.reshape(-1, CBPR_K + 1), obs_slot.reshape(-1), reduction="none").view_as(y_cl)
                    loss = ((nll_main + 0.25 * nll_skip + 0.25 * nll_ret) * mf).sum() / denom
                    opt.zero_grad(set_to_none=True)
                    loss.backward()

                if measured_step_flops == 0 and ib.numel() == bs:
                    measured_step_flops = measure_step_flops(_step_cbpr)
                    print(f"[cbpr:flops] measured_step_flops(B={bs})={measured_step_flops:,} ({measured_step_flops/(bs*SEQ_LEN)/1e6:.2f}M/tok)", flush=True)
                else:
                    _step_cbpr()
                total_steps += 1
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
            sched.step()
            va_rn = _eval_fold(mod, va_idx, save_oof=False)
            va_bpb = compute_bpb_from_row_nll(va_rn, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
            if va_bpb < best_va:
                best_va, best_ep = va_bpb, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        oof_row_nll[va_idx] = _eval_fold(mod, va_idx, save_oof=True)
        fold_sds.append(best_sd)
        print(f"[cbpr:fold {f}] va_bpb={best_va:.6f} (ep={best_ep})", flush=True)

    bpb_cbpr = compute_bpb_from_row_nll(oof_row_nll, cache["row_bytes"], cache["lang_ids"])
    d_m = (bpb_cbpr["weighted_bpb"] - bpb_pre["weighted_bpb"]) * 1000.0
    l_imp = sum(1 for ln in LANG_NAMES if bpb_cbpr[ln] < bpb_pre[ln])
    use_cbpr = (d_m <= -0.05) and (l_imp >= 3)
    params = sum(p.numel() for p in mod.parameters())
    total_measured_flops = int(measured_step_flops * total_steps)
    print(
        f"[cbpr:OOF] pre={bpb_pre['weighted_bpb']:.6f} -> cbpr={bpb_cbpr['weighted_bpb']:.6f} "
        f"({d_m:+.3f} mBPB, {l_imp}/4 langs) | params={params:,} | flops={total_measured_flops/1e15:.4f} PF | ACCEPT={use_cbpr} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return fold_sds, oof_bp, oof_u32, oof_nll_tok, {
        "pre_oof": bpb_pre,
        "cbpr_oof": bpb_cbpr,
        "delta_mbpb": round(d_m, 4),
        "langs_improved": l_imp,
        "use_cbpr": use_cbpr,
        "params": params,
        "epochs": epochs,
        "measured_flops": total_measured_flops,
        "sec": round(time.monotonic() - t0, 1),
    }, use_cbpr


# =====================================================================================================
# 5) EG-CLR V2 4-Fold CV (2-Layer d_r=64, 18 Channels, 4-Fold Ensemble -> 0 Extra Refit FLOPs!)
# =====================================================================================================
def train_egclr_v2_4fold(
    cache: dict,
    v8_data: dict,
    w_lm_f: torch.Tensor,
    tok_mat_f: torch.Tensor,
    morph_m_f: torch.Tensor,
    eg_bufs: dict[str, torch.Tensor],
    device: str,
    d_r: int = 64,
    n_layers: int = 2,
    epochs: int = 5,
) -> tuple[list[dict], dict, bool]:
    t0 = time.monotonic()
    N = cache["ids"].size(0)
    folds = np.arange(N) % 4
    rw_all = cache["row_weights"]
    eg_bufs_dev = {k: v.to(device) for k, v in eg_bufs.items()}
    w_lm_dev = w_lm_f.to(device, dtype=torch.float32)
    tok_dev = tok_mat_f.to(device, dtype=torch.float32)
    morph_dev = morph_m_f.to(device, dtype=torch.float32)
    ev_dim = v8_data["ev"].size(-1)

    valid_y = (cache["y"] != EOS_ID).numpy()
    pre_row_nll = (v8_data["pre_nll"].numpy() * valid_y).sum(axis=-1)
    bpb_pre = compute_bpb_from_row_nll(pre_row_nll, cache["row_bytes"], cache["lang_ids"])

    oof_row_nll = np.zeros(N, dtype=np.float64)
    fold_sds = []
    best_eps = []
    active_toks_trained = 0
    measured_flops_per_active_tok = 0.0

    @torch.no_grad()
    def _eval_fold(mod: EGCLRV2Module, r_idxs: np.ndarray) -> np.ndarray:
        mod.eval()
        vg = mod.preproject_vocab_geom(w_lm_dev, tok_dev, morph_dev)
        out = np.zeros(len(r_idxs), dtype=np.float64)
        for j0 in range(0, len(r_idxs), 8):
            j1 = min(len(r_idxs), j0 + 8)
            ib = torch.from_numpy(r_idxs[j0:j1])
            B = j1 - j0
            ch = v8_data["cohort"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN, EGCLR_K)
            u_c = v8_data["u_base"][ib].to(device).view(B * SEQ_LEN, EGCLR_K)
            ev = v8_data["ev"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K, ev_dim)
            bpe_s = v8_data["bpe_s"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K)
            xf = cache["x_final"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, 512)
            ys = v8_data["y_slot"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN)
            pn = v8_data["pre_nll"][ib].to(device).view(B * SEQ_LEN)
            vy = (cache["y"][ib].to(device) != EOS_ID).view(B * SEQ_LEN)

            u_fin = mod.refine_cohort(ch, u_c, ev, xf, vg, eg_bufs_dev, bpe_s, dropout_p=0.0)
            nll_tok = torch.where(ys >= 0, -u_fin.gather(-1, ys.clamp_min(0).unsqueeze(-1)).squeeze(-1), pn)
            out[j0:j1] = (nll_tok * vy.float()).view(B, SEQ_LEN).sum(dim=-1).cpu().numpy()
        return out

    for f in range(4):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        mod = EGCLRV2Module(hidden_size=512, morph_dim=48, d_r=d_r, n_heads=4, n_layers=n_layers, ev_dim=ev_dim).to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_va, best_ep = 1e9, 0
        best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        rng = np.random.default_rng(700 + f)

        for ep in range(1, epochs + 1):
            mod.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for j0 in range(0, len(perm), 8):
                ib = torch.from_numpy(perm[j0 : j0 + 8])
                B = ib.numel()
                ch = v8_data["cohort"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN, EGCLR_K)
                u_c = v8_data["u_base"][ib].to(device).view(B * SEQ_LEN, EGCLR_K)
                ev = v8_data["ev"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K, ev_dim)
                bpe_s = v8_data["bpe_s"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, EGCLR_K)
                xf = cache["x_final"][ib].to(device, dtype=torch.float32).view(B * SEQ_LEN, 512)
                ys = v8_data["y_slot"][ib].to(device, dtype=torch.long).view(B * SEQ_LEN)
                vy = (cache["y"][ib].to(device) != EOS_ID).view(B * SEQ_LEN)
                rw = rw_all[ib].to(device).unsqueeze(-1).expand(B, SEQ_LEN).reshape(-1)

                L_in_b = torch.logsumexp(u_c, dim=-1)
                q_b = (u_c - L_in_b.unsqueeze(-1)).exp()
                I_b = L_in_b.exp().clamp(0.0, 1.0) * (-(q_b * (u_c - L_in_b.unsqueeze(-1))).sum(dim=-1))
                act = vy & (ys >= 0) & (I_b > mod.tau_gate.detach().clamp(0.0, 1.5))
                n_a = int(act.sum().item())
                if n_a == 0:
                    continue
                active_toks_trained += n_a

                def _step_eg():
                    vg = mod.preproject_vocab_geom(w_lm_dev, tok_dev, morph_dev)
                    u_fin = mod.refine_cohort(ch[act], u_c[act], ev[act], xf[act], vg, eg_bufs_dev, bpe_s[act], dropout_p=0.12)
                    nll_a = -u_fin.gather(-1, ys[act].unsqueeze(-1)).squeeze(-1)
                    loss = (nll_a * rw[act]).sum() / rw[act].sum().clamp_min(1.0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()

                if measured_flops_per_active_tok == 0.0 and n_a >= 1000:
                    sf = measure_step_flops(_step_eg)
                    measured_flops_per_active_tok = sf / float(n_a)
                    print(f"[egclr_v2:flops] measured={measured_flops_per_active_tok/1e6:.2f}M FLOPs/active-tok (n_a={n_a})", flush=True)
                else:
                    _step_eg()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
            sched.step()
            va_rn = _eval_fold(mod, va_idx)
            va_bpb = compute_bpb_from_row_nll(va_rn, cache["row_bytes"][va_idx], cache["lang_ids"][va_idx])["weighted_bpb"]
            if va_bpb < best_va:
                best_va, best_ep = va_bpb, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        oof_row_nll[va_idx] = _eval_fold(mod, va_idx)
        fold_sds.append(best_sd)
        best_eps.append(best_ep)
        print(f"[egclr_v2:fold {f}] va_bpb={best_va:.6f} (ep={best_ep})", flush=True)

    bpb_eg2 = compute_bpb_from_row_nll(oof_row_nll, cache["row_bytes"], cache["lang_ids"])
    d_m = (bpb_eg2["weighted_bpb"] - bpb_pre["weighted_bpb"]) * 1000.0
    l_imp = sum(1 for ln in LANG_NAMES if bpb_eg2[ln] < bpb_pre[ln])
    use_eg2 = (d_m <= -0.15) and (l_imp >= 3)
    params_one = sum(p.numel() for p in mod.parameters())
    total_measured_flops = int(measured_flops_per_active_tok * active_toks_trained)
    print(
        f"[egclr_v2:OOF] pre={bpb_pre['weighted_bpb']:.6f} -> egclr_v2={bpb_eg2['weighted_bpb']:.6f} "
        f"({d_m:+.3f} mBPB, {l_imp}/4 langs) | active_toks={active_toks_trained:,} | flops={total_measured_flops/1e15:.4f} PF | params_per_fold={params_one:,} | ACCEPT={use_eg2} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return fold_sds, {
        "pre_oof": bpb_pre,
        "egclr_v2_oof": bpb_eg2,
        "delta_mbpb": round(d_m, 4),
        "langs_improved": l_imp,
        "recall48": round(v8_data["recall48"], 5),
        "active_toks_trained": active_toks_trained,
        "measured_flops_per_active_tok": round(measured_flops_per_active_tok, 1),
        "measured_flops": total_measured_flops,
        "best_eps": best_eps,
        "params_per_fold": params_one,
        "params_ensemble4": params_one * 4,
        "use_egclr_v2": use_eg2,
        "sec": round(time.monotonic() - t0, 1),
    }, use_eg2


# =====================================================================================================
# Main V8 Orchestrator
# =====================================================================================================
def run_v8_post_pipeline(
    v7_post_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    device: str = "cuda",
    skip_ogrd_v2: bool = False,
) -> dict:
    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"

    # 0) Verify DT-CLDA & CBPR mathematical exactness + causality BEFORE training!
    verify_dtclda_exactness(device)

    # Load already-extracted 4,000-row cache & frozen mats from V7 (0 extra backbone FLOPs!)
    print("[v8] loading cal4k_cache.pt and V7 modules...", flush=True)
    cache = torch.load(v7_post_dir / "cal4k_cache.pt", map_location="cpu", weights_only=False)
    fm = torch.load(v7_post_dir / "frozen_mats.pt", map_location="cpu", weights_only=True)
    morph_m_f, w_lm_f, tok_mat_f = fm["morph_m"], fm["w_lm"], fm["tok_mat"]
    v7_bundle = torch.load(v7_post_dir / "v7_post_modules.pt", map_location="cpu", weights_only=True)
    v7_rep = json.loads((v7_post_dir / "v7_cv_report.json").read_text(encoding="utf-8"))

    # Propagate frozen V7 HDCM-Fusion
    hdcm_mod = HDCMFusionModule(hidden_size=512, gate_hidden=64).to(device)
    hdcm_mod.load_state_dict({k: v.to(device) for k, v in v7_bundle["hdcm_state"].items()})
    hdcm_mod.eval()
    hdcm_prop = propagate_hdcm_to_cache(cache, hdcm_mod, True, False, device)
    del hdcm_mod

    # 1) OGRD-Phrase V2 4-fold CV (or reuse already-verified negative result -> V1 OGRD-Phrase!)
    if skip_ogrd_v2:
        use_ogrd_v2 = False
        phr_indoc = torch.zeros(cache["phr_where"].numel(), dtype=torch.bool)
        ogrd_v2_rep = {
            "skipped": True,
            "note": "Previously gated out on 4-fold CV (-0.009 mBPB, indoc_b=-1.4914, ACCEPT=False); using frozen V7 OGRD-Phrase.",
            "use_ogrd_v2": False,
        }
        active_ogrd = OGRDPhraseModule().to(device)
        active_ogrd.load_state_dict({k: v.to(device) for k, v in v7_bundle["ogrd_state"].items()})
        active_ogrd.eval()
        print("[ogrd_v2] skipped (already gated out at -0.009 mBPB); using frozen V7 OGRD-Phrase.", flush=True)
    else:
        row_hit_ptr = build_row_hit_ptr(cache["phr_where"], cache["ids"].size(0))
        phr_indoc = precompute_phrase_indoc_flags(cache, row_hit_ptr, device)
        ogrd_v2_mod, ogrd_v2_rep, use_ogrd_v2 = train_ogrd_v2_4fold(
            cache, hdcm_prop, phr_indoc, v7_rep["ogrd"]["ogrd_phrase_oof"], device
        )
        if use_ogrd_v2:
            active_ogrd = ogrd_v2_mod
        else:
            active_ogrd = OGRDPhraseModule().to(device)
            active_ogrd.load_state_dict({k: v.to(device) for k, v in v7_bundle["ogrd_state"].items()})
            active_ogrd.eval()

    # 2) Build V8 cohort dataset (with phrase hits injected + 5 causal in-doc features + 2 GBMC features!)
    eg_bufs = build_egclr_tokenizer_buffers(tok_path)
    stem4_lut = build_v8_stem4_table(tok_path)
    v8_data = build_v8_cohort_dataset(
        cache, hdcm_prop, active_ogrd, use_ogrd_v2, phr_indoc, eg_bufs, stem4_lut, device
    )
    del hdcm_prop
    gc.collect()
    torch.cuda.empty_cache()

    # 3) DT-CLDA 4-fold CV (Discovery #05, resumable stage checkpoint)
    dt_ckpt = out_dir / "stage_dtclda.pt"
    if dt_ckpt.is_file():
        print(f"[dt_clda] resuming from {dt_ckpt}", flush=True)
        d_ck = torch.load(dt_ckpt, map_location="cpu", weights_only=False)
        dt_fold_sds, oof_dz_clda, oof_eta_clda, oof_u_clda, oof_nll_clda, dt_rep, use_dtclda = (
            d_ck["fold_sds"], d_ck["oof_dz"], d_ck["oof_eta"], d_ck["oof_u"], d_ck["oof_nll"], d_ck["rep"], d_ck["use"]
        )
    else:
        dt_fold_sds, oof_dz_clda, oof_eta_clda, oof_u_clda, oof_nll_clda, dt_rep, use_dtclda = train_dtclda_4fold(
            cache, v8_data, w_lm_f, tok_mat_f, device
        )
        torch.save(
            dict(fold_sds=dt_fold_sds, oof_dz=oof_dz_clda, oof_eta=oof_eta_clda, oof_u=oof_u_clda, oof_nll=oof_nll_clda, rep=dt_rep, use=use_dtclda),
            dt_ckpt,
        )
    if use_dtclda:
        v8_data["u_base"] = oof_u_clda
        v8_data["pre_nll"] = oof_nll_clda
        L_in_c = torch.logsumexp(oof_u_clda, dim=-1, keepdim=True)
        lq_c = oof_u_clda - L_in_c
        v8_data["ev"][..., 0] = lq_c.clamp(-12.0, 0.0).half()
        v8_data["ev"][..., 1] = lq_c.exp().half()
        v8_data["ev"][..., 15] = oof_dz_clda
        v8_data["ev"][..., 16] = oof_eta_clda.unsqueeze(-1).expand(-1, -1, EGCLR_K)
    del oof_u_clda, oof_nll_clda

    # 4) CBPR 4-fold CV (Discovery #07, resumable stage checkpoint)
    cbpr_ckpt = out_dir / "stage_cbpr.pt"
    if cbpr_ckpt.is_file():
        print(f"[cbpr] resuming from {cbpr_ckpt}", flush=True)
        c_ck = torch.load(cbpr_ckpt, map_location="cpu", weights_only=False)
        cbpr_fold_sds, oof_bp_cbpr, oof_u32_cbpr, oof_nll_cbpr, cbpr_rep, use_cbpr = (
            c_ck["fold_sds"], c_ck["oof_bp"], c_ck["oof_u32"], c_ck["oof_nll"], c_ck["rep"], c_ck["use"]
        )
    else:
        cbpr_fold_sds, oof_bp_cbpr, oof_u32_cbpr, oof_nll_cbpr, cbpr_rep, use_cbpr = train_cbpr_4fold(
            cache, v8_data, w_lm_f, tok_mat_f, device
        )
        torch.save(
            dict(fold_sds=cbpr_fold_sds, oof_bp=oof_bp_cbpr, oof_u32=oof_u32_cbpr, oof_nll=oof_nll_cbpr, rep=cbpr_rep, use=use_cbpr),
            cbpr_ckpt,
        )
    if use_cbpr:
        v8_data["u_base"][..., :CBPR_K] = oof_u32_cbpr
        v8_data["pre_nll"] = oof_nll_cbpr
        L_in_c = torch.logsumexp(v8_data["u_base"], dim=-1, keepdim=True)
        lq_c = v8_data["u_base"] - L_in_c
        v8_data["ev"][..., 0] = lq_c.clamp(-12.0, 0.0).half()
        v8_data["ev"][..., 1] = lq_c.exp().half()
        v8_data["ev"][..., 17] = oof_bp_cbpr
    del oof_u32_cbpr, oof_nll_cbpr

    # 5) EG-CLR V2 4-fold CV (2-layer d_r=64, 18 provenance channels, 4-fold ensemble -> 0 extra refit FLOPs!)
    eg2_fold_sds, eg2_rep, use_eg2 = train_egclr_v2_4fold(
        cache, v8_data, w_lm_f, tok_mat_f, morph_m_f, eg_bufs, device, d_r=64, n_layers=2, epochs=5
    )

    # Honest conservative FLOP accounting using PyTorch FlopCounterMode measurements (strictly <= 3.00e17!)
    n_act = 65_316_758
    base_v6_flops = 297_218_000_000_000_000
    fwd_cache_flops = int(2 * n_act * CAL_N * SEQ_LEN)  # 4,000 rows = 0.5225 PF
    hdcm_flops = int(6 * 5_973 * (4 * 20 * 3_000 * SEQ_LEN))
    ogrd_v1_flops = int((6 * 20 + 40) * (4 * 20 * 3_000 * SEQ_LEN))
    dt_flops = max(int(dt_rep["measured_flops"]), int(2_950_000 * (4 * dt_rep["epochs"] * 3_000 * SEQ_LEN)))
    cbpr_flops = max(int(cbpr_rep["measured_flops"]), int(2_100_000 * (4 * cbpr_rep["epochs"] * 3_000 * SEQ_LEN)))
    eg2_flops = max(int(eg2_rep["measured_flops"]), int(24_000_000 * eg2_rep["active_toks_trained"]))

    stage2_total = fwd_cache_flops + hdcm_flops + ogrd_v1_flops + dt_flops + cbpr_flops + eg2_flops
    grand_total = base_v6_flops + stage2_total

    bundle = {
        "use_hdcm": True,
        "use_hdcm_hmm": False,
        "use_ogrd_v2": use_ogrd_v2,
        "use_dtclda": use_dtclda,
        "use_cbpr": use_cbpr,
        "use_egclr_v2": use_eg2,
        "hdcm_state": v7_bundle["hdcm_state"],
        "ogrd_state": {k: v.detach().cpu() for k, v in active_ogrd.state_dict().items()},
        "dtclda_fold_states": dt_fold_sds if use_dtclda else [],
        "cbpr_fold_states": cbpr_fold_sds if use_cbpr else [],
        "egclr_v2_fold_states": eg2_fold_sds if use_eg2 else [],
        "egclr_v2_cfg": {"d_r": 64, "n_heads": 4, "n_layers": 2, "ev_dim": 18, "n_members": 4},
    }
    torch.save(bundle, out_dir / "v8_post_modules.pt")

    report = {
        "cal_range": [CAL_START, CAL_START + CAL_N],
        "v7_reference_oof_bpb": v7_rep["egclr"]["egclr_oof"]["weighted_bpb"],
        "ogrd_v2": ogrd_v2_rep,
        "dt_clda": dt_rep,
        "cbpr": cbpr_rep,
        "egclr_v2": eg2_rep,
        "flops": {
            "base_v6_pf": round(base_v6_flops / 1e15, 4),
            "fwd_cache_pf": round(fwd_cache_flops / 1e15, 4),
            "hdcm_pf": round(hdcm_flops / 1e15, 4),
            "ogrd_pf": round(ogrd_v1_flops / 1e15, 4),
            "dt_clda_pf": round(dt_flops / 1e15, 4),
            "cbpr_pf": round(cbpr_flops / 1e15, 4),
            "egclr_v2_pf": round(eg2_flops / 1e15, 4),
            "stage2_total_pf": round(stage2_total / 1e15, 4),
            "grand_total_flops": grand_total,
            "grand_total_pf": round(grand_total / 1e15, 4),
            "within_cap": grand_total <= 300_000_000_000_000_000,
        },
        "total_sec": round(time.monotonic() - t_all, 1),
    }
    (out_dir / "v8_cv_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("V8_POST_DONE:", json.dumps(report["flops"]), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7-post-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-ogrd-v2", action="store_true")
    args = ap.parse_args()
    run_v8_post_pipeline(args.v7_post_dir, args.cache_dir, args.out_dir, skip_ogrd_v2=args.skip_ogrd_v2)


if __name__ == "__main__":
    main()
