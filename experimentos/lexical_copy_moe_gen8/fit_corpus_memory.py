"""Ablate, fit, verify, and export exact corpus memory + BPE mask + Bayesian filter.

Runs cleanly on top of frozen HuggingFace checkpoints from gen8_m2_clean_full_s101.
ALL hyperparameter selection is performed STRICTLY on eval_val_clean.npz.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

import corpus_memory as cm

VAL_SHA256_EXPECTED = "c2f9dab66403d4a3232a9056919c989ad0a864c24236a63121370d797b9f1df5"
CKPT_PREFIX_ROWS: dict[str, int] = {
    "ckpt_010pct_100.0M": 100_000,
    "ckpt_025pct_250.0M": 250_000,
    "ckpt_050pct_500.0M": 500_000,
    "ckpt_075pct_750.0M": 500_000,
    "ckpt_100pct_1000.0M": 500_000,
}
CAL_ROWS = 2_000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load_val_windows(val_npz: Path, ctx_len: int = 1000) -> dict[str, tuple[np.ndarray, np.ndarray, list[int], int]]:
    got = _sha256_file(val_npz)
    if got != VAL_SHA256_EXPECTED:
        raise RuntimeError(f"eval_val_clean.npz SHA-256 mismatch: {got} != {VAL_SHA256_EXPECTED}")
    npz = np.load(str(val_npz))
    out = {}
    for lang in ("es", "ca", "gl", "eu"):
        toks = npz[f"{lang}_tokens"].astype(np.int64)
        offsets = npz[f"{lang}_offsets"]
        total_bytes = int(npz[f"{lang}_bytes"][0])
        wx, wy, wlen = [], [], []
        for i in range(len(offsets) - 1):
            doc = toks[offsets[i] : offsets[i + 1]]
            if len(doc) < 2:
                continue
            pos = 0
            n_tgt = len(doc) - 1
            while pos < n_tgt:
                end = min(pos + ctx_len, n_tgt)
                ctx_start = max(0, end - ctx_len)
                x = np.full(ctx_len, 1, dtype=np.int64)
                y = np.full(ctx_len, -100, dtype=np.int64)
                seg_x = doc[ctx_start:end]
                seg_y = doc[ctx_start + 1 : end + 1]
                ln = len(seg_x)
                x[:ln] = seg_x
                score_from = pos - ctx_start
                y[score_from:ln] = seg_y[score_from:ln]
                wx.append(x)
                wy.append(y)
                wlen.append(ln)
                pos = end
        out[lang] = (np.stack(wx, axis=0), np.stack(wy, axis=0), wlen, total_bytes)
    return out


def _forward_hf_with_hidden(model, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run base LexicalCopyMoEForCausalLM (without corpus_memory) and return (log_p_nn, h)."""
    cfg = model.config
    B, T = input_ids.shape
    doc_ids = (input_ids == cfg.eos_token_id).cumsum(dim=1)
    from transformers import AutoModelForCausalLM  # noqa: F401
    mod = model.__class__.__module__
    import sys as _sys
    m_mod = _sys.modules[mod]
    _match_pack = m_mod._match_pack
    _compute_engram_hashes = m_mod._compute_engram_hashes
    _ngram_hashes_v6 = m_mod._ngram_hashes_v6

    suf_mode = getattr(cfg, "suffix_mode", "v2")
    need_mp = bool(
        getattr(cfg, "use_rosa_layer0", False)
        or getattr(cfg, "use_rosa_mid", False)
        or (cfg.use_copy_head and (getattr(cfg, "copy_lex_bonus", False) or getattr(cfg, "copy_freq_bias", False)))
        or cfg.use_suffix_branch
    )
    mp = (
        _match_pack(
            input_ids,
            doc_ids,
            getattr(model, "canon_id_map", None),
            getattr(cfg, "use_rosa_mid", False),
            bool(getattr(cfg, "use_rosa_layer0", False) or getattr(cfg, "use_rosa_mid", False) or (cfg.use_suffix_branch and suf_mode == "v5_dirichlet")),
        )
        if need_mp
        else None
    )
    x_emb = model.embed_tokens(input_ids)
    x = x_emb
    if model.morph_embs is not None:
        t_idx = input_ids.to(torch.int64)
        m_cat = torch.cat([
            model.morph_embs[0](model.canon_id_map[t_idx].to(torch.int64)),
            model.morph_embs[1](model.morph_pref3_map[t_idx].to(torch.int64)),
            model.morph_embs[2](model.morph_suf3_map[t_idx].to(torch.int64)),
            model.morph_embs[3](model.morph_suf4_map[t_idx].to(torch.int64)),
        ], dim=-1)
        x = x + model.morph_proj(model.morph_norm(m_cat)) * torch.sigmoid(model.morph_gate(x_emb))
    engram_h = None
    if model.engram_modules is not None:
        engram_h = _compute_engram_hashes(
            input_ids, doc_ids, model.canon_id_map, model.morph_suf3_map, model.morph_suf4_map, cfg.engram_buckets
        )
    if model.lag1_scale is not None and model.lag2_scale is not None:
        if T > 1:
            s1 = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False)
            x = x + model.lag1_scale.to(x.dtype) * F.pad(x_emb[:, :-1], (0, 0, 1, 0)) * s1.unsqueeze(-1).to(x.dtype)
        if T > 2:
            s2 = F.pad(doc_ids[:, 2:] == doc_ids[:, :-2], (2, 0), value=False)
            x = x + model.lag2_scale.to(x.dtype) * F.pad(x_emb[:, :-2], (0, 0, 2, 0)) * s2.unsqueeze(-1).to(x.dtype)
    lex_cat = None
    if cfg.use_lexical_memory and getattr(cfg, "lex_mode", "v2") == "v6" and model.lex_tables is not None:
        idxs, valids = _ngram_hashes_v6(
            input_ids, doc_ids, model.canon_id_map, model.morph_suf3_map, model.morph_pref3_map, model.morph_suf4_map, cfg.lex_v6_buckets
        )
        g_lex = torch.sigmoid(model.lex_gates(x_emb))
        lex_cat = torch.cat([model.lex_norms[i](model.lex_tables[i](idxs[i])) * valids[i].unsqueeze(-1).to(x.dtype) * g_lex[..., i : i + 1] for i in range(9)], dim=-1)
        x = x + model.lexical_proj(lex_cat)
    u_ple = model.lex_ple_norm(model.lex_ple_down(lex_cat)) if (model.lex_ple_down is not None and lex_cat is not None) else None
    if model.rosa0_norm is not None and mp is not None and T >= 2:
        mlen = mp["m2"].int() + mp["m3"].int() + mp["m4"].int() + mp["m5"].int() + mp["m6"].int()
        sc = torch.where(mp["m2"], mlen * (T + 1) + mp["pos"].view(1, 1, T), torch.zeros_like(mlen))
        bs, bj = sc.max(dim=-1)
        hr = bs > 0
        sn = torch.where(hr, (bj + 1).clamp_max(T - 1), mp["pos"].unsqueeze(0))
        x = x + model.rosa0_norm(model.embed_tokens(input_ids.gather(1, sn))) * torch.sigmoid(model.rosa0_gate(x)) * hr.unsqueeze(-1).to(x.dtype)
    attn_mask = None
    if cfg.use_doc_mask and not bool((doc_ids == doc_ids[:, :1]).all().item()):
        pos = torch.arange(T, device=input_ids.device)
        attn_mask = ((pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))).unsqueeze(1)
    cos, sin = model.rope_cos[:, :T, :], model.rope_sin[:, :T, :]
    v0 = h_mid = None
    n_layers = len(model.layers)
    half = n_layers // 2
    skips = []
    ro_sum = None
    for idx, layer in enumerate(model.layers):
        if idx == half:
            if model.copy_mid_norm is not None:
                h_mid = model.copy_mid_norm(x)
            if model.rosa_mid_norm is not None and mp is not None and T >= 2:
                mr = mp["m2"].int() + mp["m3"].int() + mp["m4"].int() + mp["m5"].int() + mp["m6"].int()
                rs = mr * 2 + mp["m2"].int()
                if mp["cm2"] is not None:
                    cs = (mp["cm2"].int() + mp["cm3"].int() + mp["cm4"].int()) * 2
                    bo, am = torch.maximum(rs, cs), mp["m2"] | mp["cm2"]
                else:
                    bo, am = rs, mp["m2"]
                sc = torch.where(am, bo * (T + 1) + mp["pos"].view(1, 1, T), torch.zeros_like(bo))
                bs, bj = sc.max(dim=-1)
                hr = bs > 0
                sn = torch.where(hr, (bj + 1).clamp_max(T - 1), mp["pos"].unsqueeze(0))
                hc_vec = model.rosa_mid_norm(x).gather(1, sn.unsqueeze(-1).expand(B, T, x.size(-1)))
                x = x + hc_vec * torch.sigmoid(model.rosa_mid_gate(x)) * hr.unsqueeze(-1).to(x.dtype)
        if idx >= 1 and u_ple is not None:
            x = x + model.lex_ple_ups[idx - 1](u_ple * torch.sigmoid(model.lex_ple_gates[idx - 1](x)))
        if model.unet_gates is not None and idx >= half:
            mirror = n_layers - 1 - idx
            if 0 <= mirror < len(skips):
                x = x + model.unet_gates[idx - half].to(x.dtype) * skips[mirror]
        if getattr(cfg, "use_value_res", False) and idx == 0:
            x, v0 = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask, return_v=True)
        else:
            x = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask, v0=v0)
        if model.unet_gates is not None and idx < half:
            skips.append(x)
        if model.engram_modules is not None and str(idx) in model.engram_modules and engram_h is not None:
            x = model.engram_modules[str(idx)](x, engram_h[0], engram_h[1], doc_ids)
        if model.readout_skip_norms is not None and idx in model.readout_skip_layers:
            rsi = model.readout_skip_layers.index(idx)
            ra = model.readout_skip_norms[rsi](x) * model.readout_skip_alpha[rsi].to(x.dtype)
            ro_sum = ra if ro_sum is None else (ro_sum + ra)
    h = model.norm(x)
    if ro_sum is not None:
        h = h + ro_sum
    w_out = model.lm_head.weight if model.lm_head is not None else model.embed_tokens.weight
    logits_gen = F.linear(h, w_out).float()
    if model.calib_a_raw is not None:
        logits_gen = logits_gen + F.logsigmoid(0.5 * torch.tanh(model.calib_a_raw.float()) * logits_gen + model.calib_b.float())

    p_gen = F.softmax(logits_gen, dim=-1)
    hc = getattr(cfg, "copy_heads", 1)
    hd_c = cfg.copy_dim // hc
    qf = model.copy_q(h).view(B, T, 3, hd_c)
    qm = model.copy_q_mid(h_mid).view(B, T, 1, hd_c)
    qa = torch.cat([qf[:, :, :2], qm, qf[:, :, 2:3]], dim=2)
    kf = model.copy_k(h).view(B, T, 2, hd_c)
    km = model.copy_k_mid(h_mid).view(B, T, 2, hd_c)
    if model.copy_k_prev is not None and T > 1:
        sp = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False).view(B, T, 1, 1).to(kf.dtype)
        kf = kf + F.pad(model.copy_k_prev(h).view(B, T, 2, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp
        km = km + F.pad(model.copy_k_mid_prev(h_mid).view(B, T, 2, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp
    ka = torch.cat([kf, km], dim=2)
    qc = model.copy_q_norm(qa).transpose(1, 2).float()
    kc = model.copy_k_norm(ka).transpose(1, 2).float()
    sc = torch.matmul(qc, kc.transpose(-2, -1)) / math.sqrt(hd_c)
    if model.copy_temp_log is not None:
        sc = sc * model.copy_temp_log.float().exp().clamp(0.25, 4.0).view(1, hc, 1, 1)
    pos = mp["pos"]
    allowed = mp["allowed"]
    if model.copy_dist_bias is not None:
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0)
        sc = sc + model.copy_dist_bias.float()[:, torch.floor(torch.log2(dist.float() + 1.0)).long().clamp(0, cfg.copy_dist_buckets - 1)].unsqueeze(0)
    if model.copy_freq_scale is not None:
        sc = sc + model.copy_freq_scale.float().view(1, hc, 1, 1) * torch.log1p((mp["same_tok_doc"] & mp["causal"]).sum(dim=-1).float()).view(B, 1, 1, T)
    if model.copy_lex_bias is not None and T > 1:
        lb = model.copy_lex_bias.float()
        for oi, mk in enumerate(("m1", "m2", "m3")):
            ms = F.pad(mp[mk][:, :, :-1], (1, 0), value=False) & allowed
            sc = sc + lb[:, oi].view(1, hc, 1, 1) * ms.unsqueeze(1).float()
    sc = sc.masked_fill(~allowed.unsqueeze(1), float("-inf"))
    aw = torch.softmax(torch.cat([sc, model.copy_null_logit.float().view(1, hc, 1, 1).expand(B, hc, T, 1)], dim=-1), dim=-1)
    ac, pn = aw[..., :T], aw[..., T]

    ld = torch.log1p((pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0).float()).unsqueeze(0)
    D = F.softplus(model.suffix5_discount_raw.float()) + 1e-4
    alphas = F.softplus(model.suffix5_rec_raw.float())
    branches, feats_l, matched_l = [], [], []
    for k in range(5):
        wo = mp[f"m{k+1}"].float() if k < 4 else (mp["m_skip1"].float() + 2.0 * mp["m5"].float() + 2.0 * mp["m6"].float())
        wk = wo * torch.exp(-alphas[k] * ld)
        ct = wk.sum(dim=-1)
        dn = ct + D[k]
        mk = ct > 0
        branches.append((wk, dn, D[k] / dn))
        matched_l.append(mk)
        feats_l.extend([mk.float(), torch.log1p(ct)])
    g_logits = model.gate_proj(torch.cat([h, torch.stack(feats_l, dim=-1).to(h.dtype)], dim=-1)).float()
    matched_5 = torch.stack(matched_l, dim=-1)
    g_logits = torch.cat([
        g_logits[..., : 1 + hc],
        torch.where(matched_5, g_logits[..., 1 + hc : 1 + hc + 5], torch.full_like(g_logits[..., 1 + hc : 1 + hc + 5], float("-inf"))),
    ], dim=-1)
    pi = F.softmax(g_logits, dim=-1)
    pi_gen_eff = pi[..., 0] + (pi[..., 1 : 1 + hc] * torch.nan_to_num(pn, nan=1.0).transpose(1, 2)).sum(dim=-1)
    for k, (_, _, pnk) in enumerate(branches):
        pi_gen_eff = pi_gen_eff + pi[..., 1 + hc + k] * pnk
    p_mix = pi_gen_eff.unsqueeze(-1) * p_gen
    ic = input_ids.unsqueeze(1).expand(B, T, T)
    for hi in range(hc):
        p_mix = p_mix.scatter_add(2, ic, pi[..., 1 + hi : 2 + hi] * torch.nan_to_num(ac[:, hi], nan=0.0))
    if T >= 2:
        cont = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)
        cont[:, :-1] = input_ids[:, 1:]
        isuf = cont.unsqueeze(1).expand(B, T, T)
        for k, (wk, dn, _) in enumerate(branches):
            p_mix = p_mix.scatter_add(2, isuf, (pi[..., 1 + hc + k] / dn).unsqueeze(-1) * wk)
    log_p = torch.log(p_mix.clamp_min(1e-30))
    return log_p, h.float()


@torch.no_grad()
def _eval_val_bpb(
    model,
    val_windows: dict,
    cmod: cm.CorpusMemoryModule | None = None,
    device: str = "cuda",
    batch_size: int = 8,
    override_bpe_penalty: float | None = None,
    override_bayes: bool | None = None,
    override_gamma: float | None = None,
    active_orders_mask: tuple[bool, ...] | None = None,
) -> dict[str, float]:
    model.eval()
    prev_pen = prev_bf = prev_gm = None
    if cmod is not None:
        cmod.eval()
        prev_pen, prev_bf, prev_gm = cmod.bpe_penalty, cmod.use_bayes_filter, cmod.bayes_gamma
        if override_bpe_penalty is not None:
            cmod.bpe_penalty = float(override_bpe_penalty)
        if override_bayes is not None:
            cmod.use_bayes_filter = bool(override_bayes)
        if override_gamma is not None:
            cmod.bayes_gamma = float(override_gamma)
    try:
        res: dict[str, float] = {}
        for lang in ("es", "ca", "gl", "eu"):
            x_all, y_all, _, total_bytes = val_windows[lang]
            n_win = x_all.shape[0]
            nll_sum = 0.0
            for i in range(0, n_win, batch_size):
                xb = torch.from_numpy(x_all[i : i + batch_size]).to(device, dtype=torch.int64)
                yb = torch.from_numpy(y_all[i : i + batch_size]).to(device, dtype=torch.int64)
                if cmod is None:
                    lp = model(xb).logits.float()
                else:
                    lp, h = _forward_hf_with_hidden(model, xb)
                    doc_ids = (xb == model.config.eos_token_id).cumsum(dim=1)
                    if active_orders_mask is None:
                        lp = cmod.mix(lp, h, xb, doc_ids)
                    else:
                        lp_p = cmod.apply_bpe_penalty(lp, xb)
                        p_nn = torch.exp(lp_p)
                        order_data, feat_t, matched_t = cmod.lookup_all(xb, doc_ids, p_nn)
                        am = torch.tensor(active_orders_mask, device=device, dtype=torch.bool).view(1, 1, -1)
                        matched_m = matched_t & am
                        gl = cmod._gate_logits(feat_t, h, matched_m)
                        if cmod.use_bayes_filter:
                            pi = cmod._apply_bayes_filter(gl, p_nn, order_data, matched_m, xb)
                        else:
                            pi = F.softmax(gl, dim=-1)
                        pne = pi[..., 0]
                        for oi, (_, _, cp) in enumerate(order_data):
                            if active_orders_mask[oi]:
                                pne = pne + pi[..., 1 + oi] * (1.0 - cp.sum(dim=-1))
                        pm = pne.unsqueeze(-1) * p_nn
                        for oi, (m, ct, cp) in enumerate(order_data):
                            if active_orders_mask[oi]:
                                pm = pm.scatter_add(2, ct, (pi[..., 1 + oi] * m.float()).unsqueeze(-1) * cp)
                        lp = torch.log(pm.clamp_min(1e-30))
                nll = F.nll_loss(lp.reshape(-1, lp.size(-1)), yb.reshape(-1), ignore_index=-100, reduction="sum")
                nll_sum += float(nll.item())
            res[lang] = nll_sum / (math.log(2.0) * float(total_bytes))
        res["ponderado"] = 0.4 * res["es"] + 0.2 * res["ca"] + 0.2 * res["gl"] + 0.2 * res["eu"]
        return res
    finally:
        if cmod is not None:
            cmod.bpe_penalty = prev_pen
            cmod.use_bayes_filter = prev_bf
            cmod.bayes_gamma = prev_gm


def _extract_gate_dataset(
    model,
    cal_rows: np.ndarray,
    cal_cmod: cm.CorpusMemoryModule,
    device: str = "cuda",
    batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Run base model ONCE over calibration rows and store compact per-token gate features!

    Only stores: feat_t [M, F], h [M, d], matched_t [M, K], p_nn_tgt [M], p_mem_tgt [M, K],
    where M = number of valid tokens WITH >= 1 corpus memory match!
    (Massively smaller and faster than storing full [N, T, V] logits!)
    """
    model.eval()
    cal_cmod.eval()
    feats_out, h_out, match_out, pnn_out, pmem_out = [], [], [], [], []
    base_nll_sum = 0.0
    base_tok_cnt = 0
    N = cal_rows.shape[0]
    with torch.no_grad():
        for i in range(0, N, batch_size):
            blk = np.asarray(cal_rows[i : i + batch_size], dtype=np.int64)
            xb = torch.from_numpy(blk[:, :-1]).to(device)
            yb = torch.from_numpy(blk[:, 1:]).to(device)
            doc_ids = (xb == model.config.eos_token_id).cumsum(dim=1)
            lp, h = _forward_hf_with_hidden(model, xb)
            base_nll_sum += float(F.nll_loss(lp.reshape(-1, lp.size(-1)), yb.reshape(-1), reduction="sum").item())
            base_tok_cnt += int(yb.numel())
            # Apply BPE penalty before computing p_nn so gate calibrates on exact post-BPE probs
            lp_p = cal_cmod.apply_bpe_penalty(lp, xb)
            p_nn = torch.exp(lp_p)
            order_data, feat_t, matched_t = cal_cmod.lookup_all(xb, doc_ids, p_nn)
            # Only positions predicting non-EOS tokens with at least one memory match
            keep = matched_t.any(dim=-1) & (yb != model.config.eos_token_id) & (xb != model.config.eos_token_id)
            if not bool(keep.any().item()):
                continue
            p_nn_tgt = p_nn.gather(2, yb.unsqueeze(-1)).squeeze(-1)  # [B, T]
            pm_list = []
            for oi, (m, ct, cp) in enumerate(order_data):
                # Effective probability of true target under branch k (with leftover mass flowing to p_nn!)
                p_sup_tgt = (cp * ((ct == yb.unsqueeze(-1)) & m.unsqueeze(-1)).float()).sum(dim=-1)
                leftover = 1.0 - cp.sum(dim=-1)
                p_eff_k = p_sup_tgt + leftover * p_nn_tgt
                pm_list.append(p_eff_k)
            p_mem_tgt = torch.stack(pm_list, dim=-1)  # [B, T, K]
            feats_out.append(feat_t[keep].cpu().to(torch.float32))
            h_out.append(h[keep].cpu().to(torch.float16))
            match_out.append(matched_t[keep].cpu())
            pnn_out.append(p_nn_tgt[keep].cpu().to(torch.float32))
            pmem_out.append(p_mem_tgt[keep].cpu().to(torch.float32))
    return (
        torch.cat(feats_out, dim=0),
        torch.cat(h_out, dim=0),
        torch.cat(match_out, dim=0),
        torch.cat(pnn_out, dim=0),
        torch.cat(pmem_out, dim=0),
        base_nll_sum / max(base_tok_cnt, 1),
    )


def _fit_gate_from_cache(
    cmod: cm.CorpusMemoryModule,
    feats: torch.Tensor,
    h_fp16: torch.Tensor,
    matched: torch.Tensor,
    p_nn_tgt: torch.Tensor,
    p_mem_tgt: torch.Tensor,
    device: str = "cuda",
    epochs: int = 4,
    batch_size: int = 4096,
    lr: float = 2e-3,
    wd: float = 1e-2,
    active_orders_mask: tuple[bool, ...] | None = None,
    seed: int = 101,
) -> dict:
    """Fast exact NLL fit of CorpusMemoryModule gate_mlp + gate_h on matched tokens."""
    torch.manual_seed(seed)
    cmod.to(device)
    cmod.train()
    params = list(cmod.gate_mlp.parameters()) + list(cmod.gate_h.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    M = feats.shape[0]
    am = (
        torch.tensor(active_orders_mask, device=device, dtype=torch.bool).view(1, -1)
        if active_orders_mask is not None
        else None
    )
    feats_d = feats.to(device)
    match_d = matched.to(device)
    if am is not None:
        match_d = match_d & am
        keep_row = match_d.any(dim=-1)
        feats_d = feats_d[keep_row]
        match_d = match_d[keep_row]
        pnn_d = p_nn_tgt.to(device)[keep_row]
        pmem_d = p_mem_tgt.to(device)[keep_row]
        h_d = h_fp16[keep_row.cpu()]
        M = feats_d.shape[0]
    else:
        pnn_d = p_nn_tgt.to(device)
        pmem_d = p_mem_tgt.to(device)
        h_d = h_fp16

    base_nll = float(-torch.log(pnn_d.clamp_min(1e-30)).mean().item())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * math.ceil(M / batch_size), 1))
    best_nll = base_nll
    for ep in range(epochs):
        perm = torch.randperm(M, device=device)
        tot_nll = 0.0
        for i in range(0, M, batch_size):
            idx = perm[i : i + batch_size]
            fb = feats_d[idx]
            hb = h_d[idx.cpu()].to(device, dtype=torch.float32)
            mb = match_d[idx]
            pnb = pnn_d[idx]
            pmb = pmem_d[idx]
            g = cmod.gate_mlp(fb).float() + cmod.gate_h(hb).float()
            gl = torch.cat([g[:, :1], torch.where(mb, g[:, 1:], torch.full_like(g[:, 1:], float("-inf")))], dim=-1)
            pi = F.softmax(gl, dim=-1)
            p_mix = pi[:, 0] * pnb + (pi[:, 1:] * pmb * mb.float()).sum(dim=-1)
            loss = -torch.log(p_mix.clamp_min(1e-30)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot_nll += float(loss.item()) * idx.numel()
        ep_nll = tot_nll / max(M, 1)
        best_nll = min(best_nll, ep_nll)
    # Compute mean weights on matched tokens for diagnostics
    with torch.no_grad():
        cmod.eval()
        w_sum = torch.zeros(1 + cmod.n_orders, device=device, dtype=torch.float64)
        for i in range(0, M, batch_size):
            fb = feats_d[i : i + batch_size]
            hb = h_d[i : i + batch_size].to(device, dtype=torch.float32)
            mb = match_d[i : i + batch_size]
            g = cmod.gate_mlp(fb).float() + cmod.gate_h(hb).float()
            gl = torch.cat([g[:, :1], torch.where(mb, g[:, 1:], torch.full_like(g[:, 1:], float("-inf")))], dim=-1)
            w_sum += F.softmax(gl, dim=-1).sum(dim=0).double()
        w_mean = (w_sum / max(M, 1)).cpu().tolist()
    cmod.eval()
    return {
        "matched_tokens": int(M),
        "base_matched_nll": base_nll,
        "fitted_matched_nll": ep_nll,
        "best_matched_nll": best_nll,
        "mean_gate_weights": [round(x, 4) for x in w_mean],
        "gate_params": sum(p.numel() for p in params),
        "epochs": epochs,
    }


def _check_bpe_fp_rate(mask_bytes: np.ndarray, val_npz: Path, vocab_size: int = 16384) -> tuple[int, int, float]:
    npz = np.load(str(val_npz))
    tot = 0
    flag = 0
    for lang in ("es", "ca", "gl", "eu"):
        toks = np.asarray(npz[f"{lang}_tokens"], dtype=np.int64)
        offs = np.asarray(npz[f"{lang}_offsets"], dtype=np.int64)
        for i in range(len(offs) - 1):
            doc = toks[offs[i] : offs[i + 1]]
            if doc.size < 2:
                continue
            a, b = doc[:-1], doc[1:]
            ok = (a != 1) & (b != 1) & (a >= 0) & (a < vocab_size) & (b >= 0) & (b < vocab_size)
            aa, bb = a[ok], b[ok]
            tot += int(aa.size)
            flag += int((((mask_bytes[aa, bb >> 3] >> (bb & 7)) & 1) != 0).sum())
    return flag, tot, flag / max(tot, 1)


def _export_augmented_checkpoint(
    base_dir: Path,
    out_dir: Path,
    cmod: cm.CorpusMemoryModule,
    full_tables: dict[str, torch.Tensor],
    bpe_mask: np.ndarray | None,
    use_bpe: bool,
    bpe_penalty: float,
    use_bayes: bool,
    bayes_gamma: float,
    active_orders: tuple[int, ...],
    top_ks: tuple[int, ...],
    discounts: tuple[float, ...],
    base_state_override: dict[str, torch.Tensor] | None = None,
) -> dict:
    """Write a complete self-contained HF checkpoint with corpus_memory embedded."""
    import modeling as lcm

    out_dir.mkdir(parents=True, exist_ok=True)
    for f in base_dir.iterdir():
        if f.name in ("config.json", "model.safetensors", "configuration_lexical_copy_moe.py", "modeling_lexical_copy_moe.py", "provenance.json"):
            continue
        if f.is_file():
            shutil.copy2(f, out_dir / f.name)

    # Always write latest self-contained config/modeling python files supporting corpus_memory
    (out_dir / "configuration_lexical_copy_moe.py").write_text(lcm._EXPORT_CONFIG_PY, encoding="utf-8")
    (out_dir / "modeling_lexical_copy_moe.py").write_text(lcm._EXPORT_MODELING_PY, encoding="utf-8")

    # Subset tables to active_orders
    filt_tables = {}
    for n in active_orders:
        for field in ("keys", "offsets", "totals", "toks", "cnts"):
            filt_tables[f"ng{n}_{field}"] = full_tables[f"ng{n}_{field}"].detach().cpu().contiguous()

    hf_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    hf_cfg.update(
        cm.compute_corpus_memory_config(
            orders=active_orders,
            top_ks=top_ks,
            discounts=discounts,
            use_bpe_mask=bool(use_bpe and bpe_mask is not None),
            bpe_penalty=float(bpe_penalty if (use_bpe and bpe_mask is not None) else 0.0),
            use_bayes_filter=bool(use_bayes),
            bayes_gamma=float(bayes_gamma),
            gate_hidden=int(cmod.gate_mlp[0].out_features),
            tables=filt_tables,
        )
    )
    (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    # Merge base weights + gate weights + full tables + optional BPE mask
    state = base_state_override if base_state_override is not None else load_file(str(base_dir / "model.safetensors"))
    out_state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    # Gate weights
    for k, v in cmod.gate_mlp.state_dict().items():
        out_state[f"corpus_memory.gate_mlp.{k}"] = v.detach().cpu().to(torch.float32).contiguous()
    for k, v in cmod.gate_h.state_dict().items():
        out_state[f"corpus_memory.gate_h.{k}"] = v.detach().cpu().to(torch.float32).contiguous()
    # Tables
    for k, v in filt_tables.items():
        out_state[f"corpus_memory.{k}"] = v
    if use_bpe and bpe_mask is not None:
        out_state["corpus_memory.bpe_illegal_mask"] = torch.from_numpy(np.ascontiguousarray(bpe_mask))

    st_path = out_dir / "model.safetensors"
    tmp_st = out_dir / ".model.safetensors.tmp"
    save_file(out_state, str(tmp_st), metadata={"format": "pt"})
    os.replace(tmp_st, st_path)

    total_elems = sum(int(v.numel()) for v in out_state.values())
    table_elems = sum(int(v.numel()) for k, v in filt_tables.items())
    bpe_elems = int(out_state["corpus_memory.bpe_illegal_mask"].numel()) if "corpus_memory.bpe_illegal_mask" in out_state else 0
    return {
        "out_dir": str(out_dir),
        "safetensors_mb": round(st_path.stat().st_size / (1024 * 1024), 2),
        "total_elements": total_elems,
        "table_elements": table_elems,
        "bpe_mask_elements": bpe_elems,
        "trainable_params": total_elems - table_elems - bpe_elems,
    }


def _verify_exported_checkpoint(ckpt_dir: Path, device: str = "cuda") -> dict:
    """Strict self-audit of causality, <eos> isolation, B=1 vs B=4, and logsumexp."""
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.float32, trust_remote_code=True).to(device).eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(123)
    ids = torch.randint(5, 16000, (4, 64), generator=rng, device=device, dtype=torch.int64)
    ids[:, 0] = 1
    ids[:, 24] = 1  # document boundary inside window
    with torch.no_grad():
        out = model(ids).logits.float()
        lse_err = float(torch.logsumexp(out, dim=-1).abs().max().item())
        assert lse_err < 1e-5, f"logsumexp err={lse_err}"

        ids2 = ids.clone()
        ids2[:, 40] = (ids2[:, 40] + 17) % 16000 + 2
        out2 = model(ids2).logits.float()
        caus_diff = float((out[:, :40] - out2[:, :40]).abs().max().item())
        assert caus_diff < 5e-5, f"causality diff={caus_diff}"

        ids3 = ids.clone()
        ids3[:, 8] = (ids3[:, 8] + 29) % 16000 + 2
        out3 = model(ids3).logits.float()
        eos_diff = float((out[:, 24:] - out3[:, 24:]).abs().max().item())
        assert eos_diff < 5e-5, f"eos isolation diff={eos_diff}"

        out_b1 = model(ids[1:2]).logits.float()
        batch_diff = float((out[1:2] - out_b1).abs().max().item())
        assert batch_diff < 1e-4, f"batch diff={batch_diff}"

    del model
    torch.cuda.empty_cache()
    return {
        "lse_max_err": lse_err,
        "causality_max_diff": caus_diff,
        "eos_isolation_max_diff": eos_diff,
        "batch_b1_b4_max_diff": batch_diff,
        "status": "PASS",
    }


def _mix_from_lookup(
    cmod: cm.CorpusMemoryModule,
    p_nn: torch.Tensor,
    h: torch.Tensor,
    input_ids: torch.Tensor,
    order_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    feat_t: torch.Tensor,
    matched_t: torch.Tensor,
    active_orders_mask: tuple[bool, ...] | None = None,
    use_bayes: bool = False,
    bayes_gamma: float = 0.98,
) -> torch.Tensor:
    """Exact log P mixture given precomputed (p_nn, order_data, feat_t, matched_t)."""
    if active_orders_mask is not None:
        am = torch.tensor(active_orders_mask, device=p_nn.device, dtype=torch.bool).view(1, 1, -1)
        matched_m = matched_t & am
    else:
        matched_m = matched_t
    gl = cmod._gate_logits(feat_t, h, matched_m)
    if use_bayes:
        prev_g = cmod.bayes_gamma
        cmod.bayes_gamma = float(bayes_gamma)
        try:
            pi = cmod._apply_bayes_filter(gl, p_nn, order_data, matched_m, input_ids)
        finally:
            cmod.bayes_gamma = prev_g
    else:
        pi = F.softmax(gl, dim=-1)
    pne = pi[..., 0]
    for oi, (_, _, cp) in enumerate(order_data):
        if active_orders_mask is None or active_orders_mask[oi]:
            pne = pne + pi[..., 1 + oi] * (1.0 - cp.sum(dim=-1))
    pm = pne.unsqueeze(-1) * p_nn
    for oi, (m, ct, cp) in enumerate(order_data):
        if active_orders_mask is None or active_orders_mask[oi]:
            pm = pm.scatter_add(2, ct, (pi[..., 1 + oi] * m.float()).unsqueeze(-1) * cp)
    return torch.log(pm.clamp_min(1e-30))


def _update_feats_for_pnn(
    p_nn: torch.Tensor,
    order_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    feat_t: torch.Tensor,
) -> torch.Tensor:
    """Recompute only neural-dependent gate features [ent_nn, max_nn, agree_k] for new p_nn."""
    out = feat_t.clone()
    out[..., 0] = -(p_nn * torch.log(p_nn.clamp_min(1e-30))).sum(dim=-1)
    out[..., 1] = p_nn.amax(dim=-1)
    for oi, (_, c_toks, c_probs) in enumerate(order_data):
        nn_on_sup = p_nn.gather(2, c_toks)
        out[..., 2 + 4 * oi + 3] = (nn_on_sup * (c_probs > 0).float()).sum(dim=-1)
    return out


@torch.no_grad()
def _eval_val_bpb_multi(
    model,
    val_windows: dict,
    cmod_tables: cm.CorpusMemoryModule,
    cmod_37: cm.CorpusMemoryModule,
    cmod_all: cm.CorpusMemoryModule,
    bpe_safe: bool,
    bpe_penalties: tuple[float, ...],
    default_bpe_pen: float,
    mask_37: tuple[bool, ...],
    device: str = "cuda",
    batch_size: int = 16,
) -> dict[str, dict[str, float]]:
    """Evaluate ALL Phase-A candidates in ONE single batched neural forward pass."""
    model.eval()
    cmod_tables.eval()
    cmod_37.eval()
    cmod_all.eval()

    names = ["base_interp"]
    if bpe_safe:
        for pen in bpe_penalties:
            names.append(f"bpe_only_{pen:g}")
    names.extend(["ng3_7_nobpe", "all_nobpe"])
    if bpe_safe and default_bpe_pen > 0.0:
        names.extend([
            "ng3_7_bpe",
            "all_bpe",
            "all_bpe_bayes_0.95",
            "all_bpe_bayes_0.98",
            "all_bpe_bayes_1.0",
            "ng3_7_bpe_bayes_0.98",
        ])

    nll_sums: dict[str, dict[str, float]] = {n: {} for n in names}
    prev_use_bpe = cmod_tables.use_bpe_mask
    prev_pen = cmod_tables.bpe_penalty
    try:
        for lang in ("es", "ca", "gl", "eu"):
            x_all, y_all, _, total_bytes = val_windows[lang]
            lang_sums = {n: 0.0 for n in names}
            n_win = x_all.shape[0]
            for i in range(0, n_win, batch_size):
                xb = torch.from_numpy(x_all[i : i + batch_size]).to(device, dtype=torch.int64)
                yb = torch.from_numpy(y_all[i : i + batch_size]).to(device, dtype=torch.int64)
                y_flat = yb.reshape(-1)
                lp, h = _forward_hf_with_hidden(model, xb)
                doc_ids = (xb == model.config.eos_token_id).cumsum(dim=1)

                def _acc(name: str, lp_x: torch.Tensor) -> None:
                    lang_sums[name] += float(
                        F.nll_loss(lp_x.reshape(-1, lp_x.size(-1)), y_flat, ignore_index=-100, reduction="sum").item()
                    )

                _acc("base_interp", lp)
                p_nn_nb = torch.exp(lp)
                order_data, feat_nb, matched_t = cmod_tables.lookup_all(xb, doc_ids, p_nn_nb)

                _acc("ng3_7_nobpe", _mix_from_lookup(cmod_37, p_nn_nb, h, xb, order_data, feat_nb, matched_t, active_orders_mask=mask_37, use_bayes=False))
                _acc("all_nobpe", _mix_from_lookup(cmod_all, p_nn_nb, h, xb, order_data, feat_nb, matched_t, active_orders_mask=None, use_bayes=False))

                if bpe_safe:
                    cmod_tables.use_bpe_mask = True
                    for pen in bpe_penalties:
                        cmod_tables.bpe_penalty = float(pen)
                        lp_b = cmod_tables.apply_bpe_penalty(lp, xb)
                        _acc(f"bpe_only_{pen:g}", lp_b)
                        if abs(pen - default_bpe_pen) < 1e-9 and default_bpe_pen > 0.0:
                            p_nn_b = torch.exp(lp_b)
                            feat_b = _update_feats_for_pnn(p_nn_b, order_data, feat_nb)
                            _acc("ng3_7_bpe", _mix_from_lookup(cmod_37, p_nn_b, h, xb, order_data, feat_b, matched_t, active_orders_mask=mask_37, use_bayes=False))
                            _acc("all_bpe", _mix_from_lookup(cmod_all, p_nn_b, h, xb, order_data, feat_b, matched_t, active_orders_mask=None, use_bayes=False))
                            for gm_lbl, gm in (("0.95", 0.95), ("0.98", 0.98), ("1.0", 1.0)):
                                _acc(f"all_bpe_bayes_{gm_lbl}", _mix_from_lookup(cmod_all, p_nn_b, h, xb, order_data, feat_b, matched_t, active_orders_mask=None, use_bayes=True, bayes_gamma=gm))
                            _acc("ng3_7_bpe_bayes_0.98", _mix_from_lookup(cmod_37, p_nn_b, h, xb, order_data, feat_b, matched_t, active_orders_mask=mask_37, use_bayes=True, bayes_gamma=0.98))
            denom = math.log(2.0) * float(total_bytes)
            for n in names:
                nll_sums[n][lang] = lang_sums[n] / denom
    finally:
        cmod_tables.use_bpe_mask = prev_use_bpe
        cmod_tables.bpe_penalty = prev_pen

    out: dict[str, dict[str, float]] = {}
    for n in names:
        r = nll_sums[n]
        r["ponderado"] = 0.4 * r["es"] + 0.2 * r["ca"] + 0.2 * r["gl"] + 0.2 * r["eu"]
        out[n] = r
    return out


def run_ablate_and_export(
    base_run_dir: Path,
    tables_dir: Path,
    out_run_dir: Path,
    train_npy: Path,
    val_npz: Path,
    device: str = "cuda",
    commit_fn=None,
) -> dict:
    from safetensors.torch import load_file as st_load

    t_start = time.monotonic()
    val_windows = _load_val_windows(val_npz, ctx_len=1000)
    rows = np.load(str(train_npy), mmap_mode="r")
    base_manifest = json.loads((base_run_dir / "run_metrics.json").read_text(encoding="utf-8"))

    ck100_dir = base_run_dir / "ckpt_100pct_1000.0M"
    ck075_dir = base_run_dir / "ckpt_075pct_750.0M"
    eval_bs = 16

    print("=== Phase A: Unbiased Ablation on eval_val_clean.npz (ck_100) ===", flush=True)
    m100 = AutoModelForCausalLM.from_pretrained(str(ck100_dir), dtype=torch.float32, trust_remote_code=True).to(device).eval()
    base_val = _eval_val_bpb(m100, val_windows, None, device=device, batch_size=eval_bs)
    print(f"[A1] Base ck_100 (EMA): {base_val}", flush=True)

    # Test ck_100 / ck_075 weight interpolation strictly on eval_val_clean.npz
    # Strict argmin vs base_val with -0.0002 threshold ONLY against base_val.
    sd100 = {k: v.cpu() for k, v in st_load(str(ck100_dir / "model.safetensors")).items()}
    sd075 = {k: v.cpu() for k, v in st_load(str(ck075_dir / "model.safetensors")).items()}
    interp_results = {"0.0": base_val}
    for alpha in (0.05, 0.10, 0.15):
        blended = {}
        for k, v in sd100.items():
            if v.is_floating_point():
                blended[k] = ((1.0 - alpha) * v.float() + alpha * sd075[k].float()).to(v.dtype)
            else:
                blended[k] = v
        m100.load_state_dict({k: v.to(device) for k, v in blended.items()}, strict=False)
        bv = _eval_val_bpb(m100, val_windows, None, device=device, batch_size=eval_bs)
        interp_results[str(alpha)] = bv
        print(f"[A2] Interp alpha={alpha:.2f}: {bv}", flush=True)

    best_a_str, best_a_res = min(interp_results.items(), key=lambda kv: kv[1]["ponderado"])
    if float(best_a_str) > 0.0 and best_a_res["ponderado"] < base_val["ponderado"] - 0.0002:
        best_alpha = float(best_a_str)
        best_interp_bpb = best_a_res["ponderado"]
    else:
        best_alpha = 0.0
        best_interp_bpb = base_val["ponderado"]

    # Restore best base weights for ck_100
    best_sd100 = sd100
    if best_alpha > 0.0:
        best_sd100 = {}
        for k, v in sd100.items():
            if v.is_floating_point():
                best_sd100[k] = ((1.0 - best_alpha) * v.float() + best_alpha * sd075[k].float()).to(v.dtype)
            else:
                best_sd100[k] = v
        print(f"[A2 SELECT] Keeping ck_100/ck_075 alpha={best_alpha:.2f} (clean BPB {best_interp_bpb:.4f})", flush=True)
    else:
        print(f"[A2 SELECT] Keeping pure ck_100 (alpha=0.0, clean BPB {base_val['ponderado']:.4f})", flush=True)
    m100.load_state_dict({k: v.to(device) for k, v in best_sd100.items()}, strict=False)
    del sd075
    gc.collect()

    # Load 498k cal table + BPE mask
    orders = cm.CORPUS_ORDERS
    top_ks = tuple(cm.DEFAULT_TOP_K[n] for n in orders)
    discounts = tuple(0.5 for _ in orders)
    cal_tables_498k = st_load(str(tables_dir / "tables_498k.safetensors"))
    bpe_mask_500k = np.load(str(tables_dir / "bpe_mask_500k.npy"))
    bpe_flag, bpe_tot, bpe_fp = _check_bpe_fp_rate(bpe_mask_500k, val_npz)
    print(f"[A3] BPE mask 500k FP on eval_val_clean: {bpe_flag}/{bpe_tot} ({bpe_fp:.6f})", flush=True)
    bpe_safe = bpe_fp < 1e-4
    default_bpe_pen = 7.0 if bpe_safe else 0.0

    # Build cal CorpusMemoryModule on 498k table + BPE mask
    cal_cmod = cm.CorpusMemoryModule(
        hidden_size=m100.config.hidden_size,
        orders=orders,
        top_ks=top_ks,
        discounts=discounts,
        use_bpe_mask=bpe_safe,
        bpe_penalty=default_bpe_pen,
        use_bayes_filter=False,
        gate_hidden=64,
        vocab_size=m100.config.vocab_size,
        eos_token_id=m100.config.eos_token_id,
    ).to(device)
    cal_cmod.attach_tables(cal_tables_498k, device=device)
    if bpe_safe:
        cal_cmod.attach_bpe_mask(bpe_mask_500k, device=device)

    # Extract gate calibration cache on held-out [498_000, 500_000) ONCE!
    cal_rows = np.asarray(rows[498_000:500_000], dtype=np.int64)
    feats, h_fp16, matched, pnn_t, pmem_t, cal_base_nll = _extract_gate_dataset(m100, cal_rows, cal_cmod, device=device, batch_size=eval_bs)
    print(f"[A4] Cal cache [498k, 500k): matched={feats.shape[0]:,}/{2000*1000:,} ({100*feats.shape[0]/2e6:.1f}%) base_nll={cal_base_nll:.4f}", flush=True)

    # Fit Gate 1: Short/mid n-grams (3..7) only
    mask_37 = tuple(n <= 7 for n in orders)
    cmod_37 = cm.CorpusMemoryModule(
        hidden_size=m100.config.hidden_size,
        orders=orders,
        top_ks=top_ks,
        discounts=discounts,
        use_bpe_mask=bpe_safe,
        bpe_penalty=default_bpe_pen,
        use_bayes_filter=False,
        gate_hidden=64,
        vocab_size=m100.config.vocab_size,
        eos_token_id=m100.config.eos_token_id,
    ).to(device)
    fit_37 = _fit_gate_from_cache(cmod_37, feats, h_fp16, matched, pnn_t, pmem_t, device=device, active_orders_mask=mask_37)
    print(f"[A5] Fitted gate (3..7): {fit_37}", flush=True)

    # Fit Gate 2: All orders (3,4,5,6,7,10,16)
    cmod_all = cm.CorpusMemoryModule(
        hidden_size=m100.config.hidden_size,
        orders=orders,
        top_ks=top_ks,
        discounts=discounts,
        use_bpe_mask=bpe_safe,
        bpe_penalty=default_bpe_pen,
        use_bayes_filter=False,
        gate_hidden=64,
        vocab_size=m100.config.vocab_size,
        eos_token_id=m100.config.eos_token_id,
    ).to(device)
    fit_all = _fit_gate_from_cache(cmod_all, feats, h_fp16, matched, pnn_t, pmem_t, device=device, active_orders_mask=None)
    print(f"[A6] Fitted gate (all 3..16): {fit_all}", flush=True)

    # Single-pass multi-candidate evaluation on eval_val_clean.npz!
    print("[A7] Running single-pass multi-candidate eval on eval_val_clean.npz...", flush=True)
    multi = _eval_val_bpb_multi(
        m100,
        val_windows,
        cal_cmod,
        cmod_37,
        cmod_all,
        bpe_safe=bpe_safe,
        bpe_penalties=(5.0, 7.0, 10.0),
        default_bpe_pen=default_bpe_pen,
        mask_37=mask_37,
        device=device,
        batch_size=eval_bs,
    )
    for k, v in multi.items():
        print(f"  [{k:22s}] pond={v['ponderado']:.5f} (es={v['es']:.4f} ca={v['ca']:.4f} gl={v['gl']:.4f} eu={v['eu']:.4f})", flush=True)

    # Determine best BPE penalty from standalone sweep
    best_bpe_pen = 0.0
    if bpe_safe:
        best_bpe_pen = max((5.0, 7.0, 10.0), key=lambda p: -multi[f"bpe_only_{p:g}"]["ponderado"])

    # Candidate definitions (name, orders, use_bpe, bpe_pen, use_bayes, bayes_gamma)
    orders_37 = tuple(n for n in orders if n <= 7)
    cand_defs = [
        ("ng3_7_nobpe", orders_37, False, 0.0, False, 0.98),
        ("all_nobpe", orders, False, 0.0, False, 0.98),
    ]
    if bpe_safe and default_bpe_pen > 0.0:
        cand_defs.extend([
            ("ng3_7_bpe", orders_37, True, default_bpe_pen, False, 0.98),
            ("all_bpe", orders, True, default_bpe_pen, False, 0.98),
            ("all_bpe_bayes_0.95", orders, True, default_bpe_pen, True, 0.95),
            ("all_bpe_bayes_0.98", orders, True, default_bpe_pen, True, 0.98),
            ("all_bpe_bayes_1.0", orders, True, default_bpe_pen, True, 1.0),
            ("ng3_7_bpe_bayes_0.98", orders_37, True, default_bpe_pen, True, 0.98),
        ])
    cand_defs.sort(key=lambda x: multi[x[0]]["ponderado"])
    win_name, win_orders, win_use_bpe, win_bpe_pen, win_bayes, win_gamma = cand_defs[0]
    win_bpb = multi[win_name]["ponderado"]
    win_top_ks = tuple(cm.DEFAULT_TOP_K[n] for n in win_orders)
    win_discounts = tuple(0.5 for _ in win_orders)
    # Prepare winning ck_100 gate module (refit cleanly only if orders_37 won, since cmod_37 has n_orders=7)
    if win_orders == orders:
        win_cmod_ck100 = cmod_all
        win_fit_ck100 = fit_all
    else:
        win_cmod_ck100 = cm.CorpusMemoryModule(
            hidden_size=m100.config.hidden_size,
            orders=win_orders,
            top_ks=win_top_ks,
            discounts=win_discounts,
            use_bpe_mask=win_use_bpe,
            bpe_penalty=win_bpe_pen,
            use_bayes_filter=win_bayes,
            bayes_gamma=win_gamma,
            gate_hidden=64,
            vocab_size=m100.config.vocab_size,
            eos_token_id=m100.config.eos_token_id,
        ).to(device)
        keep_ord = [i for i, n in enumerate(orders) if n in win_orders]
        feat_cols = [0, 1]
        for oi in keep_ord:
            feat_cols.extend([2 + 4 * oi + j for j in range(4)])
        win_fit_ck100 = _fit_gate_from_cache(
            win_cmod_ck100,
            feats[:, feat_cols],
            h_fp16,
            matched[:, keep_ord],
            pnn_t,
            pmem_t[:, keep_ord],
            device=device,
            active_orders_mask=None,
            seed=101,
        )
    win_cmod_ck100.use_bpe_mask = bool(win_use_bpe)
    win_cmod_ck100.bpe_penalty = float(win_bpe_pen)
    win_cmod_ck100.use_bayes_filter = bool(win_bayes)
    win_cmod_ck100.bayes_gamma = float(win_gamma)

    print(
        f"=== WINNING CONFIG on eval_val_clean.npz: {win_name} BPB={win_bpb:.5f} "
        f"(gain={1000*(win_bpb - base_val['ponderado']):+.2f} mBPB) "
        f"alpha={best_alpha} orders={win_orders} bpe={win_use_bpe}:{win_bpe_pen} "
        f"bayes={win_bayes}:{win_gamma} best_standalone_bpe_pen={best_bpe_pen} ===",
        flush=True,
    )

    # Free non-winning Phase A objects
    del cal_cmod, cal_tables_498k, feats, h_fp16, matched, pnn_t, pmem_t
    if win_cmod_ck100 is not cmod_all:
        del cmod_all
    del cmod_37
    gc.collect()
    torch.cuda.empty_cache()

    # Phase B: Fit & export all 5 checkpoints with the single winning config!
    print("=== Phase B: Fit & Export All 5 Locked Checkpoints ===", flush=True)
    out_run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_exports = {}
    cached_full_tables: dict[int, dict[str, torch.Tensor]] = {}
    cached_cal_tables: dict[int, dict[str, torch.Tensor]] = {}
    cached_bpe_masks: dict[int, np.ndarray] = {}
    cached_bpe_safe: dict[int, bool] = {500_000: bpe_safe}
    if win_use_bpe:
        cached_bpe_masks[500_000] = bpe_mask_500k

    # Exact FLOPs accounting for calibration forward passes + gate fits
    active_p = int(base_manifest["active_parameters"])
    total_gate_fit_flops = 0
    total_cal_rows = 0

    # Export ck_100 FIRST (reusing m100 and win_cmod_ck100!)
    for ck_name in ("ckpt_100pct_1000.0M", "ckpt_075pct_750.0M", "ckpt_050pct_500.0M", "ckpt_025pct_250.0M", "ckpt_010pct_100.0M"):
        n_prefix = CKPT_PREFIX_ROWS[ck_name]
        base_ck = base_run_dir / ck_name
        out_ck = out_run_dir / ck_name
        cal_prefix = n_prefix - CAL_ROWS
        if n_prefix not in cached_full_tables:
            cached_full_tables.clear()
            cached_full_tables[n_prefix] = st_load(str(tables_dir / f"tables_{n_prefix // 1000}k.safetensors"))
        if win_use_bpe and n_prefix not in cached_bpe_masks:
            cached_bpe_masks[n_prefix] = np.load(str(tables_dir / f"bpe_mask_{n_prefix // 1000}k.npy"))
            fl_p, tot_p, fp_p = _check_bpe_fp_rate(cached_bpe_masks[n_prefix], val_npz)
            cached_bpe_safe[n_prefix] = fp_p < 1e-4
            print(f"[BPE {n_prefix // 1000}k] FP={fl_p}/{tot_p} ({fp_p:.6f}) safe={cached_bpe_safe[n_prefix]}", flush=True)
        ck_use_bpe = bool(win_use_bpe and cached_bpe_safe.get(n_prefix, False))

        if ck_name == "ckpt_100pct_1000.0M":
            # Reuse m100 & already-fitted win_cmod_ck100!
            win_cmod_ck100.attach_tables(cached_full_tables[n_prefix], device=device)
            if ck_use_bpe:
                win_cmod_ck100.attach_bpe_mask(cached_bpe_masks[n_prefix], device=device)
            clean_bpb_c = _eval_val_bpb(m100, val_windows, win_cmod_ck100, device=device, batch_size=eval_bs)
            total_cal_rows += CAL_ROWS
            total_gate_fit_flops += 2 * active_p * 1000 * CAL_ROWS + 6 * win_fit_ck100["gate_params"] * win_fit_ck100["matched_tokens"] * win_fit_ck100["epochs"]
            exp_info = _export_augmented_checkpoint(
                base_ck,
                out_ck,
                win_cmod_ck100,
                cached_full_tables[n_prefix],
                cached_bpe_masks[n_prefix] if ck_use_bpe else None,
                ck_use_bpe,
                win_bpe_pen,
                win_bayes,
                win_gamma,
                win_orders,
                win_top_ks,
                win_discounts,
                base_state_override=best_sd100 if best_alpha > 0.0 else None,
            )
            ckpt_exports[ck_name] = {
                "prefix_rows": n_prefix,
                "cal_rows": [cal_prefix, n_prefix],
                "cal_base_nll": round(cal_base_nll, 5),
                "fit": win_fit_ck100,
                "val_clean_bpb": clean_bpb_c,
                "use_bpe_mask": ck_use_bpe,
                "export": exp_info,
            }
            print(
                f"[EXPORT {ck_name}] size={exp_info['safetensors_mb']}MB "
                f"clean_bpb={clean_bpb_c['ponderado']:.5f} weights={win_fit_ck100['mean_gate_weights']}",
                flush=True,
            )
            del m100, win_cmod_ck100, best_sd100
            if "sd100" in locals():
                del sd100
            gc.collect()
            torch.cuda.empty_cache()
        else:
            if cal_prefix not in cached_cal_tables:
                cached_cal_tables.clear()
                cached_cal_tables[cal_prefix] = st_load(str(tables_dir / f"tables_{cal_prefix // 1000}k.safetensors"))
            m = AutoModelForCausalLM.from_pretrained(str(base_ck), dtype=torch.float32, trust_remote_code=True).to(device).eval()
            c_cal = cm.CorpusMemoryModule(
                hidden_size=m.config.hidden_size,
                orders=win_orders,
                top_ks=win_top_ks,
                discounts=win_discounts,
                use_bpe_mask=ck_use_bpe,
                bpe_penalty=win_bpe_pen if ck_use_bpe else 0.0,
                use_bayes_filter=win_bayes,
                bayes_gamma=win_gamma,
                gate_hidden=64,
                vocab_size=m.config.vocab_size,
                eos_token_id=m.config.eos_token_id,
            ).to(device)
            c_cal.attach_tables(cached_cal_tables[cal_prefix], device=device)
            if ck_use_bpe:
                c_cal.attach_bpe_mask(cached_bpe_masks[n_prefix], device=device)

            c_rows = np.asarray(rows[cal_prefix:n_prefix], dtype=np.int64)
            feats_c, h_c, match_c, pnn_c, pmem_c, base_nll_c = _extract_gate_dataset(m, c_rows, c_cal, device=device, batch_size=eval_bs)
            fit_c = _fit_gate_from_cache(c_cal, feats_c, h_c, match_c, pnn_c, pmem_c, device=device, seed=101)
            total_cal_rows += CAL_ROWS
            total_gate_fit_flops += 2 * active_p * 1000 * CAL_ROWS + 6 * fit_c["gate_params"] * fit_c["matched_tokens"] * fit_c["epochs"]

            exp_info = _export_augmented_checkpoint(
                base_ck,
                out_ck,
                c_cal,
                cached_full_tables[n_prefix],
                cached_bpe_masks[n_prefix] if ck_use_bpe else None,
                ck_use_bpe,
                win_bpe_pen,
                win_bayes,
                win_gamma,
                win_orders,
                win_top_ks,
                win_discounts,
                base_state_override=None,
            )
            ckpt_exports[ck_name] = {
                "prefix_rows": n_prefix,
                "cal_rows": [cal_prefix, n_prefix],
                "cal_base_nll": round(base_nll_c, 5),
                "fit": fit_c,
                "use_bpe_mask": ck_use_bpe,
                "export": exp_info,
            }
            print(
                f"[EXPORT {ck_name}] size={exp_info['safetensors_mb']}MB "
                f"matched_nll {fit_c['base_matched_nll']:.4f}->{fit_c['fitted_matched_nll']:.4f} "
                f"weights={fit_c['mean_gate_weights']}",
                flush=True,
            )
            del m, c_cal, feats_c, h_c, match_c, pnn_c, pmem_c
            gc.collect()
            torch.cuda.empty_cache()

        if commit_fn is not None:
            commit_fn()

    # Inline strict verification on exported ck_100
    print("=== Inline Verification on Exported ck_100 ===", flush=True)
    verify_res = _verify_exported_checkpoint(out_run_dir / "ckpt_100pct_1000.0M", device=device)
    print(f"[VERIFY ck_100] {verify_res}", flush=True)

    # Write manifest in canonical checkpoint order (compatible with eval_remote_official!)
    base_cons = int(base_manifest["flops_total_conservative"])
    base_6nd_strict = int(base_manifest["flops_6ND_strict_vocab"])
    total_cons = base_cons + total_gate_fit_flops
    total_6nd_strict = base_6nd_strict + total_gate_fit_flops
    assert total_cons <= 3.0e17, f"Conservative FLOPs exceeded 3e17: {total_cons}"
    assert total_6nd_strict <= 3.0e17, f"6ND_strict FLOPs exceeded 3e17: {total_6nd_strict}"

    summary = {
        "status": "completed",
        "base_run": base_run_dir.name,
        "run": out_run_dir.name,
        "checkpoints": [str(out_run_dir / k) for k in CKPT_PREFIX_ROWS.keys()],
        "wall_seconds": round(time.monotonic() - t_start, 2),
        "ablation_ck100": {
            "base_ema": base_val,
            "interp_ck075": interp_results,
            "selected_alpha_ck075": best_alpha,
            "bpe_fp_500k": {"flagged": bpe_flag, "total": bpe_tot, "rate": bpe_fp, "safe": bpe_safe},
            "best_standalone_bpe_pen": best_bpe_pen,
            "fit_37": fit_37,
            "fit_all": fit_all,
            "multi_eval_498k": multi,
            "winner": {
                "name": win_name,
                "clean_bpb_498k": win_bpb,
                "clean_bpb_500k": ckpt_exports["ckpt_100pct_1000.0M"]["val_clean_bpb"]["ponderado"],
                "gain_mbpb_vs_base": round(1000.0 * (ckpt_exports["ckpt_100pct_1000.0M"]["val_clean_bpb"]["ponderado"] - base_val["ponderado"]), 2),
                "orders": list(win_orders),
                "top_ks": list(win_top_ks),
                "discounts": list(win_discounts),
                "use_bpe_mask": win_use_bpe,
                "bpe_penalty": win_bpe_pen,
                "use_bayes_filter": win_bayes,
                "bayes_gamma": win_gamma,
                "alpha_ck075": best_alpha,
            },
        },
        "exports": {k: ckpt_exports[k] for k in CKPT_PREFIX_ROWS.keys()},
        "verify_ck100": verify_res,
        "distinct_rows_read": 500_000,
        "base_filas_repetidas": int(base_manifest.get("filas_repetidas", 500_000)),
        "gate_cal_filas_repetidas": total_cal_rows,
        "filas_repetidas": int(base_manifest.get("filas_repetidas", 500_000)) + total_cal_rows,
        "base_flops_total_conservative": base_cons,
        "base_flops_6ND_strict_vocab": base_6nd_strict,
        "gate_fit_flops": total_gate_fit_flops,
        "flops_total_conservative": total_cons,
        "flops_6ND_strict_vocab": total_6nd_strict,
    }
    tmp_m = out_run_dir / ".run_metrics.json.tmp"
    tmp_m.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_m, out_run_dir / "run_metrics.json")
    if commit_fn is not None:
        commit_fn()
    return summary


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-run-dir", type=Path, required=True, help="Carpeta del run base con ckpt_* y run_metrics.json")
    ap.add_argument("--tables-dir", type=Path, required=True, help="Carpeta con tables_*.safetensors y bpe_mask_*.npy")
    ap.add_argument("--out-run-dir", type=Path, required=True, help="Carpeta de salida para checkpoints aumentados")
    ap.add_argument("--train-npy", type=Path, required=True, help="Array .npy de filas de entrenamiento (500k x 1001)")
    ap.add_argument("--val-npz", type=Path, required=True, help="Archivo eval_val_clean.npz (verificado por SHA-256)")
    ap.add_argument("--device", type=str, default="cuda", help="Dispositivo PyTorch (default: cuda)")
    args = ap.parse_args(argv)

    summary = run_ablate_and_export(
        base_run_dir=args.base_run_dir,
        tables_dir=args.tables_dir,
        out_run_dir=args.out_run_dir,
        train_npy=args.train_npy,
        val_npz=args.val_npz,
        device=args.device,
    )
    print(json.dumps(summary.get("ablation_ck100", {}).get("winner", {}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
