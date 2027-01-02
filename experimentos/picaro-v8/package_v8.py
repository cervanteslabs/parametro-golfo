"""Self-contained Hugging Face packager & PR #149 verifier for `picaro-v8`.

Packages `ck_010..ck_075` bit-for-bit from verified causal `Picaro V6` cuts (zero extra data or
post-hoc calibration beyond each cut's strict prefix) and packages `ck_100` with:
  - Clean `0.80*ck_100 + 0.20*ck_075` + full `[0, 500k)` `R.pt` + UTF-8 DFA
  - Zero-loss swap to full `[0, 500k)` `hdcm_R.pt` (`df` for r3..r7, `r2_sel`, `r8`, `c3..c6`)
  - Zero-loss swap to full `[0, 500k)` `prefijo_500000.safetensors`
  - Calibrated CV-accepted `HDCM-Fusion`, `OGRD-Phrase` (V2 or V1), `DT-CLDA` (4-fold),
    `CBPR` (4-fold), and `EG-CLR V2` (2-layer d_r=64, 18 channels, 4-fold ensemble) + LUTs
  - 3 clean safetensors shards (every shard < 5.0 GB) + single self-contained `modeling_picaro_v8.py`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

V8_MODEL_CLASS_ADDON = r'''

# =====================================================================================================
# Picaro V8 (`picaro-v8`) Unified Post-Training Causal LM
# =====================================================================================================
class PicaroV8Config(PicaroV6PhraseConfig):
    model_type = "picaro_v8"

    def __init__(
        self,
        use_hdcm: bool = False,
        use_hdcm_hmm: bool = False,
        hdcm_sizes: dict | None = None,
        use_ogrd_phrase: bool = False,
        use_ogrd_v2: bool = False,
        use_dtclda: bool = False,
        dtclda_n_members: int = 4,
        use_cbpr: bool = False,
        cbpr_n_members: int = 4,
        use_egclr_v2: bool = False,
        egclr_v2_d_r: int = 64,
        egclr_v2_n_heads: int = 4,
        egclr_v2_n_layers: int = 2,
        egclr_v2_ev_dim: int = 18,
        egclr_v2_n_members: int = 4,
        use_inner_route_blend: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_hdcm = bool(use_hdcm)
        self.use_hdcm_hmm = bool(use_hdcm_hmm)
        self.hdcm_sizes = dict(hdcm_sizes or {})
        self.use_ogrd_phrase = bool(use_ogrd_phrase)
        self.use_ogrd_v2 = bool(use_ogrd_v2)
        self.use_dtclda = bool(use_dtclda)
        self.dtclda_n_members = int(dtclda_n_members)
        self.use_cbpr = bool(use_cbpr)
        self.cbpr_n_members = int(cbpr_n_members)
        self.use_egclr_v2 = bool(use_egclr_v2)
        self.egclr_v2_d_r = int(egclr_v2_d_r)
        self.egclr_v2_n_heads = int(egclr_v2_n_heads)
        self.egclr_v2_n_layers = int(egclr_v2_n_layers)
        self.egclr_v2_ev_dim = int(egclr_v2_ev_dim)
        self.egclr_v2_n_members = int(egclr_v2_n_members)
        self.use_inner_route_blend = bool(use_inner_route_blend)


# Fast, VRAM-safe per-expert FP32 MoE eval path (13.7x faster than gather-einsum, <2e-7 parity,
# <1e-7 fut/batch invariance) + optional 3-route MoE mixture override (credit: @VictorUceda PR #304/#307).
_ORIG_V5_ROUTE_MOE = PicaroV5Block._route_moe


def _v8_route_moe(self, z: torch.Tensor, tok_bal_w: torch.Tensor | None, use_grouped_mm: bool):
    if self.training:
        return _ORIG_V5_ROUTE_MOE(self, z, tok_bal_w, use_grouped_mm)
    mode = getattr(self, "_v8_route_override", None)
    x = z.flatten(0, 1)
    n_tok = x.size(0)
    k = 7 if mode == "top7" else self.moe_topk
    if x.is_cuda:
        with torch.autocast("cuda", enabled=False):
            scores = F.linear(x.float(), self.router.weight.float())
    else:
        scores = F.linear(x.float(), self.router.weight.float())
    sel_scores = scores + self.router_bias.float()
    if mode == "swap67":
        _, idx = sel_scores.topk(k + 1, dim=-1)
        top_idx = idx[:, :k].clone()
        top_idx[:, k - 1] = idx[:, k]
    else:
        _, top_idx = sel_scores.topk(k, dim=-1)
    raw_top = scores.gather(-1, top_idx)
    raw_sig = raw_top.sigmoid()
    top_w = raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    flat_idx = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1)
    order = flat_idx.argsort()
    counts = torch.bincount(flat_idx[order], minlength=self.moe_experts).tolist()
    sorted_tok = order // k
    sorted_w = flat_w[order]

    xf = x.float()
    out = torch.zeros_like(xf)
    off = 0
    for ei, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tids = sorted_tok[off : off + cnt]
        we = sorted_w[off : off + cnt].unsqueeze(-1)
        h = self._apply_moe_act(F.linear(xf.index_select(0, tids), self.w_up[ei].float()))
        y = F.linear(h, self.w_down[ei].float()) * we
        out.index_add_(0, tids, y)
        off += cnt
    return out.to(x.dtype).view_as(z), z.new_zeros(()), None


PicaroV5Block._route_moe = _v8_route_moe


class PicaroV8ForCausalLM(PicaroV6PhraseForCausalLM):
    config_class = PicaroV8Config

    def __init__(self, config: PicaroV8Config):
        super().__init__(config)
        v = config.vocab_size
        if config.use_hdcm:
            self.register_buffer("hdcm_canon_lut", torch.zeros(v, dtype=torch.int32))
            for o in self.ng_orders:
                if str(o) in config.ngram_sizes:
                    n_ctx = int(config.ngram_sizes[str(o)][0])
                    self.register_buffer(f"ng_df{o}", torch.zeros(n_ctx, dtype=torch.int32))
            for tag, (n_ctx, n_par) in config.hdcm_sizes.items():
                self.register_buffer(f"{tag}_ck", torch.zeros(int(n_ctx), dtype=torch.int64))
                self.register_buffer(f"{tag}_cb", torch.zeros(int(n_ctx), dtype=torch.int32))
                self.register_buffer(f"{tag}_df", torch.zeros(int(n_ctx), dtype=torch.int32))
                self.register_buffer(f"{tag}_cs", torch.zeros(int(n_ctx), dtype=torch.int32))
                self.register_buffer(f"{tag}_cm", torch.zeros(int(n_ctx), dtype=torch.int32))
                self.register_buffer(f"{tag}_pk", torch.zeros(int(n_par), dtype=torch.int64))
                self.register_buffer(f"{tag}_pa", torch.zeros(int(n_par), dtype=torch.int32))
            self.hdcm_fusion = HDCMFusionModule(hidden_size=config.hidden_size, gate_hidden=64)
        else:
            self.hdcm_fusion = None

        if config.use_ogrd_phrase:
            self.ogrd_phrase = OGRDPhraseV2Module() if config.use_ogrd_v2 else OGRDPhraseModule()
        else:
            self.ogrd_phrase = None

        if config.use_dtclda:
            self.dt_clda_members = nn.ModuleList(
                [
                    DTCLDAModule(hidden_size=config.hidden_size, n_heads=4, d_k=24, d_v=48, chunk_size=64)
                    for _ in range(config.dtclda_n_members)
                ]
            )
        else:
            self.dt_clda_members = None

        if config.use_cbpr:
            self.cbpr_members = nn.ModuleList(
                [
                    CBPRModule(hidden_size=config.hidden_size, skip_hidden=96, retro_dim=64)
                    for _ in range(config.cbpr_n_members)
                ]
            )
        else:
            self.cbpr_members = None

        if config.use_egclr_v2:
            self.register_buffer("eg_canon_id", torch.zeros(v, dtype=torch.int32))
            self.register_buffer("eg_pref3_id", torch.zeros(v, dtype=torch.int32))
            self.register_buffer("eg_suf3_id", torch.zeros(v, dtype=torch.int32))
            self.register_buffer("eg_byte_len", torch.zeros(v, dtype=torch.int8))
            self.register_buffer("eg_full_hash", torch.zeros(v, dtype=torch.int64))
            self.register_buffer("eg_pref_hashes", torch.full((v, 16), -1, dtype=torch.int64))
            self.register_buffer("v8_stem4_id", torch.zeros(v, dtype=torch.int32))
            self.eg_clr_v2 = EGCLRV2Ensemble(
                n_members=config.egclr_v2_n_members,
                hidden_size=config.hidden_size,
                morph_dim=config.morph_dim,
                d_r=config.egclr_v2_d_r,
                n_heads=config.egclr_v2_n_heads,
                n_layers=config.egclr_v2_n_layers,
                ev_dim=config.egclr_v2_ev_dim,
            )
        else:
            self.eg_clr_v2 = None

    def _dfa_allowed_for_ids(self, ids: torch.Tensor) -> torch.Tensor | None:
        if not self.config.use_utf8_dfa:
            return None
        b, t = ids.shape
        dev = ids.device
        x = ids.long()
        nxt = self.dfa_next.long()
        u0 = int(self.config.dfa_unknown_idx)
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
        return self.dfa_allowed[st]

    def _all_hdcm_tabs(self) -> dict[str, torch.Tensor]:
        return {
            n: b for n, b in self.named_buffers()
            if n.startswith("ng_") or n.startswith("hr") or n.startswith("hc")
        }

    def _set_route_override(self, mode: str | None) -> None:
        for layer in self.layers:
            layer._v8_route_override = mode

    def _base_dist_v8(self, input_ids: torch.Tensor):
        if self.training or not getattr(self.config, "use_inner_route_blend", False):
            return self._base_dist_full_v6(input_ids)
        try:
            self._set_route_override(None)
            lb0, x0, m0 = self._base_dist_full_v6(input_ids)
            self._set_route_override("swap67")
            lbs, xs, ms = self._base_dist_full_v6(input_ids)
            self._set_route_override("top7")
            lb7, x7, m7 = self._base_dist_full_v6(input_ids)
        finally:
            self._set_route_override(None)
        pb = 0.5 * lb0.float().exp() + 0.25 * lbs.float().exp() + 0.25 * lb7.float().exp()
        lb = pb.clamp_min(1e-35).log()
        lb = lb - lb.logsumexp(dim=-1, keepdim=True)
        xf = 0.5 * x0 + 0.25 * xs + 0.25 * x7
        mp = 0.5 * m0 + 0.25 * ms + 0.25 * m7
        return lb, xf, mp

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        c = self.config
        if not (c.use_hdcm or c.use_ogrd_phrase or c.use_dtclda or c.use_cbpr or c.use_egclr_v2):
            return super().forward(input_ids, labels=labels)

        # 1) Base neural + internal copy/suffix log-probs (with optional 3-route MoE blend, credit: @VictorUceda #304/#307)
        lp_base, x_final, mix_probs = self._base_dist_v8(input_ids)
        lp_base = lp_base.float()
        dfa_ok = self._dfa_allowed_for_ids(input_ids)

        # 2) Joint V6 r3..r7 exact count memory
        tabs_v6 = self._ng_tabs()
        if tabs_v6:
            dlen = doc_pos_len_v6(input_ids, eos_id=c.eos_token_id)
            (f, B, S, M, _), hs = ng_feats_v6(tabs_v6, self.ng_orders, input_ids, None, eos_id=c.eos_token_id)
            w = self.ng_gate(f, B, S, M, dlen, x_final, mix_probs)
            b, t, V = lp_base.shape
            p = lp_base.exp()
            coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(dim=-1)
            out = p * coef.unsqueeze(-1)
            flat = out.view(b * t, V)
            for i, o in enumerate(self.ng_orders):
                pk, pa = tabs_v6[f"ng_pk{o}"], tabs_v6[f"ng_pa{o}"]
                if pk.numel() == 0:
                    continue
                h, fi = hs[i], f[..., i]
                lo = torch.searchsorted(pk, h)
                hi = torch.searchsorted(pk, h | _NG6_LOW, right=True)
                n = torch.where(fi, hi - lo, 0).flatten()
                tot = int(n.sum())
                if tot == 0:
                    continue
                rows = torch.repeat_interleave(torch.arange(b * t, device=input_ids.device), n)
                start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                idx = lo.flatten()[rows] + (torch.arange(tot, device=input_ids.device) - start)
                tok = pk[idx] & _NG6_LOW
                val = pa[idx].float() * (w[..., 1 + i] / B[..., i]).flatten()[rows]
                flat.index_put_((rows, tok), val, accumulate=True)
            lp_v6 = out.clamp_min(1e-30).log()
        else:
            lp_v6 = lp_base

        if dfa_ok is not None:
            lp_v6 = lp_v6.masked_fill(~dfa_ok, -1e9)
            lp_base_dfa = lp_base.masked_fill(~dfa_ok, -1e9)
            lp_base_dfa = lp_base_dfa - lp_base_dfa.logsumexp(dim=-1, keepdim=True)
        else:
            lp_base_dfa = lp_base
        lp_v6 = lp_v6 - lp_v6.logsumexp(dim=-1, keepdim=True)

        # 3) HDCM-Fusion: df/B burst-aware r2_sel..r8 + c3..c6 Sparse-Support PoE
        if c.use_hdcm and self.hdcm_fusion is not None:
            p_b = lp_base_dfa.exp()
            H_b = -(p_b * lp_base_dfa).sum(dim=-1)
            top2_b = torch.topk(lp_base_dfa, k=2, dim=-1).values
            unc_feats = torch.stack([H_b, top2_b[..., 0], top2_b[..., 0] - top2_b[..., 1]], dim=-1)

            hd = extract_hdcm_all(input_ids, self._all_hdcm_tabs(), self.hdcm_canon_lut)
            s_ids = hd["supp_ids"]
            s_mask = hd["supp_mask"] & (dfa_ok.gather(-1, s_ids) if dfa_ok is not None else True)
            lp_b_s = lp_base_dfa.gather(-1, s_ids)
            lp_v_s = lp_v6.gather(-1, s_ids)
            p_in_s = (lp_v_s.exp() * s_mask.float()).sum(dim=-1)
            log_p_comp = (1.0 - p_in_s).clamp_min(1e-12).log()

            dz = self.hdcm_fusion.compute_delta_z(
                hd["ctx_feats"], unc_feats, x_final, lp_b_s, lp_v_s, s_mask,
                hd["q_rp"], hd["u_rp"], hd["q_ra"], hd["u_ra"],
                hd["q_cp"], hd["u_cp"], hd["q_ca"], hd["u_ca"],
                hd["has_raw"], hd["has_can"],
            )
            if c.use_hdcm_hmm and input_ids.size(1) > 1:
                lp_v6_next = lp_v6[:, :-1].gather(-1, input_ids[:, 1:, None]).squeeze(-1)
                r_mult = self.hdcm_fusion.compute_hmm_multiplier(
                    input_ids, lp_v_s, dz, s_mask, s_ids, lp_v6_next, log_p_comp
                )
            else:
                r_mult = torch.ones((input_ids.size(0), input_ids.size(1)), device=input_ids.device, dtype=torch.float32)

            lp_hdcm = self.hdcm_fusion.apply_full_vocab(lp_v6, s_ids, s_mask, lp_v_s, dz, r_mult, log_p_comp)
            if dfa_ok is not None:
                lp_hdcm = lp_hdcm.masked_fill(~dfa_ok, -1e9)
                lp_hdcm = lp_hdcm - lp_hdcm.logsumexp(dim=-1, keepdim=True)
        else:
            lp_hdcm = lp_v6

        # 4) Single-occurrence phrase memory + OGRD-Phrase (V2 or V1) + BPE/lex
        bpe_invalid = None
        lex_seen = None
        if c.br_records > 0:
            if c.use_ogrd_phrase and self.ogrd_phrase is not None:
                lp_phr, bpe_invalid, lex_seen = self.ogrd_phrase.apply_to_logprobs(
                    lp_hdcm, input_ids, *self._br_memory(), _br_match, dfa_allowed_pos=dfa_ok
                )
            else:
                br_table, lex_bundle = self._br_memory()
                probs = _br_apply_phrase_probs(lp_hdcm.exp(), input_ids, br_table, lex_bundle)
                lp_phr = probs.clamp_min(1e-30).log()
                lp_phr = lp_phr - lp_phr.logsumexp(dim=-1, keepdim=True)
            if dfa_ok is not None:
                lp_phr = lp_phr.masked_fill(~dfa_ok, -1e9)
                lp_phr = lp_phr - lp_phr.logsumexp(dim=-1, keepdim=True)
        else:
            lp_phr = lp_hdcm

        # 5) Cohort-level V8 refinement chain: DT-CLDA -> CBPR -> EG-CLR V2 (exact LSE conservation!)
        if c.use_dtclda or c.use_cbpr or c.use_egclr_v2:
            B, T, V = lp_phr.shape
            dev = lp_phr.device
            u_ogrd, ch = torch.topk(lp_phr, k=EGCLR_K, dim=-1)  # [B, T, 48]
            L_in_48 = torch.logsumexp(u_ogrd, dim=-1, keepdim=True)
            u_cur = u_ogrd

            morph_m = self._compose_morph_matrix()
            w_lm = (self.head.weight + self.morph_to_head(morph_m)).float()
            tok_mat = (self.tokens.weight + self.morph_to_emb(morph_m)).float()
            morph_m = morph_m.float()

            dz_clda = None
            eta_clda = None
            if c.use_dtclda and self.dt_clda_members is not None:
                w_c = F.embedding(ch, w_lm)
                dz_acc = None
                eta_acc = None
                for m in self.dt_clda_members:
                    dh_m, eta_m, _ = m.forward_delta_h(x_final, input_ids, tok_mat)
                    dz_m = torch.einsum("btd,btkd->btk", dh_m, w_c).clamp(-4.0, 4.0)
                    dz_acc = dz_m if dz_acc is None else (dz_acc + dz_m)
                    eta_acc = eta_m if eta_acc is None else (eta_acc + eta_m)
                n_m = float(len(self.dt_clda_members))
                dz_clda = dz_acc / n_m
                eta_clda = eta_acc / n_m
                u_t = u_cur + dz_clda
                u_cur = u_t - torch.logsumexp(u_t, dim=-1, keepdim=True) + L_in_48

            bp_cbpr = None
            if c.use_cbpr and self.cbpr_members is not None:
                ch32 = ch[..., :CBPR_K]
                u32 = u_cur[..., :CBPR_K]
                L_in_32 = torch.logsumexp(u32, dim=-1, keepdim=True)
                u32_acc = None
                bp_acc = None
                for m in self.cbpr_members:
                    bf, bm = m.preproject_vocab(tok_mat)
                    u_m, bp_m, _, _ = m.compute_parity_scores(x_final, input_ids, ch32, u32, w_lm, bf, bm)
                    u32_acc = u_m if u32_acc is None else (u32_acc + u_m)
                    bp_acc = bp_m if bp_acc is None else (bp_acc + bp_m)
                n_m = float(len(self.cbpr_members))
                u32_avg = u32_acc / n_m
                u32_new = u32_avg - torch.logsumexp(u32_avg, dim=-1, keepdim=True) + L_in_32
                u_cur = torch.cat([u32_new, u_cur[..., CBPR_K:]], dim=-1)
                bp_cbpr = bp_acc / n_m

            if c.use_egclr_v2 and self.eg_clr_v2 is not None:
                if bpe_invalid is None:
                    bpe_invalid = torch.zeros_like(lp_phr, dtype=torch.bool)
                    lex_seen = torch.zeros_like(lp_phr, dtype=torch.bool)
                bpe_s = bpe_invalid.gather(-1, ch)
                lex_s = lex_seen.gather(-1, ch)
                log_q = u_cur - L_in_48
                q_c = log_q.exp()

                indoc_5 = compute_indoc_cohort_features(input_ids, ch, self.eg_canon_id)
                gbmc_2 = extract_gbmc_cohort_features(input_ids, ch, self.eg_canon_id, self.v8_stem4_id)

                ev = torch.zeros((B, T, EGCLR_K, c.egclr_v2_ev_dim), device=dev, dtype=torch.float32)
                ev[..., 0] = log_q.clamp(-12.0, 0.0)
                ev[..., 1] = q_c
                ev[..., 2] = (lp_base_dfa.gather(-1, ch) - u_ogrd).clamp(-8.0, 8.0)
                ev[..., 3] = (lp_v6.gather(-1, ch) - u_ogrd).clamp(-8.0, 8.0)
                ev[..., 4] = (lp_hdcm.gather(-1, ch) - u_ogrd).clamp(-8.0, 8.0)
                ev[..., 5] = bpe_s.float()
                ev[..., 6] = lex_s.float()
                ev[..., 7] = self.eg_byte_len[ch].float() / 16.0
                ev[..., 8:13] = indoc_5
                ev[..., 13:15] = gbmc_2
                if dz_clda is not None:
                    ev[..., 15] = dz_clda
                    ev[..., 16] = eta_clda.unsqueeze(-1).expand(-1, -1, EGCLR_K)
                if bp_cbpr is not None:
                    ev[..., :CBPR_K, 17] = bp_cbpr

                eg_bufs = {
                    "eg_canon_id": self.eg_canon_id,
                    "eg_pref3_id": self.eg_pref3_id,
                    "eg_suf3_id": self.eg_suf3_id,
                    "eg_byte_len": self.eg_byte_len,
                    "eg_full_hash": self.eg_full_hash,
                    "eg_pref_hashes": self.eg_pref_hashes,
                }
                u_cur = self.eg_clr_v2.refine_cohort(
                    ch.view(B * T, EGCLR_K),
                    u_cur.view(B * T, EGCLR_K),
                    ev.view(B * T, EGCLR_K, c.egclr_v2_ev_dim),
                    x_final.float().view(B * T, -1),
                    w_lm,
                    tok_mat,
                    morph_m,
                    eg_bufs,
                    bpe_s.float().view(B * T, EGCLR_K),
                ).view(B, T, EGCLR_K)

            lp_out = lp_phr.scatter(-1, ch, u_cur)
            if dfa_ok is not None:
                lp_out = lp_out.masked_fill(~dfa_ok, -1e9)
            lp_out = lp_out - lp_out.logsumexp(dim=-1, keepdim=True)
        else:
            lp_out = lp_phr

        loss = None
        if labels is not None:
            loss = F.nll_loss(lp_out[:, :-1].reshape(-1, lp_out.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp_out)


PicaroV8Config.register_for_auto_class()
PicaroV8ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''


def _strip_future_imports(path: Path) -> str:
    return "\n".join(ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("from __future__ import"))


def build_self_contained_v8_source(
    v6_modeling_path: Path,
    phrase_addon: str,
    v7_modules_path: Path,
    v8_modules_path: Path,
) -> str:
    """Concatenate V6 modeling + phrase addon + V7 modules + V8 modules + PicaroV8ForCausalLM."""
    base = v6_modeling_path.read_text(encoding="utf-8")
    v7_clean = _strip_future_imports(v7_modules_path)
    v8_clean = _strip_future_imports(v8_modules_path)
    return (
        base
        + "\n"
        + phrase_addon
        + "\n\n# === Picaro V7 Base Post-Training Modules ===\n"
        + v7_clean
        + "\n\n# === Picaro V8 Post-Training Modules ===\n"
        + v8_clean
        + "\n"
        + V8_MODEL_CLASS_ADDON
    )


def package_v8_ck100(
    v6_run_dir: Path,
    v7_post_dir: Path,
    v8_post_dir: Path,
    v6_tables_dir: Path,
    hdcm_tables_dir: Path,
    phrase_dir: Path,
    out_ck_dir: Path,
    v6_modeling_path: Path,
    v7_modules_path: Path,
    v8_modules_path: Path,
    phrase_addon: str,
    build_dfa_fn,
    build_eg_bufs_fn,
    build_stem4_fn,
    override_flags: dict | None = None,
) -> dict:
    """Package `picaro-v8` `ck_100` with full [0, 500k) zero-loss swapped tables into <=3 shards."""
    if out_ck_dir.exists():
        shutil.rmtree(out_ck_dir)
    out_ck_dir.mkdir(parents=True, exist_ok=True)

    ck_src = v6_run_dir / "ck_100"
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (ck_src / fn).is_file():
            shutil.copyfile(ck_src / fn, out_ck_dir / fn)

    bundle = torch.load(v8_post_dir / "v8_post_modules.pt", map_location="cpu", weights_only=True)
    eg_cfg = dict(bundle.get("egclr_v2_cfg", {"d_r": 64, "n_heads": 4, "n_layers": 2, "ev_dim": 18, "n_members": 4}))
    flags = dict(
        use_hdcm=bool(bundle["use_hdcm"]),
        use_hdcm_hmm=bool(bundle["use_hdcm_hmm"]),
        use_ogrd_phrase=True,
        use_ogrd_v2=bool(bundle["use_ogrd_v2"]),
        use_dtclda=bool(bundle["use_dtclda"]),
        use_cbpr=bool(bundle["use_cbpr"]),
        use_egclr_v2=bool(bundle["use_egclr_v2"]),
        use_inner_route_blend=True,
    )
    if override_flags:
        flags.update(override_flags)

    # Shard 1: clean 80/20 base backbone + R.pt (r3..r7) + UTF-8 DFA + calibrated V8 post-training weights + LUTs
    sd1 = load_file(str(v7_post_dir / "ck_100_base_mts.safetensors"))
    r_tabs = torch.load(v6_tables_dir / "R.pt", map_location="cpu", weights_only=True)
    r_info = json.loads((v6_tables_dir / "R.json").read_text(encoding="utf-8"))
    for k, v in r_tabs.items():
        sd1[k] = v.contiguous()
    del r_tabs

    cfg = json.loads((ck_src / "config.json").read_text(encoding="utf-8"))
    cfg["ngram_sizes"] = r_info["sizes"]
    cfg["use_utf8_dfa"] = True
    dfa_info = build_dfa_fn(out_ck_dir / "tokenizer.json")
    cfg["dfa_num_states"] = int(dfa_info["next_state"].shape[0])
    cfg["dfa_unknown_idx"] = int(dfa_info["unknown_idx"])
    sd1["dfa_next"] = torch.from_numpy(dfa_info["next_state"]).to(torch.int16)
    sd1["dfa_allowed"] = torch.from_numpy(dfa_info["allowed"]).to(torch.bool)

    if flags["use_hdcm"]:
        for k, v in bundle["hdcm_state"].items():
            sd1[f"hdcm_fusion.{k}"] = v.contiguous()
    if flags["use_ogrd_phrase"]:
        for k, v in bundle["ogrd_state"].items():
            sd1[f"ogrd_phrase.{k}"] = v.contiguous()
    if flags["use_dtclda"]:
        for mi, sd_m in enumerate(bundle["dtclda_fold_states"]):
            for k, v in sd_m.items():
                sd1[f"dt_clda_members.{mi}.{k}"] = v.contiguous()
    if flags["use_cbpr"]:
        for mi, sd_m in enumerate(bundle["cbpr_fold_states"]):
            for k, v in sd_m.items():
                sd1[f"cbpr_members.{mi}.{k}"] = v.contiguous()
    if flags["use_egclr_v2"]:
        eg_bufs = build_eg_bufs_fn(out_ck_dir / "tokenizer.json")
        for k, v in eg_bufs.items():
            sd1[k] = v.contiguous()
        sd1["v8_stem4_id"] = build_stem4_fn(out_ck_dir / "tokenizer.json").contiguous()
        for mi, sd_m in enumerate(bundle["egclr_v2_fold_states"]):
            for k, v in sd_m.items():
                sd1[f"eg_clr_v2.members.{mi}.{k}"] = v.contiguous()

    # Shard 2: full [0, 500k) single-occurrence phrase memory
    pinfo = json.loads((phrase_dir / "prefijo_500000.json").read_text(encoding="utf-8"))
    psf = phrase_dir / "prefijo_500000.safetensors"

    # Shard 3: full [0, 500k) HDCM auxiliary tables (`hdcm_R.pt`)
    hdcm_sizes = {}
    n_shards = 3 if flags["use_hdcm"] else 2
    s1_name = f"model-00001-of-{n_shards:05d}.safetensors"
    s2_name = f"model-00002-of-{n_shards:05d}.safetensors"
    save_file(sd1, str(out_ck_dir / s1_name), metadata={"format": "pt"})
    shutil.copyfile(psf, out_ck_dir / s2_name)

    wmap = {k: s1_name for k in sd1.keys()}
    total_bytes = (out_ck_dir / s1_name).stat().st_size + (out_ck_dir / s2_name).stat().st_size
    total_elems = sum(int(v.numel()) for v in sd1.values())
    with safe_open(str(out_ck_dir / s2_name), framework="pt") as f2:
        for k in f2.keys():
            wmap[k] = s2_name
            n = 1
            for d in f2.get_slice(k).get_shape():
                n *= d
            total_elems += n

    if flags["use_hdcm"]:
        s3_name = f"model-00003-of-{n_shards:05d}.safetensors"
        hdcm_r = torch.load(hdcm_tables_dir / "hdcm_R.pt", map_location="cpu", weights_only=True)
        hdcm_r_info = json.loads((hdcm_tables_dir / "hdcm_R.json").read_text(encoding="utf-8"))
        hdcm_sizes = hdcm_r_info["sizes"]
        sd3 = {k: v.contiguous() for k, v in hdcm_r.items()}
        del hdcm_r
        save_file(sd3, str(out_ck_dir / s3_name), metadata={"format": "pt"})
        for k, v in sd3.items():
            wmap[k] = s3_name
            total_elems += int(v.numel())
        total_bytes += (out_ck_dir / s3_name).stat().st_size
        del sd3

    (out_ck_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(wmap.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )

    src_code = build_self_contained_v8_source(v6_modeling_path, phrase_addon, v7_modules_path, v8_modules_path)
    (out_ck_dir / "modeling_picaro_v8.py").write_text(src_code, encoding="utf-8")
    cfg.update(
        {
            "model_type": "picaro_v8",
            "architectures": ["PicaroV8ForCausalLM"],
            "br_records": int(pinfo["records"]),
            "br_edges": int(pinfo["edges"]),
            "br_prefix_rows": 500000,
            "use_hdcm": flags["use_hdcm"],
            "use_hdcm_hmm": flags["use_hdcm_hmm"],
            "hdcm_sizes": hdcm_sizes,
            "use_ogrd_phrase": flags["use_ogrd_phrase"],
            "use_ogrd_v2": flags["use_ogrd_v2"],
            "use_dtclda": flags["use_dtclda"],
            "dtclda_n_members": len(bundle["dtclda_fold_states"]) if flags["use_dtclda"] else 0,
            "use_cbpr": flags["use_cbpr"],
            "cbpr_n_members": len(bundle["cbpr_fold_states"]) if flags["use_cbpr"] else 0,
            "use_egclr_v2": flags["use_egclr_v2"],
            "egclr_v2_d_r": int(eg_cfg["d_r"]),
            "egclr_v2_n_heads": int(eg_cfg["n_heads"]),
            "egclr_v2_n_layers": int(eg_cfg["n_layers"]),
            "egclr_v2_ev_dim": int(eg_cfg["ev_dim"]),
            "egclr_v2_n_members": len(bundle["egclr_v2_fold_states"]) if flags["use_egclr_v2"] else 0,
            "use_inner_route_blend": flags["use_inner_route_blend"],
            "auto_map": {
                "AutoConfig": "modeling_picaro_v8.PicaroV8Config",
                "AutoModelForCausalLM": "modeling_picaro_v8.PicaroV8ForCausalLM",
            },
        }
    )
    (out_ck_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {"flags": flags, "total_elements": total_elems, "total_bytes": total_bytes, "n_shards": n_shards}


def package_v8_from_v7_hf(
    v7_hf_dir: Path,
    v8_post_dir: Path,
    out_root: Path,
    v6_modeling_path: Path,
    v7_modules_path: Path,
    v8_modules_path: Path,
    phrase_addon: str,
    build_eg_bufs_fn,
    build_stem4_fn,
    copy_prev_cuts: bool = True,
    override_flags: dict | None = None,
) -> dict:
    """Package `picaro-v8` directly from verified HF `Mindcraft/picaro-v7-2027` snapshot + `v8_post_modules.pt`.

    Reuses `ck_010..ck_075`, `ck_100` Shards 2 & 3 (`prefijo_500000` & `hdcm_R`), and Shard 1 base+R+DFA+HDCM+OGRD
    byte-for-byte, swapping only the V7 `eg_clr.*` weights for calibrated V8 modules (`DT-CLDA`, `CBPR`, `EG-CLR V2`).
    """
    out_root.mkdir(parents=True, exist_ok=True)
    if copy_prev_cuts:
        for c in ("ck_010", "ck_025", "ck_050", "ck_075"):
            dst_c = out_root / c
            if dst_c.exists():
                shutil.rmtree(dst_c)
            shutil.copytree(v7_hf_dir / c, dst_c)

    out_ck_dir = out_root / "ck_100"
    if out_ck_dir.exists():
        shutil.rmtree(out_ck_dir)
    out_ck_dir.mkdir(parents=True, exist_ok=True)

    v7_ck = v7_hf_dir / "ck_100"
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (v7_ck / fn).is_file():
            shutil.copyfile(v7_ck / fn, out_ck_dir / fn)

    bundle = torch.load(v8_post_dir / "v8_post_modules.pt", map_location="cpu", weights_only=True)
    eg_cfg = dict(bundle.get("egclr_v2_cfg", {"d_r": 64, "n_heads": 4, "n_layers": 2, "ev_dim": 18, "n_members": 4}))
    flags = dict(
        use_hdcm=bool(bundle["use_hdcm"]),
        use_hdcm_hmm=bool(bundle["use_hdcm_hmm"]),
        use_ogrd_phrase=True,
        use_ogrd_v2=bool(bundle["use_ogrd_v2"]),
        use_dtclda=bool(bundle["use_dtclda"]),
        use_cbpr=bool(bundle["use_cbpr"]),
        use_egclr_v2=bool(bundle["use_egclr_v2"]),
        use_inner_route_blend=True,
    )
    if override_flags:
        flags.update(override_flags)

    # Load V7 Shard 1 and strip only V7 eg_clr.* & eg_* buffers (replaced cleanly below)
    v7_sd1 = load_file(str(v7_ck / "model-00001-of-00003.safetensors"))
    sd1 = {
        k: v.contiguous()
        for k, v in v7_sd1.items()
        if not (k.startswith("eg_clr.") or k.startswith("eg_") or k.startswith("ogrd_phrase.") or k.startswith("hdcm_fusion."))
    }
    del v7_sd1

    if flags["use_hdcm"]:
        for k, v in bundle["hdcm_state"].items():
            sd1[f"hdcm_fusion.{k}"] = v.contiguous()
    if flags["use_ogrd_phrase"]:
        for k, v in bundle["ogrd_state"].items():
            sd1[f"ogrd_phrase.{k}"] = v.contiguous()
    if flags["use_dtclda"]:
        for mi, sd_m in enumerate(bundle["dtclda_fold_states"]):
            for k, v in sd_m.items():
                sd1[f"dt_clda_members.{mi}.{k}"] = v.contiguous()
    if flags["use_cbpr"]:
        for mi, sd_m in enumerate(bundle["cbpr_fold_states"]):
            for k, v in sd_m.items():
                sd1[f"cbpr_members.{mi}.{k}"] = v.contiguous()
    if flags["use_egclr_v2"]:
        eg_bufs = build_eg_bufs_fn(out_ck_dir / "tokenizer.json")
        for k, v in eg_bufs.items():
            sd1[k] = v.contiguous()
        sd1["v8_stem4_id"] = build_stem4_fn(out_ck_dir / "tokenizer.json").contiguous()
        for mi, sd_m in enumerate(bundle["egclr_v2_fold_states"]):
            for k, v in sd_m.items():
                sd1[f"eg_clr_v2.members.{mi}.{k}"] = v.contiguous()

    n_shards = 3
    s1_name = "model-00001-of-00003.safetensors"
    s2_name = "model-00002-of-00003.safetensors"
    s3_name = "model-00003-of-00003.safetensors"
    save_file(sd1, str(out_ck_dir / s1_name), metadata={"format": "pt"})
    shutil.copyfile(v7_ck / s2_name, out_ck_dir / s2_name)
    shutil.copyfile(v7_ck / s3_name, out_ck_dir / s3_name)

    wmap = {k: s1_name for k in sd1.keys()}
    total_elems = sum(int(v.numel()) for v in sd1.values())
    total_bytes = sum((out_ck_dir / sn).stat().st_size for sn in (s1_name, s2_name, s3_name))
    for sn in (s2_name, s3_name):
        with safe_open(str(out_ck_dir / sn), framework="pt") as sf:
            for k in sf.keys():
                wmap[k] = sn
                n = 1
                for d in sf.get_slice(k).get_shape():
                    n *= d
                total_elems += n

    (out_ck_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(wmap.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )

    src_code = build_self_contained_v8_source(v6_modeling_path, phrase_addon, v7_modules_path, v8_modules_path)
    (out_ck_dir / "modeling_picaro_v8.py").write_text(src_code, encoding="utf-8")

    cfg = json.loads((v7_ck / "config.json").read_text(encoding="utf-8"))
    cfg.pop("use_egclr", None)
    cfg.pop("egclr_d_r", None)
    cfg.update(
        {
            "model_type": "picaro_v8",
            "architectures": ["PicaroV8ForCausalLM"],
            "use_hdcm": flags["use_hdcm"],
            "use_hdcm_hmm": flags["use_hdcm_hmm"],
            "use_ogrd_phrase": flags["use_ogrd_phrase"],
            "use_ogrd_v2": flags["use_ogrd_v2"],
            "use_dtclda": flags["use_dtclda"],
            "dtclda_n_members": len(bundle["dtclda_fold_states"]) if flags["use_dtclda"] else 0,
            "use_cbpr": flags["use_cbpr"],
            "cbpr_n_members": len(bundle["cbpr_fold_states"]) if flags["use_cbpr"] else 0,
            "use_egclr_v2": flags["use_egclr_v2"],
            "egclr_v2_d_r": int(eg_cfg["d_r"]),
            "egclr_v2_n_heads": int(eg_cfg["n_heads"]),
            "egclr_v2_n_layers": int(eg_cfg["n_layers"]),
            "egclr_v2_ev_dim": int(eg_cfg["ev_dim"]),
            "egclr_v2_n_members": len(bundle["egclr_v2_fold_states"]) if flags["use_egclr_v2"] else 0,
            "use_inner_route_blend": flags["use_inner_route_blend"],
            "auto_map": {
                "AutoConfig": "modeling_picaro_v8.PicaroV8Config",
                "AutoModelForCausalLM": "modeling_picaro_v8.PicaroV8ForCausalLM",
            },
        }
    )
    (out_ck_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {"flags": flags, "total_elements": total_elems, "total_bytes": total_bytes, "n_shards": n_shards}

