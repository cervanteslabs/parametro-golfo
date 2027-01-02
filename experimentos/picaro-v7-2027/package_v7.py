"""Self-contained Hugging Face packager & PR #149 verifier for `picaro-v7-2027`.

Packages `ck_010..ck_075` bit-for-bit from verified causal `Picaro V6` cuts (zero extra data or
post-hoc calibration beyond each cut's strict prefix) and packages `ck_100` with:
  - Clean `0.80*ck_100 + 0.20*ck_075` (+ accepted MTS head shrinkage) + full `[0, 500k)` `R.pt`
  - Zero-loss swap to full `[0, 500k)` `hdcm_R.pt` (`df` for r3..r7, `r2_sel`, `r8`, `c3..c6`)
  - Zero-loss swap to full `[0, 500k)` `prefijo_500000.safetensors`
  - Calibrated CV-accepted `HDCM-Fusion`, `OGRD-Phrase`, and `EG-CLR` modules + deterministic LUTs
  - 3 clean safetensors shards (every shard < 5.0 GB) + single self-contained `modeling_picaro_v7.py`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

V7_MODEL_CLASS_ADDON = r'''

# =====================================================================================================
# Picaro V7 (`picaro-v7-2027`) Unified Post-Training Causal LM
# =====================================================================================================
class PicaroV7Config(PicaroV6PhraseConfig):
    model_type = "picaro_v7_2027"

    def __init__(
        self,
        use_hdcm: bool = False,
        use_hdcm_hmm: bool = False,
        hdcm_sizes: dict | None = None,
        use_ogrd_phrase: bool = False,
        use_egclr: bool = False,
        egclr_d_r: int = 64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_hdcm = bool(use_hdcm)
        self.use_hdcm_hmm = bool(use_hdcm_hmm)
        self.hdcm_sizes = dict(hdcm_sizes or {})
        self.use_ogrd_phrase = bool(use_ogrd_phrase)
        self.use_egclr = bool(use_egclr)
        self.egclr_d_r = int(egclr_d_r)


class PicaroV7ForCausalLM(PicaroV6PhraseForCausalLM):
    config_class = PicaroV7Config

    def __init__(self, config: PicaroV7Config):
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
            self.ogrd_phrase = OGRDPhraseModule()
        else:
            self.ogrd_phrase = None

        if config.use_egclr:
            self.register_buffer("eg_canon_id", torch.zeros(v, dtype=torch.int32))
            self.register_buffer("eg_pref3_id", torch.zeros(v, dtype=torch.int32))
            self.register_buffer("eg_suf3_id", torch.zeros(v, dtype=torch.int32))
            self.register_buffer("eg_byte_len", torch.zeros(v, dtype=torch.int8))
            self.register_buffer("eg_full_hash", torch.zeros(v, dtype=torch.int64))
            self.register_buffer("eg_pref_hashes", torch.full((v, 16), -1, dtype=torch.int64))
            self.eg_clr = EGCLRModule(
                hidden_size=config.hidden_size,
                morph_dim=config.morph_dim,
                d_r=config.egclr_d_r,
                n_heads=4,
                ev_dim=8,
            )
        else:
            self.eg_clr = None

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

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        c = self.config
        if not (c.use_hdcm or c.use_ogrd_phrase or c.use_egclr):
            return super().forward(input_ids, labels=labels)

        # 1) Base neural + internal copy/suffix log-probs
        lp_base, x_final, mix_probs = self._base_dist_full_v6(input_ids)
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

        # 3) HDCM-Fusion: df/B burst-aware r2_sel..r8 + c3..c6 Sparse-Support PoE + 6-state Sticky HMM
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

        # 4) Single-occurrence phrase memory + OGRD-Phrase oracle disambiguation + BPE/lex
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
                if c.use_egclr:
                    safe, apo, lexicon = lex_bundle
                    x_np = input_ids.cpu().numpy()
                    ok = _br_np.zeros_like(x_np, dtype=bool)
                    ok[:, 2:] = ~(apo[x_np[:, :-2]] | apo[x_np[:, 1:-1]] | (x_np[:, :-2] <= 1) | (x_np[:, 1:-1] <= 1))
                    bpe_invalid = safe[input_ids] & torch.from_numpy(ok).to(input_ids.device)[:, :, None]
                    stops, row, col = lexicon.locations(x_np)
                    lex_seen = (
                        torch.from_numpy(stops).to(input_ids.device)[:, None]
                        & torch.from_numpy(~lexicon.more).to(input_ids.device)[None, :]
                    )
                    if len(row) > 0:
                        lex_seen[torch.from_numpy(row).to(input_ids.device), torch.from_numpy(col).to(input_ids.device)] = True
                    lex_seen = lex_seen.view_as(bpe_invalid)
            if dfa_ok is not None:
                lp_phr = lp_phr.masked_fill(~dfa_ok, -1e9)
                lp_phr = lp_phr - lp_phr.logsumexp(dim=-1, keepdim=True)
        else:
            lp_phr = lp_hdcm

        # 5) EG-CLR: Top-48 Competitive Logit Refiner with exact LSE conservation
        if c.use_egclr and self.eg_clr is not None:
            if bpe_invalid is None:
                bpe_invalid = torch.zeros_like(lp_phr, dtype=torch.bool)
                lex_seen = torch.zeros_like(lp_phr, dtype=torch.bool)
            morph_m = self._compose_morph_matrix()
            w_lm = self.head.weight + self.morph_to_head(morph_m)
            tok_mat = self.tokens.weight + self.morph_to_emb(morph_m)
            eg_bufs = {
                "eg_canon_id": self.eg_canon_id,
                "eg_pref3_id": self.eg_pref3_id,
                "eg_suf3_id": self.eg_suf3_id,
                "eg_byte_len": self.eg_byte_len,
                "eg_full_hash": self.eg_full_hash,
                "eg_pref_hashes": self.eg_pref_hashes,
            }
            lp_out = self.eg_clr.apply_full_vocab(
                lp_phr, lp_base_dfa, lp_v6, lp_hdcm, x_final, bpe_invalid, lex_seen, w_lm, tok_mat, morph_m, eg_bufs
            )
            if dfa_ok is not None:
                lp_out = lp_out.masked_fill(~dfa_ok, -1e9)
                lp_out = lp_out - lp_out.logsumexp(dim=-1, keepdim=True)
        else:
            lp_out = lp_phr

        loss = None
        if labels is not None:
            loss = F.nll_loss(lp_out[:, :-1].reshape(-1, lp_out.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp_out)


PicaroV7Config.register_for_auto_class()
PicaroV7ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''


def build_self_contained_v7_source(v6_modeling_path: Path, phrase_addon: str, v7_modules_path: Path) -> str:
    """Concatenate V6 modeling + phrase addon + V7 modules + PicaroV7ForCausalLM into one HF file."""
    base = v6_modeling_path.read_text(encoding="utf-8")
    mod_lines = v7_modules_path.read_text(encoding="utf-8").splitlines()
    # Strip top-level `from __future__ import annotations` from appended module section
    mod_clean = "\n".join(ln for ln in mod_lines if not ln.strip().startswith("from __future__ import"))
    return base + "\n" + phrase_addon + "\n\n# === Picaro V7 Post-Training Modules ===\n" + mod_clean + "\n" + V7_MODEL_CLASS_ADDON


def package_v7_ck100(
    v6_run_dir: Path,
    v7_post_dir: Path,
    v6_tables_dir: Path,
    hdcm_tables_dir: Path,
    phrase_dir: Path,
    out_ck_dir: Path,
    v6_modeling_path: Path,
    v7_modules_path: Path,
    phrase_addon: str,
    build_dfa_fn,
    build_eg_bufs_fn,
    override_flags: dict | None = None,
) -> dict:
    """Package `picaro-v7-2027` `ck_100` with full [0, 500k) zero-loss swapped tables into <=3 shards."""
    if out_ck_dir.exists():
        shutil.rmtree(out_ck_dir)
    out_ck_dir.mkdir(parents=True, exist_ok=True)

    ck_src = v6_run_dir / "ck_100"
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (ck_src / fn).is_file():
            shutil.copyfile(ck_src / fn, out_ck_dir / fn)

    bundle = torch.load(v7_post_dir / "v7_post_modules.pt", map_location="cpu", weights_only=True)
    flags = dict(
        use_hdcm=bool(bundle["use_hdcm"]),
        use_hdcm_hmm=bool(bundle["use_hdcm_hmm"]),
        use_ogrd_phrase=bool(bundle["use_ogrd"]),
        use_egclr=bool(bundle["use_egclr"]),
    )
    if override_flags:
        flags.update(override_flags)

    # Shard 1: base+MTS backbone + R.pt (r3..r7) + UTF-8 DFA + calibrated V7 post-training weights + eg_bufs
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
    if flags["use_egclr"]:
        eg_bufs = build_eg_bufs_fn(out_ck_dir / "tokenizer.json")
        for k, v in eg_bufs.items():
            sd1[k] = v.contiguous()
        for k, v in bundle["egclr_state"].items():
            sd1[f"eg_clr.{k}"] = v.contiguous()

    # Shard 2: full [0, 500k) single-occurrence phrase memory
    pinfo = json.loads((phrase_dir / "prefijo_500000.json").read_text(encoding="utf-8"))
    psf = phrase_dir / "prefijo_500000.safetensors"

    # Optional Shard 3: full [0, 500k) HDCM auxiliary tables (`hdcm_R.pt`)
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

    # Write self-contained modeling_picaro_v7.py & config.json
    src_code = build_self_contained_v7_source(v6_modeling_path, phrase_addon, v7_modules_path)
    (out_ck_dir / "modeling_picaro_v7.py").write_text(src_code, encoding="utf-8")
    cfg.update(
        {
            "model_type": "picaro_v7_2027",
            "architectures": ["PicaroV7ForCausalLM"],
            "br_records": int(pinfo["records"]),
            "br_edges": int(pinfo["edges"]),
            "br_prefix_rows": 500000,
            "use_hdcm": flags["use_hdcm"],
            "use_hdcm_hmm": flags["use_hdcm_hmm"],
            "hdcm_sizes": hdcm_sizes,
            "use_ogrd_phrase": flags["use_ogrd_phrase"],
            "use_egclr": flags["use_egclr"],
            "egclr_d_r": int(bundle.get("egclr_d_r", 64)),
            "auto_map": {
                "AutoConfig": "modeling_picaro_v7.PicaroV7Config",
                "AutoModelForCausalLM": "modeling_picaro_v7.PicaroV7ForCausalLM",
            },
        }
    )
    (out_ck_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {"flags": flags, "total_elements": total_elems, "total_bytes": total_bytes, "n_shards": n_shards}
