"""Trainer adapter for GolfoUltra (`--arch golfo_ultra`): the pg_trainer model interface around the self-contained
HF model in pg_trainer/golfo_ultra_hf/ (so the trained module and the exported remote code are the same file).

The model reads document boundaries from `<eos>` in the input ids itself; the trainer's seg/pos are only used to
build flex BlockMasks outside torch.compile (seg = cumsum(x == eos), the same convention).
"""
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from pg_trainer.golfo_ultra_hf.configuration_golfo_ultra import GolfoUltraConfig
from pg_trainer.golfo_ultra_hf.modeling_golfo_ultra import (GolfoUltraForCausalLM, build_lexical_maps,
                                                            build_morph_maps, build_suffix4_map)

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
HF_CODE_DIR = Path(__file__).resolve().parent / "golfo_ultra_hf"
HF_CODE_FILES = ("configuration_golfo_ultra.py", "modeling_golfo_ultra.py")
AUTO_MAP = {"AutoConfig": "configuration_golfo_ultra.GolfoUltraConfig",
            "AutoModelForCausalLM": "modeling_golfo_ultra.GolfoUltraForCausalLM"}
# 2D Linear weights that stay on AdamW (tiny gate / mixing matrices); routers have their own group.
SMALL_MATRICES = (".head_gate.", ".shared_gate.", "lex.gate.", "mixture.mix_gate.", "mixture.mix_stats.",
                  "rosa0_gate.", "rosa_mid_gate.", "out_lex_gate.", "bigram_gate.",
                  "delta.gate_proj.", "delta.write_proj.", "mixture.abstain_", "mixture.hyb_gate.")  # v7
ROUTER_WEIGHTS = (".moe.router.weight", ".moe.router_down.weight", ".moe.router_up.weight",
                  ".moe.router_k1.weight", ".moe.router_k2.weight")
# v8 legacy grouping of the v8 modules: gate matrices on AdamW (scalar), the document-routing projection with the
# routers, the MoS vocabulary matrix with the head, the document bag with the lookup tables
V8_SMALL_MATRICES = ("lex_mid_gate.", "mos_gate.")
# v8 optim_grouping_v8: only the attention projections and the shared expert (+ v6 latent projections) on Muon
V8_MUON_2D = re.compile(r"^layers\.\d+\.(attn\.(q|k|v|o)_proj|moe\.(shared_up|shared_down|latent_down|latent_up))"
                        r"\.weight$")
V8_GATE_PREFIXES = SMALL_MATRICES[:-2] + ("mixture.hyb_gate.", "ple_gate.", "mixture.copy_pos_proj.") + \
    V8_SMALL_MATRICES
V8_GATE_SCALARS = ("doc_trig_gate", "mid_lex.gate_bias", "mixture.hyb_bias", "mixture.ll_bias")


class GolfoUltraAdapter(nn.Module):
    is_moe = False
    hf_model_type = "golfo_ultra"
    hf_trust_remote_code = True

    def __init__(self, spec: dict, max_pos: int = 1000, tokenizer_json: Path = TOKENIZER):
        super().__init__()
        self.config = GolfoUltraConfig(**{**spec, "max_position_embeddings": max_pos})
        self.net = GolfoUltraForCausalLM(self.config)
        self.net.init_golfo_weights()
        if self.config.use_lexical_memory:
            suf4 = build_suffix4_map(str(tokenizer_json)) if self.net.lex.uses_suf4 else None  # v7 262k_10
            self.net.set_lexical_maps(*build_lexical_maps(str(tokenizer_json)), suf4_id=suf4)
        if self.config.use_morph_embed:
            self.net.set_morph_maps(*build_morph_maps(str(tokenizer_json), self.config.morph_max_ngrams,
                                                      self.config.morph_vocab_size))

    # ------------------------------------------------------------------ trainer interface
    def forward(self, x, y, seg=None, pos=None, masks=None, w=None, router_w=None):
        """v7 router_w [B, T]: per-token MoE balance weights (train config router_weight_*)."""
        r = self.net.training_terms(x, y, token_weights=w, attn_masks=masks, router_weights=router_w)
        out = {"main_sum": r["nll_sum"], "main_count": r["count"]}
        if r["aux"] is not None:
            out["extra_sum"] = r["aux"] * r["count"]
        if w is not None:
            out["main_raw"] = r["nll_raw"]
        if r["mix_sum"] is not None:
            out["mix_sum"] = r["mix_sum"]
        if "mix_sum_ext" in r:
            out["mix_sum_ext"] = r["mix_sum_ext"]
        if r.get("anchored"):  # v6 gen anchor: main_sum is the blended NLL, log the mixture NLL
            out["main_raw"] = r["nll_raw"]
        return out

    def logits(self, x):
        return self.net(x).logits.float()

    def make_attn_masks(self, seg, T, device):
        """Flex BlockMasks (CUDA training) built from seg outside torch.compile; None lets the model build dense
        SDPA masks itself."""
        if self.net.resolve_attn_impl(device) != "flex":
            return None
        assert seg is not None, "golfo_ultra needs doc_mask=True (seg = cumsum(x == eos))"
        return self.net.attention_masks(None, doc=seg, impl="flex")

    def param_groups_for_optim(self, v8: bool = False) -> dict:
        if v8:
            return self.param_groups_v8()
        linear = {id(m.weight) for m in self.net.modules() if isinstance(m, nn.Linear)}
        g = {k: [] for k in ("muon_2d", "experts", "lex", "embed", "lm_head", "router", "scalar", "bigram_logit",
                             "tok_router")}
        for name, p in self.net.named_parameters():
            if name == "bigram_logits.weight":  # v5: own AdamW group (bigram_logit_lr / betas / wd)
                g["bigram_logit"].append(p)
            elif name.endswith(".moe.tok_router.weight"):  # v6 token_hybrid: own AdamW group (tok_router_lr / wd)
                g["tok_router"].append(p)
            elif name in ("doc_trig_u.weight", "doc_route_emb.weight") or \
                    (name.startswith("engrams.") and ".tables." in name):
                g["lex"].append(p)  # v7.1 doc trigger rows and Engram tables: lookup tables (lex_lr, lex_wd)
            elif name.startswith("sym_value_tables."):  # v7.1 symmetric value tables: token lookups (embed_lr)
                g["embed"].append(p)
            elif name == "doc_trig_out.weight" and self.config.doc_trigger_mode == "direct_vocab":
                g["lm_head"].append(p)  # v7.1 [V, r] logit projection (the bottleneck mode [d, r] stays on Muon)
            elif name == "embed_tokens.weight":
                g["embed"].append(p)
            elif name in ("lm_head.weight", "lm_head_top.weight", "lm_head_tail_up.weight", "mos_b.weight"):
                g["lm_head"].append(p)
            elif name.startswith(("lex.tables.", "out_lex_tables.", "mid_lex.tables.")) or name == "morph_table.weight":
                g["lex"].append(p)
            elif name.endswith((".w_up", ".w_down")):
                g["experts"].append(p)
            elif name in ("lm_head_moe.w_head_in", "lm_head_moe.w_head_out"):
                g["lm_head"].append(p)
            elif name.endswith(ROUTER_WEIGHTS + (".moe.doc_route_proj.weight",)) or \
                    name == "lm_head_moe.head_router.weight":
                g["router"].append(p)
            elif id(p) in linear and p.ndim == 2 and not any(s in name for s in SMALL_MATRICES + V8_SMALL_MATRICES):
                g["muon_2d"].append(p)
            else:
                g["scalar"].append(p)
        for k in ("bigram_logit", "tok_router"):
            if not g[k]:
                del g[k]
        return g

    def param_groups_v8(self) -> dict:
        """v8 optim_grouping_v8: muon_2d holds only the attention q/k/v/o and shared-expert (+ latent) projections
        (V8_MUON_2D); every other Linear weight that is not a gate / router / head / table goes to aux_dense;
        gate matrices, their biases and gate scalars to gates; the symmetric value tables to sym_value; the
        splinekan7_w7 coefficients to spline; the rest as in the legacy grouping."""
        linear = {id(m.weight) for m in self.net.modules() if isinstance(m, nn.Linear)}
        g = {k: [] for k in ("muon_2d", "experts", "lex", "embed", "lm_head", "router", "scalar", "bigram_logit",
                             "tok_router", "aux_dense", "gates", "sym_value", "spline")}
        for name, p in self.net.named_parameters():
            if name == "bigram_logits.weight":
                g["bigram_logit"].append(p)
            elif name.endswith(".moe.tok_router.weight"):
                g["tok_router"].append(p)
            elif name in ("doc_trig_u.weight", "doc_route_emb.weight") or \
                    (name.startswith("engrams.") and ".tables." in name) or \
                    name.startswith(("lex.tables.", "out_lex_tables.", "mid_lex.tables.")) or \
                    name == "morph_table.weight":
                g["lex"].append(p)
            elif name.startswith("sym_value_tables."):
                g["sym_value"].append(p)
            elif name == "embed_tokens.weight":
                g["embed"].append(p)
            elif name in ("lm_head.weight", "lm_head_top.weight", "lm_head_tail_up.weight", "lm_head_moe.w_head_in",
                          "lm_head_moe.w_head_out"):
                g["lm_head"].append(p)
            elif name.endswith((".w_up", ".w_down")):
                g["experts"].append(p)
            elif name.endswith(ROUTER_WEIGHTS) or name == "lm_head_moe.head_router.weight":
                g["router"].append(p)
            elif name.endswith((".moe.spline_kan", ".moe.shared_spline_kan")):
                g["spline"].append(p)
            elif V8_MUON_2D.match(name):
                g["muon_2d"].append(p)
            elif name.startswith(V8_GATE_PREFIXES) or any(s in name for s in V8_GATE_PREFIXES if s[0] == ".") or \
                    name in V8_GATE_SCALARS:
                g["gates"].append(p)
            elif id(p) in linear and p.ndim == 2:
                g["aux_dense"].append(p)
            else:
                g["scalar"].append(p)
        bad = [n for n, p in self.net.named_parameters() if any(p is q for q in g["muon_2d"]) and
               not V8_MUON_2D.match(n)]
        assert not bad, f"optim_grouping_v8: auxiliary weights on Muon {bad}"
        for k in ("bigram_logit", "tok_router", "aux_dense", "gates", "sym_value", "spline"):
            if not g[k]:
                del g[k]
        return g

    def count_params(self) -> dict:
        from pg_trainer.flops_audit import parameter_counts
        n = parameter_counts(self.net)
        n["n_active"] = n["n_active_train"] = n["n_matmul_active"]
        return n

    def attn_flops_per_seq(self, T: int) -> int:
        from pg_trainer.flops_audit import attention_terms, training_attn_impl
        return attention_terms(self.config, T, training_attn_impl(self.config))["executed_per_seq"]

    def update_expert_biases(self, speed=None):
        return self.net.update_expert_biases(speed=speed)

    @torch.no_grad()
    def expert_token_scales(self) -> dict:
        """Train-config expert_token_scale: {id(param): scale [E]} for the w_up / w_down of every MoE layer, with
        scale = sqrt(n_e / mean_e n_e).clamp(0, 2) per layer (mean clamped to >= 1). n_e = the routed (token, expert)
        pairs of expert e in this optimizer step: the expert_load buffer, accumulated over the micro-batches under
        no_grad by the training forwards and zeroed by update_expert_biases right after the step; all-reduced over
        ranks so every rank applies the same update. Call between backward and optimizer.step(). v6: per layer (the
        layers may have different E)."""
        moes = self.net.moe_layers()
        # v7 weighted router balancing: expert_load holds weighted selections, the counts are in expert_load_unw
        loads = self.net.all_reduced_loads(moes, "expert_load_unw" if self.net.router_weighted else "expert_load")
        return {id(p): (ld / ld.mean().clamp_min(1.0)).sqrt().clamp(0.0, 2.0) for m, ld in zip(moes, loads)
                for p in (m.w_up, m.w_down)}

    def set_aux_enabled(self, enabled: bool):
        self.net.set_aux_enabled(enabled)

    def set_gen_anchor(self, lam: float):
        """v6 train-config gen anchor: the generator-NLL weight of this step (enable_gen_anchor on first use)."""
        self.net.enable_gen_anchor()
        self.net.gen_anchor_lam.fill_(lam)

    def set_dropout_rates(self, lex: float, whole_table: float, resid: float, routed: float):
        """v7 train-config dropout_schedule: this step's rates (enable_dynamic_dropout on first use)."""
        self.net.enable_dynamic_dropout()
        self.net.set_dropout_rates(lex, whole_table, resid, routed)

    def enable_router_weights(self):
        """v7 train-config router_weight_*: weighted MoE balance statistics."""
        self.net.enable_router_weights()

    def set_z_loss_scale(self, scale: float):
        """v7 train-config z_loss_cooldown_half: this step's z-loss multiplier (enable_z_loss_scale on first use)."""
        self.net.enable_z_loss_scale()
        self.net.z_loss_scale.fill_(scale)


def hf_config_dict(adapter: GolfoUltraAdapter, eval_max_pos: int) -> dict:
    c = adapter.config
    assert eval_max_pos == c.max_position_embeddings == 1000, "golfo_ultra trains and evaluates at 1,000 tokens"
    d = c.to_dict()
    for k in ("_name_or_path", "transformers_version", "torch_dtype", "dtype"):
        d.pop(k, None)
    d.update(model_type="golfo_ultra", architectures=["GolfoUltraForCausalLM"], auto_map=dict(AUTO_MAP),
             torch_dtype="float32", use_cache=False)
    return d


@torch.no_grad()
def export_golfo_ultra_hf(adapter: GolfoUltraAdapter, ckpt_dir, eval_max_pos: int) -> Path:
    """config.json (local auto_map), model.safetensors (fp32 params + persistent buffers), the two remote-code
    files, and the official tokenizer files."""
    from pg_trainer.export_hf import save_tokenizer
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(hf_config_dict(adapter, eval_max_pos), indent=2) + "\n")
    sd = {k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu().contiguous().clone()
          for k, v in adapter.net.state_dict().items()}
    save_file(sd, str(ckpt_dir / "model.safetensors"), metadata={"format": "pt"})
    for f in HF_CODE_FILES:
        shutil.copyfile(HF_CODE_DIR / f, ckpt_dir / f)
    save_tokenizer(ckpt_dir)
    for f in ckpt_dir.iterdir():
        if f.is_file():
            try:
                f.chmod(0o666)
            except OSError:
                pass
    return ckpt_dir
