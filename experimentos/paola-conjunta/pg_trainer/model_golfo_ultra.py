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
from pg_trainer.golfo_ultra_hf.modeling_golfo_ultra import (GolfoUltraForCausalLM, OutputMixture, build_lexical_maps,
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
        self.ng_gate, self.ng_net_w = None, 0.5  # [memoria conjunta] off unless enable_ng_joint
        self.phrase_gate = None  # [memoria de frases conjunta] off unless enable_ng_joint(phrase=True)

    def enable_ng_joint(self, net_w: float = 0.5, seed: int = 101, phrase: bool = False):
        """[memoria conjunta] The post-hoc n-gram gate (ConcordanceExact) trained with the network; with phrase also
        the post-hoc phrase gate (phrase_memory.Gate) on top of it. Created with their own seed so the global RNG
        (network init, dropout) is exactly as without them."""
        from pg_trainer.ng_joint import ConcordanceExact, PhraseGate
        c = self.config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.ng_gate = ConcordanceExact(c.hidden_size, c.num_mix_branches if self.net.mixture is not None else 0)
            if phrase:
                self.phrase_gate = PhraseGate()
        self.ng_gate.to(self.net.embed_tokens.weight.device)
        if self.phrase_gate is not None:
            self.phrase_gate.to(self.net.embed_tokens.weight.device)
        self.ng_net_w = float(net_w)

    def joint_gate_params(self) -> list:
        return [p for g in (self.ng_gate, self.phrase_gate) if g is not None for p in g.parameters()]

    # ------------------------------------------------------------------ trainer interface
    def forward(self, x, y, seg=None, pos=None, masks=None, w=None, router_w=None, ng=None):
        """v7 router_w [B, T]: per-token MoE balance weights (train config router_weight_*).
        [memoria conjunta] ng: train_lookup(...) of this micro-batch (pg_trainer/ng_joint.py)."""
        if ng is not None:
            r = self.joint_training_terms(x, y, w, masks, router_w, ng)
        else:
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
        if "ng_raw" in r:  # [memoria conjunta] main_raw stays the network NLL; ng_raw is the NLL with the memory
            out["main_raw"] = r["nll_raw"]
            out["ng_raw"] = r["ng_raw"]
            out["ng_use"] = r["ng_use"]
        return out

    def pieces_and_hidden(self, ids, attn_masks=None, router_w=None):
        """GolfoUltraForCausalLM.mixture_pieces(ids, attn_masks, router_w, return_zsrc=True) line by line, also
        returning the final hidden state hn the n-gram gate reads (the post-hoc package gets the same hn through its
        posthoc_hidden patch). test_ng_joint.py checks the equality with mixture_pieces."""
        net, c = self.net, self.net.config
        doc_state = net.doc_trigger_raw(ids) if c.use_doc_routing and c.use_doc_trigger else None
        res = net.hidden_and_aux(ids, attn_masks, return_mid=True, return_lex_idx=c.use_output_lex,
                                 router_w=router_w, doc_state=doc_state)
        hn, doc, aux, h_mid = res[:4]
        gen, head_aux, zsrc = net.generator_logits_and_aux(hn, res[4] if c.use_output_lex else None, ids,
                                                           doc_state, return_zsrc=True)
        if head_aux is not None:
            aux = head_aux if aux is None else aux + head_aux
        assert net.mixture is not None, "the joint memory reads the output mixture branch weights"
        canon = net.lex.canon_id[ids] if net.mixture.canon_suffix else None
        return net.mixture(hn, ids, doc, gen, canon, h_mid), gen, aux, zsrc, hn

    def joint_training_terms(self, input_ids, targets, token_weights, attn_masks, router_weights, ng) -> dict:
        """GolfoUltraForCausalLM.training_terms (mixture, no gen anchor) plus the joint n-gram memory:
        nll_sum = sum w * ((1 - a) * NLL_mix_memory + a * NLL_network); nll_raw stays the network NLL."""
        from pg_trainer.ng_joint import joint_mix_nll
        net = self.net
        assert not (net.gen_anchor_on and net.training), "gen anchor is not combined with the joint memory"
        pieces, gen, aux, zsrc, hn = self.pieces_and_hidden(input_ids, attn_masks, router_weights)
        valid = targets != -100
        nll = -OutputMixture.target_log_probs(pieces, input_ids, targets)
        vf = valid.float()
        if pieces.fused_logits is None:
            mix_sum = torch.stack([(pieces.w_gen * vf).sum(), (pieces.copy_w.sum(-1) * vf).sum(),
                                   (pieces.suf_w.sum(-1) * vf).sum()]).detach()
        else:
            mix_sum = torch.stack([(w * vf).sum() for w in net.mix_masses(pieces)]).detach()
        if pieces.ind_w is not None or pieces.cache_w is not None:
            zero = vf.new_zeros(())
            mix_ext = torch.stack([(pieces.ind_w * vf).sum() if pieces.ind_w is not None else zero,
                                   (pieces.cache_w * vf).sum() if pieces.cache_w is not None else zero])
        if net.config.z_loss_coef > 0 and net.training:
            lse = (gen if zsrc is None else zsrc).logsumexp(-1)
            z = net.config.z_loss_coef * (lse.square() * vf).sum() / vf.sum().clamp_min(1.0)
            if net.z_loss_scaled:
                z = z * net.z_loss_scale
            aux = z if aux is None else aux + z
        nll = nll * valid
        raw = nll.sum()
        if not isinstance(ng, dict):
            mix, use = joint_mix_nll(self.ng_gate, nll, hn, pieces.branch_w, ng, return_use=True)
        elif ng["ng"] is None:  # [memoria de frases conjunta] first tranche: no table, the mixture is the network;
            # the zero term keeps both gates in the graph (zero gradients, never None: the optimizer needs them)
            zero = sum(p.sum() for p in self.joint_gate_params()) * 0.0
            mix, use = nll + zero, torch.zeros_like(vf)
        else:  # [memoria de frases conjunta] full distribution, as GolfoUltraForCausalLM.frozen / stack at inference
            from pg_trainer.ng_joint import phrase_mix_nll
            lp = OutputMixture.log_probs(pieces, input_ids).float().log_softmax(-1)
            mix, use = phrase_mix_nll(self.ng_gate, self.phrase_gate, lp, hn, pieces.branch_w, ng, input_ids,
                                      targets)
        mix = mix * valid
        blend = (1.0 - self.ng_net_w) * mix + self.ng_net_w * nll
        weighted = blend.sum() if token_weights is None else (blend * token_weights).sum()
        out = {"nll_sum": weighted, "nll_raw": raw.detach(), "count": valid.sum(), "aux": aux, "mix_sum": mix_sum,
               "ng_raw": mix.sum().detach(), "ng_use": (use * vf).sum()}
        if pieces.ind_w is not None or pieces.cache_w is not None:
            out["mix_sum_ext"] = mix_ext.detach()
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
        if self.ng_gate is not None:  # [memoria conjunta]
            g["scalar"] += self.joint_gate_params()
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
        if self.ng_gate is not None:  # [memoria conjunta] gate matrices and biases: AdamW gates group
            g["gates"] += self.joint_gate_params()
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
    if adapter.ng_gate is not None:  # [memoria conjunta] gates["ng"] weights for pg_posthoc (ConcordanceExact)
        save_file({k: v.detach().float().cpu().contiguous().clone() for k, v in adapter.ng_gate.state_dict().items()},
                  str(ckpt_dir / "ng_joint.safetensors"), metadata={"format": "pt", "ng_net_w": str(adapter.ng_net_w)})
    if adapter.phrase_gate is not None:  # [memoria de frases conjunta] gates["phrase"] weights (phrase_memory.Gate)
        save_file({k: v.detach().float().cpu().contiguous().clone()
                   for k, v in adapter.phrase_gate.state_dict().items()},
                  str(ckpt_dir / "phrase_joint.safetensors"), metadata={"format": "pt"})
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
