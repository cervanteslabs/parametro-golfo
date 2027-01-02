"""Executed-FLOP audit for GolfoUltra runs (analytic count, cross-checked with torch FlopCounterMode).

Terms (D = training tokens, T = 1,000, steps = optimizer steps):
  1. N_matmul_active: every weight that is multiplied or convolved per token. Gathers (token embedding, lexical
     tables) are excluded. Included: LM head (+ bottleneck), Q/O (+ K/V on KV-producing layers), head gates,
     Canon-A/C taps, router, shared expert, top-k routed experts, lexical projection + gate, PLE down/gates/ups,
     pointer projection, mixture router; v2: the router of its router_type (d*E, d*r + r*E or d*(e1 + e2)) and
     the routed LM head (head router d*M + k * (r*d + V*r) for the k active head experts); v3: the ROSA gates
     (d each). use_multilayer_pointer splits the pointer projection without changing its size (3 * H * dp * d).
     v4: the pre-head lexical shortcut (out_lex_gate d * n + out_lex_proj n * e_out * (r or d)); the extra lexical
     tables and hashes, token lag, logit scale and z-loss are gathers / elementwise (no matmul).
     v5: the bigram gate (d, key "bigram_gate", present only with use_bigram_logits); the V x V bigram table is a
     gather, attention residuals and output_lex_preset add no matmul (output_lex_preset only resizes tables).
     use_dynamic_k is charged at the target k = num_experts_per_tok (its threshold tracks that mean k; the
     trainer logs the measured moe/actual_k_mean).
     v6: router, shared expert and routed experts are summed per layer (per_layer_num_experts / _top_k /
     _shared_intermediate); moe_latent_dim adds latent_down + latent_up (2 * d * d_lat per layer, key "moe_latent")
     and the router and routed experts read d_lat; token_hybrid charges its low-rank router (d_in * r + r * E_l,
     the token table is a gather); use_mid_lex adds key + proj (2 * n * e * d, key "mid_lex"); use_copy_pos_feats
     the 2 x n_branches feature projection (key "copy_pos_feats"); lm_head_freq_split makes the head
     d * split + d * tail_dim + tail_dim * (V - split).
     v7 (keys only when on): use_delta_readout the q / k / val / pred projections, o_proj, the output gate and the
     write gate (4 * d * D + D * d + d + d * H_d, key "delta_readout"); use_copy_abstain the abstain MLP
     (num_copy_abstain_inputs * hidden + hidden * n_branches, key "copy_abstain"); use_hybrid_copy_logit the hybrid
     gate (d * n_hybrid, key "hybrid_copy"). Final skips, dropouts, the long-suffix branch, 262k_10 tables and the
     router weights are gathers / elementwise.
     v7.1 (keys only when on): use_doc_trigger the output projection (r * (r or d) bottleneck / r * V direct_vocab,
     key "doc_trigger"); use_signed_engram k_proj + v_proj per site (2 * n * e * d, key "engram") and the conv-4
     taps (4 * d per site, key "engram_conv", charged like the Canon taps); use_sym_value_tables adds no matmul.
  2. model_matmul_flops = 6 * N_matmul_active * D.
     moe_padding_flops: rows the grouped-GEMM kernel executes beyond the top-k assignments. Its static buffer has
     M = ceil((N * k + E * A) / A) * A rows per layer and micro-batch of N tokens (A = moe_group_align, 16 by
     default), all computed.
     head_moe_padding_flops: the same for the routed LM head (M head experts, rows of r*d + V*r).
     morph_flops (use_morph_embed): the [V, morph_dim] x [morph_dim, d] projection runs once per micro-batch
     forward: 6 * V * morph_dim * d, plus 3 * V * max_ngrams * morph_dim for the n-gram mean pool.
  3. attn_executed_flops: 2 * (2 + P) * H_q * head_dim * (executed (q, k) pairs) per layer and sequence: the 2
     forward products (QK^T, PV) and P = attn_bwd_products backward products (train config, default 4: 12 * H_q *
     head_dim per pair; 7 = the conservative 9-product FlexAttention backward bound, which also adds the audit key
     total_executed_flops_9prod). Flex BlockMask: every non-empty BLOCK x BLOCK tile is executed in full, counted for
     the worst case of one document filling the window (documents only remove tiles). Dense SDPA: T^2 pairs.
     swa_tile_aligned executes the same tiles as the plain window (swa_window a multiple of BLOCK).
     The causal-triangle and full-square figures are reported too, and the flash-backward recompute of QK^T
     (+1/6) as information. moe_padding_flops is computed per optimizer step from the micro-batch layout.
  4. pointer_flops: the pointer scores are a dense [T, T] product per head, so the executed count is
     6 * H_p * d_p * T^2 * (D / T) (the causal-triangle formula is reported as information), plus an elementwise
     reserve of 64 * T * D for masks, suffix matching, softmaxes and scatters; v2 adds 64 * T * D for the
     canonical suffix branches, 16 * T * D for the document cache and 6 * k * V * D for the routed head's
     top-k logit combination; v3 adds 8 * rosa_max_order * T * D (ROSA), 32 * T * D (mid ROSA), 64 * T * D
     (extended suffix branch + concentration stats) and 12 * 7 * (k * h_e + h_shared) * L * D for the splinekan7
     activation (7 knots, routed + shared experts, fwd + bwd); v4 adds 8 * (K * (H - 1) + n * H) * e per token for
     the extra lexical sub-table rows and the output-lex rows (sum, rms_norm, gate, fwd + bwd), 12 * d (token
     lag), 3 * V (logit scale) and 8 * V (z-loss logsumexp, fwd + bwd); v5 adds 6 * V for the bigram logits (gather,
     gate scale, add; fwd + bwd) and sum_{l=1..L} (l + 1) * 4 * d * 3 for the attention residuals (rms_norm, query
     dot product and weighted sum over the l + 1 depth entries of layers 1..L-1 and of the final mix; fwd + bwd);
     v5.5 adds 4 FLOPs per dropped element (mask draw, compare, scale; backward scale) for lex_dropout (K * e gated
     rows, + K * e PLE rows, + n * e_out output-lex rows) and resid_dropout (2 * d per layer), and 2 * d per layer for
     routed_scaling_factor != 1 (fwd + bwd multiply); v6 adds 3 * E_l per layer for the token_hybrid table logits
     (gather, add, backward scatter-add), 8 * d_lat per layer for the latent RMSNorm, 8 * tail_dim for the
     frequency-split tail norm, 8 * n * H * e + 8 * d (+ 4 * n * e with lex_dropout) for the mid-depth readout rows and
     gate, 32 for the copy position features, 16 * T * n_branches + 4 * V for the log-linear evidence ([T, T] scatter,
     log1p and gating per branch, scatter into the logits; fwd + bwd) and (train config gen_anchor_coef > 0) 8 * V for
     the generator cross-entropy.
     v7 (v7_elementwise_per_token): 96 * T for the long-suffix branch (doubling passes, weights, normalisation),
     32 * T * n_nongen + 4 * V for the copy-abstain features, 16 * T * n_hybrid + 12 * V for the hybrid evidence and
     the materialised mixture, 32 * T * H_d + 48 * D + 16 * d for the delta-readout scores and norms, 12 * d per final
     skip term, 4 per element (+ 4 per table mask) for lex_whole_table_drop and 4 * d * L for routed_dropout;
     train-config: dropout_schedule charges every dynamic dropout site (lexical / PLE / output-lex / mid rows, table
     masks, attention + shared + routed outputs), router_weight_* 2 * (k_l + E_l) per layer for the weighted counts.
     v7.1 (v71_elementwise_per_token): 10 * T + 24 * r + 4 * out for the doc-trigger masks, scaling, normalisation,
     dropout and output add; per Engram site 32 * n + 24 * n * e + 32 * d (hashes, signs, rms rows, dropouts, key norm,
     gate, scale; fwd + bwd); 16 * kv_dim per symmetric value-table layer (rms, gate, add; fwd + bwd).
  4b. v7 delta_readout_tt_flops (use_delta_readout): the [T, T] score and readout products of the delta readout,
     12 * D * T^2 per sequence (2 forward + 4 backward products of 2 * D * T^2 each; full square).
  4c. v7.1 doc_trigger_tt_flops (use_doc_trigger): the [T, T] x [T, r] bag-of-tokens bmm, 4 * r * T^2 per sequence
     (forward + the backward to the token rows; the 0 / 1 mask needs no gradient; full square).
  5. optimizer_flops per step (v7: + ADEMAMIX_EXTRA_PER_PARAM per AdEMAMix parameter, key "ademamix"): Newton-Schulz 2 * ns * a^2 * (2b + a) per Muon matrix (a <= b; routed experts
     ns = 3 with muon_ns3, 2 with muon_ns2), 20 FLOPs per Muon
     parameter for momentum / normalisation / update, 12 per AdamW parameter, 2 per parameter for gradient
     clipping and 3 per parameter for each EMA; v5.5 expert_token_scale: 2 per routed-expert Muon parameter
     (per-expert update scale); v6 muon_gram_ns3: 2 * (2 a^2 b + 9 a^3) per expert matrix with b > 1.5 a (Gram-space
     Polar Express), else the standard 3 steps.
  6. total_executed_flops = model_matmul + moe_padding + head_moe_padding + morph + attn_executed + pointer
     + optimizer (+ v7 delta_readout_tt, + v7.1 doc_trigger_tt, + v8 doc_routing_tt).
  v8 (keys only when on): N_matmul keys "doc_routing" (r * E_l per layer), "lex_mid_inject" (d * K + K * e * d) and
     "mos_morph" (d * rank + rank * V + 2 d); morph_flops adds 6 * V * morph_dim * (r or d) for use_morph_to_head
     and one 3 * V * G * m mean pool per extra morph_pooled() call (morph_to_head, MoS with morph rows) plus the
     [V, *] weight sums; v8_elementwise_per_token charges splinekan7_w7 (9 terms x SPLINE_FLOPS_PER_KNOT per hidden
     unit), soft XSA, shared_gate_scale_2, the softmax router aux, lex_mid rows / gate / dropout, the MoS
     log-softmaxes and mixture, the logsigmoid calibration, the doc-routing norm / masks / logit adds and the doc
     trigger gate; doc_routing_tt_flops = 4 * r * T^2 per sequence for the own document bag (0 when it reuses the
     doc trigger state). Optimizer: muon_w7_mode charges MUON_W7_ELEMENTWISE_PER_PARAM per Muon parameter and
     orthogonalises q_proj as two [q_dim / 2, d] halves; optim_grouping_v8 charges the aux_dense / gates / sym_value
     / spline groups as AdamW (aux_dense also AdEMAMix); ema_include_router_bias 3 FLOPs per tracked buffer element.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from pg_trainer.golfo_ultra_hf import modeling_golfo_ultra as gu
from pg_trainer.golfo_ultra_hf.configuration_golfo_ultra import GolfoUltraConfig, product_key_factors

SEQ = 1000
HARD_CAP = 3.0e17
MUON_ELEMENTWISE_PER_PARAM = 20
ADAMW_PER_PARAM = 12
DROPOUT_FLOPS_PER_ELEMENT = 4
DEFAULT_ATTN_BWD_PRODUCTS = 4
ADEMAMIX_EXTRA_PER_PARAM = 6  # v7: slow-EMA update (3) + its weighted add to the momentum term (2) + 1 margin
MUON_W7_ELEMENTWISE_PER_PARAM = 34  # v8 NorMuonW7: cosine damping (6), momentum lerps / masks (7), raw-grad stats (3),
                                    # 3 norms (6), second-moment divide and rescale (2), cautious mask + update (10)


# ------------------------------------------------------------------------------------------ parameters
def router_params(c: GolfoUltraConfig, layer: int = 0) -> int:
    """Router weights of layer `layer` multiplied per token, by router_type (v6: that layer's E, input moe_in_dim;
    token_hybrid = its low-rank router, the token table is a gather)."""
    d, E = c.moe_in_dim, c.layer_num_experts(layer)
    if c.router_type in ("lowrank", "token_hybrid"):
        return d * c.router_rank + c.router_rank * E
    if c.router_type == "product_key":
        return d * sum(product_key_factors(E))
    return d * E


def head_expert_params(c: GolfoUltraConfig) -> int:
    """Weights of one routed LM-head expert (w_head_in + w_head_out)."""
    return c.lm_head_moe_rank * (c.hidden_size + c.vocab_size)


def matmul_active_breakdown(c: GolfoUltraConfig) -> dict:
    """Per-token multiplied/convolved parameters by component (analytic, from the config)."""
    d, V, L = c.hidden_size, c.vocab_size, c.num_hidden_layers
    r = c.lm_head_bottleneck_dim
    out = {"lm_head": (d * r + r * V) if r else d * V}
    sp, td = c.lm_head_freq_split, c.lm_head_tail_dim
    if sp:
        out["lm_head"] = d * sp + d * td + td * (V - sp)
    out["attn_q_o"] = L * 2 * d * c.q_dim
    out["attn_k_v"] = sum(2 * d * c.kv_dim for l in range(L) if c.produces_kv(l))
    out["head_gate"] = L * d * c.num_attention_heads if c.use_head_gate else 0
    out["canon"] = L * 2 * c.canon_kernel_size * d if c.use_canon else 0
    out["router"] = sum(router_params(c, l) for l in range(L))
    hs = [c.layer_shared_intermediate(l) for l in range(L)]
    out["shared_expert"] = sum(2 * d * h + (d if h and c.shared_expert_gated else 0) for h in hs)
    out["routed_experts_topk"] = sum(c.layer_top_k(l) for l in range(L)) * 2 * c.moe_in_dim * c.moe_intermediate_size
    if c.moe_latent_dim:
        out["moe_latent"] = L * 2 * d * c.moe_latent_dim
    K, e = c.lex_num_tables, c.lex_embed_dim
    out["lex_proj_gate"] = (K * e * d + d * K) if c.use_lexical_memory else 0
    out["ple"] = (K * e * c.ple_dim + (L - 1) * 2 * d * c.ple_dim) if c.ple_active else 0
    out["pointer_proj"] = d * 3 * c.pointer_heads * c.pointer_dim if c.use_output_mixture else 0
    out["mixture_router"] = (d + c.num_mix_stats) * c.num_mix_branches if c.use_output_mixture else 0
    M = c.lm_head_moe_experts
    out["lm_head_moe"] = (d * M + c.lm_head_moe_topk * head_expert_params(c)) if M else 0
    out["rosa_gates"] = d * (int(c.use_rosa) + int(c.use_rosa_mid))
    n_ol = c.output_lex_tables
    out["output_lex"] = (d * n_ol + n_ol * c.output_lex_dim * (r or d)) if c.use_output_lex else 0
    if c.use_bigram_logits:
        out["bigram_gate"] = d
    if c.use_mid_lex:
        out["mid_lex"] = 2 * c.mid_lex_tables * c.mid_lex_dim * d
    if c.use_copy_pos_feats:
        out["copy_pos_feats"] = 2 * c.num_mix_branches
    if c.use_delta_readout:  # v7
        dd = c.delta_readout_dim
        out["delta_readout"] = 4 * d * dd + dd * d + d + d * c.delta_readout_heads
    if c.use_output_mixture and c.use_copy_abstain:
        out["copy_abstain"] = c.num_copy_abstain_inputs * c.copy_abstain_hidden + \
            c.copy_abstain_hidden * c.num_mix_branches
    if c.use_output_mixture and c.use_hybrid_copy_logit:
        out["hybrid_copy"] = d * len(c.hybrid_branch_ids)
    if c.use_doc_trigger:  # v7.1
        out["doc_trigger"] = c.doc_trigger_rank * c.doc_trigger_out_dim
    if c.use_signed_engram:
        out["engram"] = c.num_engram_sites * 2 * c.engram_num_tables * c.engram_dim * d
        out["engram_conv"] = c.num_engram_sites * gu.ENGRAM_CONV_K * d
    if c.use_doc_routing:  # v8
        out["doc_routing"] = c.doc_routing_in_dim * sum(c.layer_num_experts(l) for l in range(L))
    if c.use_lex_mid_inject:
        out["lex_mid_inject"] = d * K + K * e * d
    if c.use_mos_morph:
        out["mos_morph"] = d * c.mos_rank + c.mos_rank * V + 2 * d
    out["total"] = sum(out.values())
    return out


def parameter_counts(model: torch.nn.Module) -> dict:
    """Exact counts from a (possibly meta-device) GolfoUltraForCausalLM."""
    c = model.config
    n = {"n_total": 0, "n_embed": 0, "n_lex_tables": 0, "n_routed_total": 0}
    for name, p in model.named_parameters():
        n["n_total"] += p.numel()
        if name == "embed_tokens.weight":
            n["n_embed"] += p.numel()
        elif name.startswith(("lex.tables.", "out_lex_tables.", "mid_lex.tables.")) or \
                (name.startswith("engrams.") and ".tables." in name):  # v7.1 Engram tables
            n["n_lex_tables"] += p.numel()
        elif name.endswith((".w_up", ".w_down")):
            n["n_routed_total"] += p.numel()
    keys = set(model.state_dict())
    n["n_persistent_buffers"] = sum(b.numel() for name, b in model.named_buffers() if name in keys)
    n["n_safetensors"] = n["n_total"] + n["n_persistent_buffers"]
    bd = matmul_active_breakdown(c)
    n["n_matmul_active"] = bd["total"]
    n["n_routed_active"] = sum((m.w_up.numel() + m.w_down.numel()) // m.n_experts * m.top_k
                               for m in model.moe_layers())
    return n


# ------------------------------------------------------------------------------------------- attention
def flex_executed_blocks(T: int, window: int, block: int, tile_aligned: bool = False) -> int:
    """Non-empty BLOCK x BLOCK tiles of the causal (+ sliding window) mask for one document of length T.
    tile_aligned (window a multiple of block): kv tiles i - window // block .. i of query tile i."""
    nb = -(-T // block)
    blocks = 0
    for i in range(nb):
        q_lo = i * block
        for j in range(i + 1):
            k_hi = min((j + 1) * block, T) - 1
            min_gap = max(q_lo - k_hi, 0)  # smallest q - k >= 0 inside the tile
            if not window or (j >= i - window // block if tile_aligned else min_gap < window):
                blocks += 1
    return blocks


def causal_pairs(T: int, window: int, tile: int = 0) -> int:
    if not window:
        return T * (T + 1) // 2
    if tile:  # swa_tile_aligned: keys from (t // tile - window // tile) * tile to t
        return sum(t + 1 - max(0, (t // tile - window // tile) * tile) for t in range(T))
    return sum(min(t + 1, window) for t in range(T))


def attention_terms(c: GolfoUltraConfig, T: int, impl: str, bwd_products: int = DEFAULT_ATTN_BWD_PRODUCTS) -> dict:
    """Per-sequence attention FLOPs (fwd + bwd) summed over layers, executed / causal / full square, at 2 forward and
    `bwd_products` backward products of 2 * H_q * head_dim FLOPs per (q, k) pair."""
    per_pair = 2 * (2 + bwd_products) * c.num_attention_heads * c.head_dim
    tile = c.block_size if c.swa_tile_aligned else 0
    res = {"impl": impl, "block_size": c.block_size, "layers": {}}
    executed = causal = 0
    for l in range(c.num_hidden_layers):
        w = 0 if c.is_global_layer(l) else c.swa_window
        if impl == "flex":
            pairs = flex_executed_blocks(T, w, c.block_size, bool(tile)) * c.block_size ** 2
        else:
            pairs = T * T
        kind = "global" if not w else (f"swa{w}_tile" if tile else f"swa{w}")
        entry = res["layers"].setdefault(kind, {"n_layers": 0, "executed_pairs": pairs,
                                                "causal_pairs": causal_pairs(T, w, tile)})
        entry["n_layers"] += 1
        executed += per_pair * pairs
        causal += per_pair * causal_pairs(T, w, tile)
    res["executed_per_seq"] = executed
    res["causal_per_seq"] = causal
    res["full_square_per_seq"] = per_pair * T * T * c.num_hidden_layers
    return res


# ------------------------------------------------------------------------------------------- optimizer
def newton_schulz_flops(shape, ns_steps: int) -> int:
    """2 * ns * a^2 * (2b + a) per matrix (a <= b); leading dims are independent matrices."""
    *lead, m, n = shape
    a, b = min(m, n), max(m, n)
    return math.prod(lead) * 2 * ns_steps * a * a * (2 * b + a)


def gram_newton_schulz_flops(shape, ns_steps: int = 3) -> int:
    """v6 Gram-space Polar Express (optim._gram_polar_express): 4 a^2 b + 2 a^3 (4 ns - 3) per matrix (a <= b) when
    b > GRAM_MIN_ASPECT * a (= 2 (2 a^2 b + 9 a^3) for 3 steps), else the standard iteration."""
    from pg_trainer.optim import use_gram_space
    if not use_gram_space(shape):
        return newton_schulz_flops(shape, ns_steps)
    *lead, m, n = shape
    a, b = min(m, n), max(m, n)
    return math.prod(lead) * (4 * a * a * b + 2 * a ** 3 * (4 * ns_steps - 3))


def optimizer_inventory(adapter, cfg) -> dict:
    """Muon matrices (shape, ns_steps) and AdamW parameter counts, from the trainer's optimizer grouping.
    v8: optim_grouping_v8 uses the v8 groups; muon_w7_mode lists every q_proj as its two orthogonalised halves."""
    from pg_trainer.optim import EXPERT_MUON_GRAM, EXPERT_MUON_NS_STEPS, model_param_groups, muon_w7_role
    v8 = getattr(cfg, "optim_grouping_v8", False)
    w7 = getattr(cfg, "muon_w7_mode", False)
    groups = model_param_groups(adapter, v8)
    names = {id(p): n for n, p in adapter.named_parameters()} if w7 else {}
    muon = []
    for p in groups["muon_2d"]:
        if w7 and muon_w7_role(names[id(p)]) == "q":  # split-Q: two [rows / 2, cols] orthogonalisations
            half = (p.shape[0] // 2, p.shape[1])
            muon += [(half, cfg.ns_steps), (half, cfg.ns_steps)]
        else:
            muon.append((tuple(p.shape), cfg.ns_steps))
    adamw = sum(p.numel() for k in ("embed", "lm_head", "router", "scalar", "lex", "bigram_logit", "tok_router",
                                    "aux_dense", "gates", "sym_value", "spline")
                for p in groups[k])
    n_ademamix = ademamix_param_count(adapter, groups, cfg)
    gram = []
    if cfg.expert_optimizer in EXPERT_MUON_GRAM:  # v6: listed apart, charged with gram_newton_schulz_flops
        gram = [tuple(p.shape) for p in groups["experts"]]
    elif cfg.expert_optimizer in EXPERT_MUON_NS_STEPS:
        muon += [(tuple(p.shape), EXPERT_MUON_NS_STEPS[cfg.expert_optimizer]) for p in groups["experts"]]
    else:
        adamw += sum(p.numel() for p in groups["experts"])
    inv = {"muon": muon, "n_adamw": adamw, "n_muon": sum(math.prod(s) for s, _ in muon) + sum(map(math.prod, gram)),
           "n_total": sum(p.numel() for p in adapter.parameters())}
    if gram:
        inv["muon_gram"] = gram
    if n_ademamix:  # v7
        inv["n_ademamix"] = n_ademamix
    if w7:  # v8 (keys only when on)
        inv["muon_w7"] = True
    if getattr(cfg, "ema_include_router_bias", False) and getattr(cfg, "ema_decay", 0.0) > 0:
        inv["n_ema_buffers"] = sum(b.numel() for n, b in adapter.named_buffers() if n.endswith("expert_bias"))
    return inv


def ademamix_param_count(adapter, groups: dict, cfg) -> int:
    """v7: parameters of the AdamW groups that take the AdEMAMix step (0 when ademamix_alpha == 0); 'scalar_norm' are
    the 1D '*norm*' weights that scalar_wd_to_one moves out of 'scalar'."""
    if getattr(cfg, "ademamix_alpha", 0.0) <= 0:
        return 0
    chosen = set(cfg.ademamix_groups)
    if getattr(cfg, "optim_grouping_v8", False):  # v8: aux_dense always joins AdEMAMix
        chosen.add("aux_dense")
    norm_ids = {id(p) for n, p in adapter.named_parameters() if p.ndim == 1 and "norm" in n} \
        if getattr(cfg, "scalar_wd_to_one", 0.0) > 0 else set()
    ids = {id(p) for k in ("embed", "lm_head", "router", "aux_dense") if k in chosen for p in groups[k]}
    if "scalar" in chosen:
        ids |= {id(p) for p in groups["scalar"] if id(p) not in norm_ids}
    if "scalar_norm" in chosen:
        ids |= {id(p) for p in groups["scalar"] if id(p) in norm_ids}
    return sum(p.numel() for p in adapter.parameters() if id(p) in ids)


def optimizer_terms(inv: dict, cfg) -> dict:
    ns = sum(newton_schulz_flops(s, it) for s, it in inv["muon"])
    gram = inv.get("muon_gram", [])
    if gram:  # v6 muon_gram_ns3 experts
        ns += sum(gram_newton_schulz_flops(s, 3) for s in gram)
    n_ema = (1 if cfg.ema_decay > 0 else 0) + (1 if cfg.tail_ema_start_frac > 0 else 0)
    per_step = {
        "newton_schulz": ns,
        "muon_elementwise": (MUON_W7_ELEMENTWISE_PER_PARAM if inv.get("muon_w7") else MUON_ELEMENTWISE_PER_PARAM)
        * inv["n_muon"],
        "adamw": ADAMW_PER_PARAM * inv["n_adamw"],
        "grad_clip": 2 * inv["n_total"] if cfg.grad_clip > 0 else 0,
        "ema": 3 * n_ema * inv["n_total"] + 3 * inv.get("n_ema_buffers", 0),
    }
    if inv.get("n_ademamix"):  # v7
        per_step["ademamix"] = ADEMAMIX_EXTRA_PER_PARAM * inv["n_ademamix"]
    if getattr(cfg, "expert_token_scale", False):  # the stacked routed experts are the only 3D Muon matrices
        per_step["expert_token_scale"] = 2 * (sum(math.prod(s) for s, _ in inv["muon"] if len(s) == 3)
                                              + sum(math.prod(s) for s in gram if len(s) == 3))
    per_step["total"] = sum(per_step.values())
    return per_step


# ------------------------------------------------------------------------------------------------ audit
def moe_padding_rows(c: GolfoUltraConfig, tokens: int, layer: int = 0) -> int:
    """Rows the grouped kernel computes beyond the N * k assignments in layer `layer`, for one forward of N tokens."""
    A, nk = c.moe_group_align, tokens * c.layer_top_k(layer)
    return -(-(nk + c.layer_num_experts(layer) * A) // A) * A - nk


def micro_chunks(cfg, world: int = 1) -> list:
    """Rows of each forward one rank runs per optimizer step: ceil(R / micro_rows) forwards over its
    R = global_batch_rows / world rows (the last one may be shorter)."""
    R, micro = cfg.global_batch_rows // world, max(cfg.micro_rows, 1)
    return [min(micro, R - i) for i in range(0, R, micro)]


def moe_padding_per_step(c: GolfoUltraConfig, cfg, world: int = 1) -> int:
    """FLOPs (fwd + bwd) of the MoE padding rows in one optimizer step, over all ranks."""
    rows = world * sum(moe_padding_rows(c, n * SEQ, l) for n in micro_chunks(cfg, world)
                       for l in range(c.num_hidden_layers))
    return 6 * 2 * c.moe_in_dim * c.moe_intermediate_size * rows


def head_moe_padding_rows(c: GolfoUltraConfig, tokens: int) -> int:
    """Padding rows of the routed LM head's grouped kernel for one forward of N tokens."""
    A, nk = c.moe_group_align, tokens * c.lm_head_moe_topk
    return -(-(nk + c.lm_head_moe_experts * A) // A) * A - nk


def head_moe_padding_per_step(c: GolfoUltraConfig, cfg, world: int = 1) -> int:
    if not c.lm_head_moe_experts:
        return 0
    rows = world * sum(head_moe_padding_rows(c, n * SEQ) for n in micro_chunks(cfg, world))
    return 6 * head_expert_params(c) * rows


def morph_flops_per_forward(c: GolfoUltraConfig) -> int:
    """Whole-vocabulary morph table: 6 V m d (projection, fwd + bwd) + 3 V G m (mean pool). v8 use_morph_to_head:
    + 6 V m (r or d) (head projection) + 3 V (r or d) (weight sum, fwd + bwd) + one more mean pool; use_mos_morph
    with the morph rows: + 3 V m (row sum) + one more mean pool."""
    if not c.use_morph_embed:
        return 0
    V, m = c.vocab_size, c.morph_dim
    pool = 3 * V * c.morph_max_ngrams * m
    n = 6 * V * m * c.hidden_size + pool
    if c.use_morph_to_head:
        hin = c.lm_head_bottleneck_dim or c.hidden_size
        n += 6 * V * m * hin + 3 * V * hin + pool
    if c.use_mos_morph:
        n += 3 * V * m + pool
    return n


def morph_head_mm_per_forward(c: GolfoUltraConfig) -> int:
    """mm FLOPs of the whole-vocabulary morph projections per forward + backward (FlopCounterMode cross-check)."""
    if not c.use_morph_embed:
        return 0
    n = 6 * c.vocab_size * c.morph_dim * c.hidden_size
    if c.use_morph_to_head:
        n += 6 * c.vocab_size * c.morph_dim * (c.lm_head_bottleneck_dim or c.hidden_size)
    return n


def morph_flops_per_step(c: GolfoUltraConfig, cfg, world: int = 1) -> int:
    return world * len(micro_chunks(cfg, world)) * morph_flops_per_forward(c)


def per_step_fixed_flops(c: GolfoUltraConfig, cfg, world: int = 1) -> int:
    """Per-optimizer-step model FLOPs that do not scale with tokens: grouped-kernel padding and morph table."""
    return moe_padding_per_step(c, cfg, world) + head_moe_padding_per_step(c, cfg, world) + \
        morph_flops_per_step(c, cfg, world)


def v2_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v2 mixture branches and the routed head's top-k logit combination."""
    T = SEQ
    mix = c.use_output_mixture
    return (64 * T if mix and c.use_canon_suffix else 0) + (16 * T if mix and c.use_doc_cache else 0) + \
        (6 * c.lm_head_moe_topk * c.vocab_size if c.lm_head_moe_experts else 0)


SPLINE_FLOPS_PER_KNOT = 12  # per hidden unit and knot: forward 5 (sub, relu, square, scale, add) + backward 7


def v3_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v3 options (no matmuls): ROSA match masks + argmax, extended suffix masks and
    stats, and the splinekan7 activation on the routed (target k) and shared expert hidden units."""
    T = SEQ
    mix = c.use_output_mixture
    n = (8 * c.rosa_max_order * T if c.use_rosa else 0) + (8 * 4 * T if c.use_rosa_mid else 0) + \
        (64 * T if mix and c.use_extended_suffix else 0)
    if c.ffn_act == "splinekan7":
        hidden = sum(c.layer_top_k(l) * c.moe_intermediate_size + c.layer_shared_intermediate(l)
                     for l in range(c.num_hidden_layers))
        n += SPLINE_FLOPS_PER_KNOT * len(gu.SPLINE_KNOTS) * hidden
    return n


def v4_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v4 options (no matmuls): extra lexical sub-table rows (lex_num_hashes > 1) and
    output-lex rows (sum, rms_norm, gating; fwd + bwd), token lag, logit scale and the z-loss logsumexp."""
    H, e = c.lex_num_hashes, c.lex_embed_dim
    n = 8 * c.lex_num_tables * (H - 1) * e if c.use_lexical_memory else 0
    n += 8 * c.output_lex_tables * H * c.output_lex_dim if c.use_output_lex else 0
    n += 12 * c.hidden_size if c.use_token_lag else 0
    n += 3 * c.vocab_size if c.use_logit_calib else 0
    n += 8 * c.vocab_size if c.z_loss_coef > 0 else 0
    return n


def v5_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v5 options (no matmuls): bigram logits (6 V: gather, gate scale and add, fwd + bwd)
    and the depth-wise attention residuals (4 d per depth entry, fwd + bwd x 3, over l + 1 entries for l = 1..L)."""
    n = 6 * c.vocab_size if c.use_bigram_logits else 0
    if c.use_attn_res:
        n += sum((i + 1) * 4 * c.hidden_size * 3 for i in range(1, c.num_hidden_layers + 1))
    return n


def v55_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v5.5 options (training only, no matmuls): dropout (DROPOUT_FLOPS_PER_ELEMENT per
    element) on the gated lexical rows, the PLE input rows and the gated output-lex rows (lex_dropout) and on the
    attention and MoE residual outputs (resid_dropout), and the routed_scaling_factor multiply (2 * d per layer)."""
    n = 0
    if c.lex_dropout > 0 and c.use_lexical_memory:
        rows = c.lex_num_tables * c.lex_embed_dim
        rows += c.lex_num_tables * c.lex_embed_dim if c.ple_active else 0
        rows += c.output_lex_tables * c.output_lex_dim if c.use_output_lex else 0
        n += DROPOUT_FLOPS_PER_ELEMENT * rows
    if c.resid_dropout > 0:
        n += DROPOUT_FLOPS_PER_ELEMENT * 2 * c.hidden_size * c.num_hidden_layers
    if c.routed_scaling_factor != 1.0:
        n += 2 * c.hidden_size * c.num_hidden_layers
    return n


def v6_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v6 model options (no matmuls): token_hybrid table logits (3 * E_l per layer), latent
    RMSNorm (8 * d_lat per layer), frequency-split tail norm (8 * tail_dim), mid-depth readout rows and gate
    (8 * n * H * e + 8 * d, + 4 * n * e dropout), copy position features (32) and log-linear evidence
    (16 * T per branch + 4 * V)."""
    L, T = c.num_hidden_layers, SEQ
    n = 3 * sum(c.layer_num_experts(l) for l in range(L)) if c.router_type == "token_hybrid" else 0
    n += 8 * c.moe_latent_dim * L
    n += 8 * c.lm_head_tail_dim if c.lm_head_freq_split else 0
    if c.use_mid_lex:
        rows = c.mid_lex_tables * c.mid_lex_dim
        n += 8 * rows * c.lex_num_hashes + 8 * c.hidden_size
        n += DROPOUT_FLOPS_PER_ELEMENT * rows if c.lex_dropout > 0 else 0
    if c.use_output_mixture:
        n += 32 if c.use_copy_pos_feats else 0
        n += 16 * T * (c.num_mix_branches - 1) + 4 * c.vocab_size if c.mixture_fusion == "log_linear" else 0
    return n


def v7_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v7 model options (no matmuls): long-suffix branch, copy-abstain features, hybrid
    evidence, delta-readout scores, final skips, whole-table and routed dropout."""
    T, d, L = SEQ, c.hidden_size, c.num_hidden_layers
    mix = c.use_output_mixture
    n = 96 * T if mix and c.use_long_suffix_16 else 0
    if mix and c.use_copy_abstain:
        n += 32 * T * (c.num_mix_branches - 1) + 4 * c.vocab_size
    if mix and c.use_hybrid_copy_logit:
        n += 16 * T * len(c.hybrid_branch_ids) + 12 * c.vocab_size
    if c.use_delta_readout:
        n += 32 * T * c.delta_readout_heads + 48 * c.delta_readout_dim + 16 * d
    if c.use_final_skips:
        n += 12 * d * (len(c.final_skip_layer_ids) + int(c.final_backout_layer_id is not None))
    if c.lex_whole_table_drop > 0 and c.use_lexical_memory:
        rows, masks = lex_dropout_sites(c)
        n += DROPOUT_FLOPS_PER_ELEMENT * (rows + masks)
    if c.routed_dropout > 0:
        n += DROPOUT_FLOPS_PER_ELEMENT * d * L
    return n


def v71_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v7.1 options (no matmuls): doc-trigger masks / scaling / dropout / output add, Engram
    hashes, signed rows, dropouts, gate and scale, symmetric value-table rms / gate / add (fwd + bwd)."""
    T, d = SEQ, c.hidden_size
    n = 0
    if c.use_doc_trigger:
        n += 10 * T + 24 * c.doc_trigger_rank + 4 * c.doc_trigger_out_dim
    if c.use_signed_engram:
        k, e = c.engram_num_tables, c.engram_dim
        n += c.num_engram_sites * (32 * k + 24 * k * e + 32 * d)
    if c.use_sym_value_tables:
        n += 16 * c.kv_dim * len(c.sym_value_layer_ids)
    return n


SPLINE_W7_TERMS = 9  # v8 splinekan7_w7: a z, b relu(z)^2, c relu(-z)^2 and 6 shifted squares


def v8_elementwise_per_token(c: GolfoUltraConfig) -> int:
    """Elementwise reserve of the v8 options (no matmuls, fwd + bwd): splinekan7_w7 on the routed (target k) and
    shared hidden units, soft XSA (4 q_dim per layer), shared_gate_scale_2 (2 per layer), the softmax router aux
    (8 E_l per layer), lex_mid rows / gate (8 K e + 8 d, + 4 K e dropout), MoS (32 V: two log-softmaxes, the gate and
    the log-sum-exp mixture), the logsigmoid calibration (11 V on top of the v4 3 V), doc routing (8 r norm + 3 E_l
    logit adds per layer, + 10 T masks for the own document bag) and the doc trigger gate (4 * out)."""
    T, d, L = SEQ, c.hidden_size, c.num_hidden_layers
    n = 0
    if c.ffn_act == "splinekan7_w7":
        hidden = sum(c.layer_top_k(l) * c.moe_intermediate_size + c.layer_shared_intermediate(l) for l in range(L))
        n += SPLINE_FLOPS_PER_KNOT * SPLINE_W7_TERMS * hidden
    if c.use_xsa and c.use_soft_xsa:
        n += 4 * c.q_dim * L
    if c.shared_gate_scale_2:
        n += 2 * L
    if c.router_aux_softmax:
        n += 8 * sum(c.layer_num_experts(l) for l in range(L))
    if c.use_lex_mid_inject:
        rows = c.lex_num_tables * c.lex_embed_dim
        n += 8 * rows + 8 * d + (DROPOUT_FLOPS_PER_ELEMENT * rows if c.lex_dropout > 0 else 0)
    if c.use_mos_morph:
        n += 32 * c.vocab_size
    if c.use_logit_calib and c.logit_calib_mode == "logsigmoid":
        n += 11 * c.vocab_size
    if c.use_doc_routing:
        n += 8 * c.doc_routing_in_dim + 3 * sum(c.layer_num_experts(l) for l in range(L))
        n += 10 * T if c.doc_routing_own_state else 0
    if c.use_doc_trig_gate:
        n += 4 * c.doc_trigger_out_dim
    return n


def lex_dropout_sites(c: GolfoUltraConfig) -> tuple:
    """(row elements, table masks) per token of every lexical row a whole-table mask multiplies: the lexical, output-lex
    and mid-depth table rows."""
    if not c.use_lexical_memory:
        return 0, 0
    rows, masks = c.lex_num_tables * c.lex_embed_dim, c.lex_num_tables
    if c.use_output_lex:
        rows, masks = rows + c.output_lex_tables * c.output_lex_dim, masks + c.output_lex_tables
    if c.use_mid_lex:
        rows, masks = rows + c.mid_lex_tables * c.mid_lex_dim, masks + c.mid_lex_tables
    return rows, masks


def train_elementwise_per_token(c: GolfoUltraConfig, cfg) -> int:
    """Train-config elementwise terms: v6 gen_anchor_coef > 0 (with the mixture) adds the generator cross-entropy
    (8 * V: logsumexp and softmax gradient). v7: dropout_schedule charges every dynamic dropout site (the lexical,
    PLE, output-lex and mid-depth rows twice (whole-table mask + element mask), the table masks and the attention,
    shared and routed outputs: 3 * d * L); router_weight_* the weighted counts and aux (2 * (k_l + E_l) per layer)."""
    n = 8 * c.vocab_size if getattr(cfg, "gen_anchor_coef", 0.0) > 0 and c.use_output_mixture else 0
    if getattr(cfg, "dropout_schedule", None):
        rows, masks = lex_dropout_sites(c)
        rows += c.lex_num_tables * c.lex_embed_dim if c.use_lexical_memory and c.ple_active else 0
        n += DROPOUT_FLOPS_PER_ELEMENT * (2 * rows + masks + 3 * c.hidden_size * c.num_hidden_layers)
    if getattr(cfg, "router_weight_alpha", 0.0) != 0.0 or getattr(cfg, "router_weight_beta", 0.0) != 0.0 or \
            getattr(cfg, "router_weight_wiki", 1.0) != 1.0:
        n += 2 * sum(c.layer_top_k(l) + c.layer_num_experts(l) for l in range(c.num_hidden_layers))
    return n


def delta_readout_tt_per_seq(c: GolfoUltraConfig, T: int = SEQ) -> int:
    """v7 delta readout [T, T] products per sequence (fwd + bwd, full square): 12 * D * T^2."""
    return 12 * c.delta_readout_dim * T * T if c.use_delta_readout else 0


def doc_trigger_tt_per_seq(c: GolfoUltraConfig, T: int = SEQ) -> int:
    """v7.1 doc trigger [T, T] x [T, r] bmm per sequence: forward + backward to the token rows, 4 * r * T^2."""
    return 4 * c.doc_trigger_rank * T * T if c.use_doc_trigger else 0


def doc_routing_tt_per_seq(c: GolfoUltraConfig, T: int = SEQ) -> int:
    """v8 own document bag (use_doc_routing without the doc trigger): [T, T] x [T, r] bmm, fwd + bwd, 4 * r * T^2."""
    return 4 * c.doc_routing_rank * T * T if c.doc_routing_own_state else 0


def per_token_terms(c: GolfoUltraConfig, attn_impl: str, bwd_products: int = DEFAULT_ATTN_BWD_PRODUCTS) -> dict:
    T = SEQ
    bd = matmul_active_breakdown(c)
    attn = attention_terms(c, T, attn_impl, bwd_products)
    terms = {
        "model_matmul": 6 * bd["total"],
        "attn_executed": attn["executed_per_seq"] / T,
        "pointer": (6 * c.pointer_heads * c.pointer_dim * T + 64 * T) if c.use_output_mixture else 64 * T,
    }
    extra = v2_elementwise_per_token(c)
    if extra:
        terms["v2_elementwise"] = extra
    extra3 = v3_elementwise_per_token(c)
    if extra3:
        terms["v3_elementwise"] = extra3
    extra4 = v4_elementwise_per_token(c)
    if extra4:
        terms["v4_elementwise"] = extra4
    extra5 = v5_elementwise_per_token(c)
    if extra5:
        terms["v5_elementwise"] = extra5
    extra55 = v55_elementwise_per_token(c)
    if extra55:
        terms["v55_elementwise"] = extra55
    extra6 = v6_elementwise_per_token(c)
    if extra6:
        terms["v6_elementwise"] = extra6
    extra7 = v7_elementwise_per_token(c)  # v7 keys only when on
    if extra7:
        terms["v7_elementwise"] = extra7
    if c.use_delta_readout:
        terms["delta_readout_tt"] = delta_readout_tt_per_seq(c, T) / T
    extra71 = v71_elementwise_per_token(c)  # v7.1 keys only when on
    if extra71:
        terms["v71_elementwise"] = extra71
    if c.use_doc_trigger:
        terms["doc_trigger_tt"] = doc_trigger_tt_per_seq(c, T) / T
    extra8 = v8_elementwise_per_token(c)  # v8 keys only when on
    if extra8:
        terms["v8_elementwise"] = extra8
    if c.doc_routing_own_state:
        terms["doc_routing_tt"] = doc_routing_tt_per_seq(c, T) / T
    terms["total"] = sum(terms.values())
    return {"terms": terms, "breakdown": bd, "attention": attn}


def ng_joint_per_token(c: GolfoUltraConfig, cfg) -> int:
    """[memoria conjunta] FLOPs per training token of the joint n-gram gate (ConcordanceExact: d -> 32, then
    32 + branches + 26 -> 64 -> 6), forward plus backward (6 per weight), and a reserve for the pointwise work
    (RMSNorm, SiLU, masked softmax, the mixture at the target, its backward, the 26 count features). The integer
    table builds and lookups add no FLOPs (same rule as pg_posthoc)."""
    if not getattr(cfg, "ng_joint", False):
        return 0
    d, br = c.hidden_size, c.num_mix_branches if c.use_output_mixture else 0
    weights = d * 32 + (32 + br + 26) * 64 + 64 + 64 * 6 + 6
    flops = 6 * weights + 3 * (8 * d + 1024)
    if getattr(cfg, "ng_joint_phrase", False):
        # [memoria de frases conjunta] the phrase gate (16 -> 24 -> 3, forward + backward), the two causal [T, T]
        # products of phrase_pack (history, surprise; forward only, on detached inputs), a second n-gram gate
        # forward for the logged memory mass, and the same pointwise reserve
        flops += 6 * (16 * 24 + 24 + 24 * 3 + 3) + 2 * 2 * cfg.seq_len + 2 * weights + 3 * (8 * d + 1024)
    return flops


def audit(c: GolfoUltraConfig, cfg, inv: dict, steps: int, attn_impl: str = "flex", world: int = 1) -> dict:
    """Full executed-FLOP audit for `steps` optimizer steps of global_batch_rows x 1,000 tokens."""
    T = SEQ
    D = steps * cfg.global_batch_rows * T
    seqs = D // T
    bwd = getattr(cfg, "attn_bwd_products", DEFAULT_ATTN_BWD_PRODUCTS)
    pt = per_token_terms(c, attn_impl, bwd)
    opt = optimizer_terms(inv, cfg)
    attn = pt["attention"]
    H, dp = c.pointer_heads, c.pointer_dim
    mix = c.use_output_mixture
    res = {
        "steps": steps, "global_batch_rows": cfg.global_batch_rows, "micro_rows": cfg.micro_rows, "seq_len": T,
        "tokens": D, "rows": steps * cfg.global_batch_rows,
        "N_matmul_active": pt["breakdown"]["total"], "N_matmul_breakdown": pt["breakdown"],
        "model_matmul_flops": 6 * pt["breakdown"]["total"] * D,
        "moe_padding_flops": moe_padding_per_step(c, cfg, world) * steps,
        "head_moe_padding_flops": head_moe_padding_per_step(c, cfg, world) * steps,
        "morph_flops": morph_flops_per_step(c, cfg, world) * steps,
        "world_size": world,
        "attn_executed_flops": attn["executed_per_seq"] * seqs,
        "attn_causal_flops": attn["causal_per_seq"] * seqs,
        "attn_full_square_flops": attn["full_square_per_seq"] * seqs,
        "attn_executed_with_bwd_recompute_info": attn["executed_per_seq"] * seqs * 7 // 6,
        "attention": attn,
        "pointer_matmul_flops": 6 * H * dp * T * T * seqs if mix else 0,
        "pointer_flops_causal_formula_info": 6 * H * dp * (T * (T + 1) // 2) * seqs if mix else 0,
        "elementwise_reserve_flops": (64 * T + v2_elementwise_per_token(c) + v3_elementwise_per_token(c)
                                      + v4_elementwise_per_token(c) + v5_elementwise_per_token(c)
                                      + v55_elementwise_per_token(c) + v6_elementwise_per_token(c)
                                      + v7_elementwise_per_token(c) + v71_elementwise_per_token(c)
                                      + v8_elementwise_per_token(c) + train_elementwise_per_token(c, cfg)) * D,
        "optimizer_per_step": opt,
        "optimizer_flops": opt["total"] * steps,
        "expert_optimizer": cfg.expert_optimizer,
    }
    res["pointer_flops"] = res["pointer_matmul_flops"] + res["elementwise_reserve_flops"]
    res["total_executed_flops"] = (res["model_matmul_flops"] + res["moe_padding_flops"]
                                   + res["head_moe_padding_flops"] + res["morph_flops"] + res["attn_executed_flops"]
                                   + res["pointer_flops"] + res["optimizer_flops"])
    if c.use_delta_readout:  # v7 (key only when on)
        res["delta_readout_tt_flops"] = delta_readout_tt_per_seq(c, T) * seqs
        res["total_executed_flops"] += res["delta_readout_tt_flops"]
    if c.use_doc_trigger:  # v7.1 (key only when on)
        res["doc_trigger_tt_flops"] = doc_trigger_tt_per_seq(c, T) * seqs
        res["total_executed_flops"] += res["doc_trigger_tt_flops"]
    if c.doc_routing_own_state:  # v8 (key only when on)
        res["doc_routing_tt_flops"] = doc_routing_tt_per_seq(c, T) * seqs
        res["total_executed_flops"] += res["doc_routing_tt_flops"]
    if getattr(cfg, "ng_joint", False):  # [memoria conjunta] (key only when on)
        res["ng_joint_flops"] = ng_joint_per_token(c, cfg) * D
        res["total_executed_flops"] += res["ng_joint_flops"]
    res["flops_6nd"] = res["model_matmul_flops"]
    if bwd != DEFAULT_ATTN_BWD_PRODUCTS:  # v5.5: keys only when the backward charge is not the default
        res["attn_bwd_products"] = bwd
        attn9 = attention_terms(c, T, attn_impl, 7)["executed_per_seq"] * seqs
        res["total_executed_flops_9prod"] = res["total_executed_flops"] - res["attn_executed_flops"] + attn9
    distinct = getattr(cfg, "max_distinct_rows", 0)
    if distinct > 0:  # v5.5 multi-epoch: rows beyond the first max_distinct_rows are repeats
        res["filas_distintas"] = min(res["rows"], distinct)
        res["filas_repetidas"] = max(0, res["rows"] - distinct)
    return res


def plan_steps(c: GolfoUltraConfig, cfg, inv: dict, target: float, max_rows: int, attn_impl: str = "flex",
               world: int = 1) -> int:
    """Largest step count with total_executed_flops <= target and rows <= max_rows."""
    bwd = getattr(cfg, "attn_bwd_products", DEFAULT_ATTN_BWD_PRODUCTS)
    per_tok = per_token_terms(c, attn_impl, bwd)["terms"]["total"] + train_elementwise_per_token(c, cfg) \
        + ng_joint_per_token(c, cfg)
    per_step = (per_tok * cfg.global_batch_rows * SEQ + per_step_fixed_flops(c, cfg, world)
                + optimizer_terms(inv, cfg)["total"])
    steps = min(int(target // per_step), max_rows // cfg.global_batch_rows)
    while steps > 0 and audit(c, cfg, inv, steps, attn_impl, world)["total_executed_flops"] > target:
        steps -= 1  # guards float rounding in per_step
    return steps


def training_attn_impl(c: GolfoUltraConfig) -> str:
    """Kernel used by training: flex BlockMask on CUDA unless the config forces dense SDPA."""
    return "sdpa" if c.attn_impl == "sdpa" else "flex"


# -------------------------------------------------------------------------------- FlopCounterMode check
def flop_counter_crosscheck(net, T: int = SEQ, seed: int = 0) -> dict:
    """One B=1, T-token forward + backward of the training loss under FlopCounterMode, with dense MATH SDPA and the
    unpadded expert loop. Compares mm/addmm with 6 * N_matmul_active * T (minus the elementwise Canon taps and
    the weight-only backward of the mixture-stats projection, plus the per-forward morph projection) and bmm with
    full-square attention + pointer. use_dynamic_k layers are charged for the (token, expert) pairs they actually
    routed in this forward instead of T * num_experts_per_tok (dynamic_k_pairs)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    c = net.config
    dev = next(net.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(2, c.vocab_size, (1, T), generator=g).to(dev)
    ids[0, T // 2] = c.eos_token_id
    tgt = torch.roll(ids, -1, dims=1)
    tgt[0, -1] = -100
    moes = net.routed_modules()
    saved = [(m.impl, getattr(m, "loop_align", gu.GROUP_ALIGN)) for m in moes]
    saved_attn, was_training = c.attn_impl, net.training
    try:
        for m in moes:
            m.impl, m.loop_align = "loop", 1
        c.attn_impl = "sdpa"
        net.train()
        net.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
            r = net.training_terms(ids, tgt)
            loss = r["nll_sum"] / r["count"] + (r["aux"] if r["aux"] is not None else 0.0)
            loss.backward()
        counts = fc.get_flop_counts()["Global"]
        dyn_pairs = [int(m.actual_k_sum.item()) for m in net.moe_layers() if m.dynamic_k]
    finally:
        for m, (impl, align) in zip(moes, saved):
            m.impl, m.loop_align = impl, align
            (m.head_expert_load if isinstance(m, gu.HeadMoE) else m.expert_load).zero_()
            if getattr(m, "dynamic_k", False):
                m.actual_k_sum.zero_()
                m.actual_k_tokens.zero_()
        c.attn_impl = saved_attn
        net.zero_grad(set_to_none=True)
        net.train(was_training)
    by_op = {str(k): int(v) for k, v in counts.items()}
    mm = sum(v for k, v in by_op.items() if k in ("aten.mm", "aten.addmm"))
    bmm = sum(v for k, v in by_op.items() if k in ("aten.bmm", "aten.baddbmm"))
    bd = matmul_active_breakdown(c)
    mix_stats_w = c.num_mix_stats * c.num_mix_branches if c.use_output_mixture else 0
    mix_stats_w += bd.get("copy_pos_feats", 0)  # v6: its inputs need no gradient either
    morph_mm = morph_head_mm_per_forward(c)  # v8: + the morph-to-head projection
    taps = bd["canon"] + bd.get("engram_conv", 0)  # v7.1: the Engram conv taps are elementwise too
    analytic_mm = 6 * (bd["total"] - taps) * T - 2 * mix_stats_w * T + morph_mm
    dyn_k = [m.top_k for m in net.moe_layers() if m.dynamic_k]
    dyn_delta = 6 * 2 * c.moe_in_dim * c.moe_intermediate_size * (sum(dyn_pairs) - T * sum(dyn_k))
    analytic_mm += dyn_delta
    attn_full = 12 * c.num_attention_heads * c.head_dim * T * T * c.num_hidden_layers
    ptr = 6 * c.pointer_heads * c.pointer_dim * T * T if c.use_output_mixture else 0
    ptr += delta_readout_tt_per_seq(c, T)  # v7 delta readout [T, T] products (0 when off)
    ptr += doc_trigger_tt_per_seq(c, T)  # v7.1 doc trigger [T, T] x [T, r] bmm (0 when off)
    ptr += doc_routing_tt_per_seq(c, T)  # v8 own document bag (0 when off or shared with the doc trigger)
    return {
        "T": T, "by_op": by_op, "counted_mm_addmm": mm, "analytic_mm": analytic_mm,
        "mm_rel_err": abs(mm - analytic_mm) / analytic_mm,
        "counted_bmm": bmm, "analytic_bmm_attn_full_plus_pointer": attn_full + ptr,
        "bmm_rel_err": abs(bmm - attn_full - ptr) / max(attn_full + ptr, 1),
        "canon_elementwise_excluded": 6 * taps * T, "morph_mm_per_forward": morph_mm,
        "dynamic_k_pairs": dyn_pairs, "dynamic_k_delta_mm": dyn_delta,
    }


# ---------------------------------------------------------------------------------------------- report
def table_row(name: str, a: dict, budget: float = HARD_CAP) -> str:
    def e(x):
        return f"{x:.3e}"
    return (f"| {name} | {a['N_matmul_active'] / 1e6:.2f}M | {a['tokens'] / 1e9:.3f}B | {a['steps']} | "
            f"{e(a['model_matmul_flops'])} | {e(a['moe_padding_flops'])} | {e(a['attn_executed_flops'])} "
            f"({e(a['attn_causal_flops'])} / {e(a['attn_full_square_flops'])}) | {e(a['pointer_flops'])} | "
            f"{e(a['optimizer_flops'])} | {e(a['total_executed_flops'])} | {100 * a['total_executed_flops'] / budget:.2f}% |")


TABLE_HEADER = ("| config | N_matmul | tokens | steps | 6·N·D | MoE pad | attention executed (causal / square) | "
                "pointer+reserve | optimizer | total executed | of 3e17 |\n|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")


def _cli():
    """python -m pg_trainer.flops_audit --config configs/X.json [--tokens 1.95e9]: audit on the meta device."""
    from pg_trainer.train import parse_config, build_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokens", type=float, default=0.0, help="audit a fixed token count instead of the plan")
    args, rest = ap.parse_known_args()
    cfg = parse_config(["--config", args.config] + rest)
    with torch.device("meta"):
        model = build_model(cfg)
    c = model.config
    inv = optimizer_inventory(model, cfg)
    if args.tokens:
        steps = int(args.tokens // (cfg.global_batch_rows * SEQ))
    else:
        steps = plan_steps(c, cfg, inv, cfg.flop_target or 0.99 * (cfg.flop_budget or HARD_CAP),
                           cfg.max_rows or 2_000_000, training_attn_impl(c))
    a = audit(c, cfg, inv, steps, training_attn_impl(c))
    print(json.dumps({k: v for k, v in a.items() if k not in ("attention",)}, indent=1))
    print(TABLE_HEADER)
    print(table_row(Path(args.config).stem, a))


if __name__ == "__main__":
    _cli()
