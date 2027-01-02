"""Conservative integer FLOP & parameter auditor for DPC-KAN-Picaro.

Combines:
- Exact dense matmul FLOPs (2 * params_matmul fwd, 6 * params_matmul fwd+bwd)
- Causal attention FLOPs (2 * T * d fwd per attention layer, matching PR #81/#82/#88)
- Full DPCNet v3 non-matmul reserves (Conv4 + WY R=2 + full PKM centroids + Axis scan reserve, PR #88)
- Full ROSA CausalTrigramReader reserve (3*(8*d+64) + 64*W, PR #88)
- SplineKAN 7-knot reserve (56 ops/channel fwd, PR #89) + CanonConv + XSA/Gated/Norms/Copy pointer/Suffix
- NorMuon V4 Newton-Schulz + scalar + EMA + AdamW + clip + lexical index ops.
"""
from __future__ import annotations

import json

import torch

from .configuration_dpc_kan_picaro import DPCKanPicaroConfig
from .modeling_dpc_kan_picaro import DPCKanPicaroForCausalLM
from .optim_dpc_kan_picaro import FusedOptim

LIMIT_MINIGOLFO = 300_000_000_000_000_000
T = 1000
MAX_ROWS = 500_000
CUTS = (10, 25, 50, 75, 100)


def audit_config(
    cfg: DPCKanPicaroConfig,
    batch: int = 32,
    max_rows: int = MAX_ROWS,
    limit: int = LIMIT_MINIGOLFO,
    ns_iters: int = 5,
    net: DPCKanPicaroForCausalLM | None = None,
    opt: FusedOptim | None = None,
) -> dict:
    if net is None:
        net = DPCKanPicaroForCausalLM(cfg)
    if opt is None:
        opt = FusedOptim(net, batch=batch, ns_iters=ns_iters)

    n_total = sum(p.numel() for p in net.parameters())
    # Sparse lookup rows not touched per token (for transparency alongside full n_total)
    sparse_inactive = (cfg.vocab_size - 1) * cfg.hidden_size
    if cfg.dual_bigrams:
        half_pd = cfg.pair_dim // 2
        sparse_inactive += (cfg.dual_pair_p1 - 1) * half_pd + (cfg.dual_pair_p2 - 1) * (cfg.pair_dim - half_pd)
    if cfg.trigrams > 0:
        sparse_inactive += (cfg.trigrams - 1) * cfg.trigram_dim
    n_active_sparse = n_total - sparse_inactive

    d = cfg.hidden_size
    m = cfg.intermediate_size
    l = cfg.num_hidden_layers
    v = cfg.vocab_size
    n_dpc = len(cfg.dpc_layers)
    n_attn = l - n_dpc
    n_tri = len(cfg.trigram_layers)
    h_a = cfg.dpc_heads
    p = cfg.head_dim
    w_dpc = 5 * h_a * p
    axis_w = cfg.dpc_axis_width
    kv_dim = cfg.num_kv_heads * cfg.head_dim

    # Exact linear matmul parameter count executed per token
    p_matmul = (
        v * d  # lm_head
        + (cfg.pair_dim * d + 2 * d if cfg.dual_bigrams else 0)
        + (cfg.trigram_dim * d + d if cfg.trigrams > 0 else 0)
        + (3 * cfg.pointer_heads * cfg.pointer * d)  # pointer proj
        + (cfg.pointer_heads * d if cfg.pointer_heads > 1 else 0)  # pointer router
        + ((3 if cfg.suffix_branch else 1) * d)  # output mixture gate
        + n_attn * (d * (d + 2 * kv_dim) + d * d)
        + n_dpc * (d * w_dpc + d * 3 * h_a + d * cfg.diag_rank + cfg.diag_rank * 2 * axis_w + 2 * d * d + 2 * d)
        + l * (2 * d * m)
    )

    # Forward FLOPs per token
    conv_fwd = 2 * 4 * w_dpc
    wy_fwd = int(round(h_a * (2 * 64**3 + 2 * 32 * 64**2 + 131072 + 6 * 32 * 64**2) / 32.0))
    pkm_fwd_full = 2 * 2 * 64 * d + 2 * cfg.pkm_sketch_dim * d + 8 * d
    diag_reserve = 32 * axis_w

    fwd_per_tok = {
        "linear_matmuls": 2 * p_matmul,
        "causal_attention": n_attn * (2 * T * d),
        "dpc_conv_wy_pkm_axis": n_dpc * (conv_fwd + wy_fwd + pkm_fwd_full + diag_reserve),
        "ffn_activation": l * (56 * m if cfg.ffn_act == "spline7" else 16 * m),
        "canon_conv": l * (2 * 2 * cfg.canon_kernel * d if cfg.canon_conv else 0),
        "norms_rope_xsa_gates_skips": l * (64 * d) + 12 * d,
        "pointer_qk_and_mix": cfg.pointer_heads * (2 * cfg.pointer * T + 32 * T) + (32 * T if cfg.suffix_branch else 0),
        "cross_entropy_and_zloss": 16 * v,
        "lexical_indices": 16 * ((2 if cfg.dual_bigrams else 0) + (1 if cfg.trigrams > 0 else 0)),
    }
    tri_reserve_per_tok = n_tri * (3 * (8 * d + 64) + 64 * cfg.trigram_window)

    muon_params = sum(param.numel() for ps in opt.groups.values() for param in ps)
    adam_params = n_total - muon_params
    muon_step_flops = opt.muon_flops_per_step() + muon_params * (64 + 8 * ns_iters)
    adam_step_flops = 32 * adam_params
    ema_step_flops = 3 * n_total
    clip_step_flops = 8 * n_total
    overhead_step_flops = 10_000_000

    step_breakdown = {k: 3 * batch * T * val for k, val in fwd_per_tok.items()}
    step_breakdown["rosa_trigram_reserve"] = batch * T * tri_reserve_per_tok
    step_breakdown["normuon_v4"] = muon_step_flops
    step_breakdown["adamw"] = adam_step_flops
    step_breakdown["ema"] = ema_step_flops
    step_breakdown["clip_and_overhead"] = clip_step_flops + overhead_step_flops

    cost_per_step = sum(step_breakdown.values())
    max_data_steps = max_rows // batch
    max_budget_steps = min(max_data_steps, limit // cost_per_step, limit // (6 * n_total * batch * T))
    steps = max_budget_steps
    tokens = steps * batch * T
    flops_6nd_total = 6 * n_total * tokens
    flops_6nd_active_sparse = 6 * n_active_sparse * tokens
    flops_exact_conservative = cost_per_step * steps
    flops_reported = max(flops_6nd_total, flops_exact_conservative)

    cuts = {f"ck_{pct:03d}": max(1, (steps * pct) // 100) for pct in CUTS}
    cuts["ck_100"] = steps

    return {
        "params_total": n_total,
        "params_active_reported": n_total,
        "params_active_sparse_excluding_lookup": n_active_sparse,
        "muon_params": muon_params,
        "adam_params": adam_params,
        "batch": batch,
        "seq_len": T,
        "steps": steps,
        "tokens": tokens,
        "cuts": cuts,
        "cost_per_step": cost_per_step,
        "flops_6nd_total": flops_6nd_total,
        "flops_6nd_active_sparse": flops_6nd_active_sparse,
        "flops_exact_conservative": flops_exact_conservative,
        "flops_reported": flops_reported,
        "under_limit": flops_reported <= limit,
        "limit": limit,
        "margin_pct": round(100.0 * (limit - flops_reported) / limit, 3),
        "forward_per_token": fwd_per_tok,
        "step_breakdown": step_breakdown,
    }


if __name__ == "__main__":
    print(json.dumps(audit_config(DPCKanPicaroConfig()), indent=2))
