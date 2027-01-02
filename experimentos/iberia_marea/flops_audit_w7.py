# Iberia Marea, 2026. Adaptación de Neorichi e Iznardo, Apache-2.0. Véase NOTICE.
"""Budget for Iberia Marea, derived from the Alberti v4 audit.

Critical fix over naive `FlopCounterMode` on `F.grouped_mm`:
- PyTorch 2.6–2.10 `FlopCounterMode` omits `F.grouped_mm` matmuls (~76-79 PF!).
- Therefore this auditor runs `net.objective(..., use_grouped_mm=False)` under `SDPBackend.MATH`,
  so 100% of MoE expert matmuls (`F.linear`) are counted directly by `FlopCounterMode`!
- Runs at B=1 and B=2 to cleanly separate per-row FLOPs from batch-amortized `MorphEmbed`
  (`[V, M] -> [V, D]`) fixed per-microbatch FLOPs.
- Reports both causal and full-square SDPA. The explicit document mask can
  run on a kernel which also computes masked entries. Budget the entire square.
- Adds explicit `6 * N_canon * tokens` (Canon-A/C k=8 + Engram conv k=4), exact `opt.total_flops(steps)`,
  EMA (`3 * N_tot * steps`), 2-depth ROSA (`2 * 64 * T * tokens`), and lexical/Engram hash index ops.
- Conservatively counts `morph_emb` AND `value_emb_tables` as 100% ACTIVE in `6 * N_act * D`!
"""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_marea import IberiaMareaForCausalLM

MINIGOLFO_CAP = 300_000_000_000_000_000


def count_model_params_w7(net: IberiaMareaForCausalLM) -> dict[str, int]:
    n_tot = sum(p.numel() for p in net.parameters())
    inactive_moe = 0
    inactive_lex = 0
    inactive_engram = 0
    canon_params = 0

    for name, p in net.named_parameters():
        if ".canon_" in name or ".conv.weight" in name:
            canon_params += p.numel()

    for layer in net.layers:
        n_inact = layer.moe_experts - layer.moe_topk
        exp_w = layer.w_up[0].numel() + layer.w_down[0].numel()
        inactive_moe += n_inact * exp_w

    for tbl in net.lex_embs:
        inactive_lex += (tbl.num_embeddings - 1) * tbl.embedding_dim

    for eng in net.engrams:
        for tbl in eng.embs:
            inactive_engram += (tbl.num_embeddings - 1) * tbl.embedding_dim

    inactive_total = inactive_moe + inactive_lex + inactive_engram
    return {
        "totales": n_tot,
        "activos": n_tot - inactive_total,
        "inactivos_total": inactive_total,
        "inactivos_moe": inactive_moe,
        "inactivos_lex": inactive_lex,
        "inactivos_engram": inactive_engram,
        "canon": canon_params,
    }


def _measure_math_flops(net: IberiaMareaForCausalLM, bsz: int, seq_len: int, device: str) -> int:
    c = net.config
    ids = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    y = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        stats = None
        if net.memory is not None:
            stats = torch.ones(bsz, seq_len, 20, dtype=torch.uint8, device=device)
            stats[..., 19] = 0
        with FlopCounterMode(display=False) as fc:
            loss, _, _ = net.objective(ids, y, use_grouped_mm=False, memory_stats=stats)
            loss.backward()
    net.zero_grad(set_to_none=True)
    return int(fc.get_total_flops())


def audit_flops_w7(
    net: IberiaMareaForCausalLM,
    opt,
    batch: int,
    micro: int,
    steps: int,
    seq_len: int,
    device: str,
    use_ema: bool = True,
) -> dict:
    c = net.config
    p_info = count_model_params_w7(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps
    n_micros_per_step = max(1, (batch + micro - 1) // micro)

    was_training = net.training
    net.train()
    f1 = _measure_math_flops(net, 1, seq_len, device)
    f2 = _measure_math_flops(net, 2, seq_len, device)
    if not was_training:
        net.eval()

    row_flops_math = max(0, f2 - f1)
    micro_fixed_flops = max(0, f1 - row_flops_math)
    upper_tri_sdpa = 6 * c.num_hidden_layers * c.attn_dim * seq_len * (seq_len - 1)
    row_flops_causal = max(0, row_flops_math - upper_tri_sdpa)

    model_and_attn_flops = row_flops_causal * batch * steps + micro_fixed_flops * n_micros_per_step * steps
    canon_flops = 6 * p_info["canon"] * tokens
    opt_flops = int(opt.total_flops(steps))
    ema_flops = (3 * n_tot * steps) if use_ema else 0
    n_hash_tables = c.lex_tables + len(net.engrams) * c.engram_tables
    idx_flops = 16 * tokens * n_hash_tables
    rosa_flops = 2 * 64 * seq_len * tokens

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    flops_6nd = 6 * n_act * tokens
    # Include masked scores even if a kernel happens to skip them. FlopCounter
    # covers the learned memory projections. Counting each consulted integer
    # as a floating point parameter would be a different convention. For the
    # integer replay we also include a nominal lookup cost for sensitivity.
    square_reserve = upper_tri_sdpa * batch * steps
    memory_reserve = 4096 * tokens if net.memory is not None else 0
    # Allow for elementwise work outside the matmul counter (splines, pointwise
    # mixer functions, normalization, optimizer updates). This is an estimate,
    # not a hardware performance counter.
    elementwise_reserve = 4_000_000 * tokens + 32 * n_tot * steps
    extended_square = flops_extended + square_reserve + memory_reserve + elementwise_reserve
    reported = max(flops_6nd, extended_square)

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "micro": micro,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_extended_square": extended_square,
        "flops_6nd_full_lexical_tables_sensitivity": 6 * (n_act + p_info["inactivos_lex"] + p_info["inactivos_engram"]) * tokens,
        "flops_reported": reported,
        "within_minigolfo_cap": reported <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - reported / MINIGOLFO_CAP), 3),
        "breakdown": {
            "f1_math": f1,
            "f2_math": f2,
            "row_flops_math": row_flops_math,
            "micro_fixed_morph": micro_fixed_flops,
            "upper_tri_sdpa_sub": upper_tri_sdpa,
            "square_reserve": square_reserve,
            "memory_non_matmul": memory_reserve,
            "elementwise_reserve": elementwise_reserve,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "canon_6n": canon_flops,
            "rosa_reserve": rosa_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "hash_indices": idx_flops,
        },
    }
