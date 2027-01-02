"""Auditoría dual 100 % honesta de FLOPs y parámetros para Golfo-Titán v5 bajo el límite 3e17.

- Ejecuta `net.objective(..., use_grouped_mm=False)` bajo `SDPBackend.MATH` con `FlopCounterMode`,
  midiendo el 100 % de las matmuls de expertos MoE y la atención real por bloques SWA / Global.
- En capas globales resta el triángulo superior estricto `6 * attn_dim * T * (T - 1)`.
- En capas `Block-SWA-256` (donde los bloques fuera de ventana NO se ejecutan en `FlopCounterMode`),
  resta ÚNICAMENTE las celdas enmascaradas (j > i o i - j >= win) dentro de los bloques GEMM ejecutados.
- Separa vía B=1 y B=2 el coste amortizado por microlote (`MorphEmbed` + `U_96 @ V_96^T`).
"""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_v5 import GolfoTitanV5ForCausalLM

MINIGOLFO_CAP = 300_000_000_000_000_000


def count_model_params_v5(net: GolfoTitanV5ForCausalLM) -> dict[str, int | float]:
    n_tot = sum(p.numel() for p in net.parameters())
    n_buf = sum(b.numel() for name, b in net.named_buffers() if name in net.state_dict())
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
        "buffers_persistentes": n_buf,
        "ratio_buffers_pct": round(100.0 * n_buf / max(1, n_tot), 5),
        "inactivos_total": inactive_total,
        "inactivos_moe": inactive_moe,
        "inactivos_lex": inactive_lex,
        "inactivos_engram": inactive_engram,
        "canon": canon_params,
    }


def _masked_pairs_per_layer(seq_len: int, swa_window: int, swa_qblock: int) -> int:
    """Número exacto de pares (i, j) enmascarados dentro de los GEMMs ejecutados en una capa."""
    if swa_window <= 0:
        # Atención global T x T: triángulo superior estricto j > i
        return seq_len * (seq_len - 1) // 2
    masked = 0
    for q0 in range(0, seq_len, swa_qblock):
        q1 = min(seq_len, q0 + swa_qblock)
        k0 = max(0, q0 - swa_window + 1)
        k1 = q1
        for i in range(q0, q1):
            # En el bloque [k0, k1), son válidos k in [max(k0, i - win + 1), i]
            lo = max(k0, i - swa_window + 1)
            hi = i
            valid = max(0, hi - lo + 1)
            masked += (k1 - k0) - valid
    return masked


def _measure_math_flops(net: GolfoTitanV5ForCausalLM, bsz: int, seq_len: int, device: str) -> int:
    c = net.config
    ids = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    y = torch.randint(2, c.vocab_size, (bsz, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fc:
            loss, _, _ = net.objective(ids, y, use_grouped_mm=False)
            loss.backward()
    net.zero_grad(set_to_none=True)
    return int(fc.get_total_flops())


def audit_flops_v5(
    net: GolfoTitanV5ForCausalLM,
    opt,
    batch: int,
    micro: int,
    steps: int,
    seq_len: int,
    device: str,
    use_ema: bool = True,
) -> dict:
    c = net.config
    p_info = count_model_params_v5(net)
    n_tot = int(p_info["totales"])
    n_act = int(p_info["activos"])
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

    # Restar únicamente las celdas enmascaradas dentro de los bloques realmente ejecutados por capa:
    # cada par (i, j) en SDPA (fwd + bwd) cuesta 12 * attn_dim FLOPs (2*2*d fwd + 2*4*d bwd = 12*d)
    total_masked_pairs = sum(
        _masked_pairs_per_layer(seq_len, layer.swa_window, layer.swa_qblock) for layer in net.layers
    )
    masked_sdpa_sub = 12 * c.attn_dim * total_masked_pairs
    row_flops_causal = max(0, row_flops_math - masked_sdpa_sub)

    model_and_attn_flops = row_flops_causal * batch * steps + micro_fixed_flops * n_micros_per_step * steps
    canon_flops = 6 * int(p_info["canon"]) * tokens
    opt_flops = int(opt.total_flops(steps))
    ema_flops = (3 * n_tot * steps) if use_ema else 0
    n_hash_tables = c.lex_tables + len(net.engrams) * c.engram_tables
    idx_flops = 16 * tokens * n_hash_tables
    rosa_flops = 2 * 64 * seq_len * tokens

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    flops_6nd = 6 * n_act * tokens
    reported = max(flops_6nd, flops_extended)

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "micro": micro,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_reported": reported,
        "within_minigolfo_cap": reported <= MINIGOLFO_CAP,
        "margin_pf": round((MINIGOLFO_CAP - reported) / 1e15, 4),
        "margin_pct": round(100.0 * (1.0 - reported / MINIGOLFO_CAP), 3),
        "breakdown": {
            "f1_math": f1,
            "f2_math": f2,
            "row_flops_math": row_flops_math,
            "micro_fixed_composed": micro_fixed_flops,
            "masked_sdpa_sub": masked_sdpa_sub,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "canon_6n": canon_flops,
            "rosa_reserve": rosa_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "hash_indices": idx_flops,
        },
    }
