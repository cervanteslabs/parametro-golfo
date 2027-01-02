"""Strict dual FLOPs auditor for Parametro Minigolfo (3e17 FLOPs cap).

Computes BOTH:
1. Official 6ND active parameter formula: 6 * N_act * tokens
2. Strict extended causal count:
   - PyTorch FlopCounterMode under SDPBackend.MATH (forward + backward)
   - Minus ONLY the strictly unexecuted upper triangle of causal SDPA:
     6 * L * d * T * (T - 1) / 2   (keeps the diagonal T+1 and keeps the FULL pointer matmul!)
   - Plus explicit 6*N_canon*tokens for shift-based CanonConv (missed by matmul FlopCounterMode)
   - Plus exact optimizer FLOPs (NorMuon NS or SOAP projections + QR/eigh)
   - Plus EMA FLOPs (3 * N_tot * steps) and lexical index ops
"""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_gen27 import Gen27ForCausalLM

MINIGOLFO_CAP = 300_000_000_000_000_000


def count_model_params(net: Gen27ForCausalLM) -> dict[str, int]:
    n_tot = sum(p.numel() for p in net.parameters())
    inactive = 0
    canon_params = 0
    for name, p in net.named_parameters():
        if ".canon_" in name:
            canon_params += p.numel()
    for layer in net.layers:
        if layer.is_moe:
            n_inact_exp = layer.moe_experts - layer.moe_topk
            exp_w = layer.expand[0].weight.numel() + layer.reduce[0].weight.numel()
            if layer.expert_splines is not None:
                exp_w += layer.expert_splines[0].numel()
            inactive += n_inact_exp * exp_w
    # Sparse lexical hash tables (lex_v4) activate only 1 row per token (0 matmuls, same convention as PR #98/#111)
    # lex_double_hash reads 2 rows per table: both counted active
    lex_rows = 2 if getattr(net.config, "lex_double_hash", False) else 1
    if getattr(net, "lex_v4_embs", None) is not None:
        for tbl in net.lex_v4_embs:
            inactive += (tbl.num_embeddings - lex_rows) * tbl.embedding_dim
    if getattr(net, "engrams", None) is not None:
        for eg in net.engrams.values():
            for tbl in eg.tables():
                inactive += (tbl.num_embeddings - 1) * tbl.embedding_dim
    return {
        "totales": n_tot,
        "activos": n_tot - inactive,
        "inactivos_moe": inactive,
        "canon": canon_params,
    }


def audit_flops(
    net: Gen27ForCausalLM,
    opt,
    batch: int,
    steps: int,
    seq_len: int,
    device: str,
    use_ema: bool = True,
) -> dict:
    c = net.config
    p_info = count_model_params(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps

    was_training = net.training
    net.train()
    ids = torch.randint(2, c.vocab_size, (1, seq_len), device=device)
    y = torch.randint(2, c.vocab_size, (1, seq_len), device=device)
    net.zero_grad(set_to_none=True)

    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fc:
            loss, _ = net.objective(ids, y)
            loss.backward()
    net.zero_grad(set_to_none=True)
    if not was_training:
        net.eval()

    row_flops_math = int(fc.get_total_flops())
    # Exact upper triangle of causal SDPA only (NOT pointer, which executes full TxT matmul!):
    # Forward SDPA QK^T + AV is 4*L*d*T^2 full -> upper triangle without diagonal is 2*L*d*T*(T-1) fwd
    # Forward + backward (3x) -> 6 * L * d * T * (T - 1) / 2 = 3 * L * d * T * (T - 1) ?
    # Wait: check exact factor! Full square fwd QK^T (2*T^2*d) + AV (2*T^2*d) = 4*T^2*d.
    # Forward + backward = 3 * 4 * T^2 * d = 12 * L * d * T^2.
    # Causal lower triangle including diagonal has T*(T+1)/2 entries out of T^2 -> upper strictly above diag has T*(T-1)/2 entries.
    # So upper strictly above diagonal is 12 * L * d * T*(T-1)/2 = 6 * L * d * T * (T - 1)!
    eff_attn_d = c.attn_dim if getattr(c, "attn_dim", 0) > 0 else c.hidden_size
    upper_tri_sdpa = 6 * c.num_hidden_layers * eff_attn_d * seq_len * (seq_len - 1)
    row_flops_causal = max(0, row_flops_math - upper_tri_sdpa)

    model_and_attn_flops = row_flops_causal * batch * steps
    canon_flops = 6 * p_info["canon"] * tokens
    opt_flops = int(opt.total_flops(steps))
    ema_flops = (3 * n_tot * steps) if use_ema else 0
    n_lex_idx = c.lex_v4_tables if getattr(c, "lex_v4_tables", 0) > 0 else (2 if c.dual_bigrams else 0)
    n_lex_idx += 10 * len(getattr(c, "engram_layers", ()) or ())
    idx_flops = 16 * tokens * n_lex_idx
    # double hash: 16 more per extra index + 6 per extra row element (read, sum, grad scatter)
    lex_dh_flops = 0
    if getattr(c, "lex_double_hash", False) and getattr(c, "lex_v4_tables", 0) > 0:
        lex_dh_flops = (16 + 6 * c.lex_v4_dim) * c.lex_v4_tables * tokens
    rosa_mult = (2 if getattr(c, "rosa_mid_canon", False) else 1) if getattr(c, "rosa_layer0", False) else 0
    rosa_flops = rosa_mult * 64 * seq_len * tokens

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops + lex_dh_flops
    flops_6nd = 6 * n_act * tokens

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_reported": max(flops_6nd, flops_extended),
        "within_minigolfo_cap": max(flops_6nd, flops_extended) <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - max(flops_6nd, flops_extended) / MINIGOLFO_CAP), 3),
        "breakdown": {
            "row_flops_math": row_flops_math,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "canon_6n": canon_flops,
            "rosa_reserve": rosa_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "lexical_indices": idx_flops,
            "lex_double_hash_extra": lex_dh_flops,
        },
    }
