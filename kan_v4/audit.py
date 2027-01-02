"""Exact integer FLOPs accounting for KAN v4 (v4_fusion_mhc2)."""

import json

from .model import KANv4Config

LIMIT = 300_000_000_000_000_000
BATCH = 64
T = 1000
CUTS = (10, 25, 50, 75, 100)
NS = 3
QKV_ROWS = 64


def audit(cfg=None, batch=BATCH, length=T, limit=LIMIT, cuts=CUTS, max_rows=500000, microbatch=None):
    cfg = cfg or KANv4Config()
    d, m, l, v = cfg.width, cfg.hidden, cfg.layers, cfg.vocab_size
    h, n = d // 64, cfg.buckets
    assert d % 64 == 0 and m % 2 == 0 and length <= cfg.max_position_embeddings
    shapes = [(d, d)] * 4 + [(m, d), (d, m)]
    matrices = l * sum(a * b for a, b in shapes)
    lexical_rows = n + 2 * min(n, v)
    adam = (
        2 * v * d
        + d
        + l * (9 * m + h + 3 * d)
        + (l - 1) * h
        + lexical_rows * 96
        + (288 + 384 + 3) * d
        + 5
        + 2 * l * (5 + 3 + 5 * d)
        + 2
        + l * h * d
        + 2 * l * d
        + 9 * d
        + 3 * d
        + 3 * 2
        + 3
        + 5 * 3
        + d
        + 3
        + 3 * d
    )
    forward = {
        "embedding_and_input_norm": 12 * d,
        "attention_projections": l * 8 * d * d,
        "qk_av": l * 4 * length * d,
        "softmax_scale_mask": l * 16 * h * length,
        "rms_rope_gain_residual": l * 64 * d,
        "ffn_projections": l * 4 * d * m,
        "spline_cross_kan": l * 57 * m,
        "causal_local": l * 6 * d,
        "value_mix_and_skip": l * 6 * d,
        "mhc_dynamic": 2 * l * (2 * d + 12 * d + 2 * d * 5 + 2 * 5),
        "mhc_projection": 2 * l * (2 * 12 + 2 * 13 + 13),
        "mhc_mix_read_write": 2 * l * (2 * 2 * 2 * d + 4 * 2 * d),
        "mhc_skip_and_collapse": l * 2 * d + 4 * d,
        "lag_mask": 2 * (8 + l * d),
        "gate_head": l * (2 * d * h + 16 * h + d),
        "rope_prior": 16 * d * l,
        "readout_map": 60 * d,
        "lex_gate": 12 * d + 2 * 3 * d + 16 * 3 + 288,
        "ngrams": 2 * 288 * d + 2 * d + 1024,
        "pointer_projection": 2 * 387 * d,
        "pointer_qk": 2 * 128 * length,
        "pointer_norm_mask_softmax_mixture": 80 * length + 16384,
        "pointer_suffix_orders": 3 * (16 * length + 16),
        "pointer_suffix_evidence": 3 * (2 * length + 8),
        "pointer_count_spline": 3 * 56,
        "pointer_query_evidence": 3 * (2 * d + 8),
        "pointer_cache": 2 * d + 3 * (4 * length + 12) + 10 * length + 32,
        "final_norm": 12 * d,
        "lm_head": 2 * v * d,
        "cross_entropy": 16 * v,
    }
    qkv_ns = 3 * h * (4 * QKV_ROWS * d * QKV_ROWS + 2 * QKV_ROWS**3)
    rest_ns = sum(4 * a * b * min(a, b) + 2 * min(a, b) ** 3 for a, b in [(d, d), (m, d), (d, m)])
    ns = l * NS * (qkv_ns + rest_ns)
    step = {k: 3 * batch * length * val for k, val in forward.items()}
    step.update(
        mhc_collapse_softmax=3 * 16 * 2,
        muon_matmul=ns,
        muon_scalar=matrices * (64 + 8 * NS),
        adamw=32 * adam,
        clip=8 * (adam + matrices),
        overhead=10_000_000,
    )
    if microbatch is not None and microbatch < batch:
        assert batch % microbatch == 0
        chunks = batch // microbatch
        step["grad_accum"] = (chunks - 1) * (adam + matrices) + 3 * chunks
    cost = sum(step.values())
    marks = {f"ck_{p:03}": min(max_rows // batch, limit * p // (100 * cost)) for p in cuts}
    steps = marks["ck_100"]
    params = matrices + adam
    active = params - (lexical_rows - 3) * 96 - (v - 1) * d
    return {
        "params": params,
        "active": active,
        "forward_per_token": forward,
        "per_step": step,
        "cost": cost,
        "cuts": marks,
        "steps": steps,
        "tokens": steps * batch * length,
        "totals": {k: n * steps for k, n in step.items()},
        "flops": cost * steps,
        "limit": limit,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
