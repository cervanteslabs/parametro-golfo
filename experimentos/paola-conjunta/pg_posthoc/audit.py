"""Sequential row ledger, upper-bound calibration FLOPs and paired language bootstrap."""
import math

import numpy as np

LIMIT = 299_500_000_000_000_000
WEIGHTS = {"es": .4, "ca": .2, "gl": .2, "eu": .2}


def schedule(summary: dict, cfg: dict, distinct: int, n: int, tranche: int) -> dict:
    plan = summary.get("plan", cfg.get("plan", {}))
    trained = plan.get("rows_used", summary.get("rows_trained", summary.get("tokens", 0) // 1000))
    repeated = summary.get("filas_repetidas", plan.get("filas_repetidas", 0))
    flops = summary.get("flops_total_executed", plan.get("flops_total_executed", summary.get("flops_total")))
    if (trained != distinct + repeated or summary.get("filas_distintas", distinct) != distinct or
            not isinstance(flops, int) or flops <= 0 or cfg.get("data_mode", "exact") != "exact"):
        raise ValueError("need a completed, ordered first pass and an integer executed-FLOP ledger")
    start = repeated % distinct
    stop = start + n
    if n % 4 or stop > distinct:
        raise ValueError("calibration must fit in the repeat pass and contain whole two-row batches per half")
    # If the next block straddles a tranche boundary, withhold both tranches.
    lo = start // tranche * tranche
    hi = min(math.ceil(stop / tranche) * tranche, distinct)
    steps = plan["total_steps"]
    batch = cfg["global_batch_rows"]
    ramp = plan.get("ramp")
    if ramp:
        cursor = [min(s, ramp["steps1"]) * batch + max(s - ramp["steps1"], 0) * ramp["B2"]
                  for s in range(steps + 1)]
    else:
        cursor = [s * batch for s in range(steps + 1)]
    if cursor[-1] != trained:
        raise ValueError("steps and row count disagree")
    cuts = {}
    for cut in (10, 25, 50, 75, 100):
        step = (min(range(1, steps + 1), key=lambda s: abs(100 * cursor[s] - cut * trained))
                if ramp else round(steps * (cut / 100)))
        cuts[f"ck_{cut:03d}"] = min(cursor[step], distinct)
    return dict(rows_trained=trained, filas_distintas=distinct, filas_repetidas=repeated + n,
                calibration=[start, stop], exclude_range=[lo, hi],
                prefix_at_cut=cuts, source_flops=flops)


def charges(summary: dict, c, ledger: dict, params: int, gate_params: int, mode: str, width: int) -> dict:
    """Charge all panel probes. Full square QK and AV, maximum expert padding and explicit reserves."""
    a, b = ledger["calibration"]
    n, t, layers = b - a, width - 1, c.num_hidden_layers
    # Interpolated net on every row, original and extra routes on the second half.
    passes = n + (n // 2) * {"none": 1, "rutas3": 3, "rutas6": 6}[mode]
    active = summary["params"]["n_matmul_active"]
    if params != summary["params"]["n_total"]:
        raise ValueError("source N_total does not match model")
    expert = 4 * c.moe_in_dim * c.moe_intermediate_size
    max_pad = (c.moe_group_align - 1) * sum(c.layer_num_experts(i) for i in range(layers))
    # Charge all increases, no discount for top-(k-1).
    extra = {"none": 0, "rutas3": 1, "rutas6": 3}[mode]
    per_row = dict(linear=2 * active * t, attention=4 * layers * c.num_attention_heads * c.head_dim * t**2,
                   pointer=2 * c.pointer_heads * c.pointer_dim * t**2 if c.use_output_mixture else 0,
                   delta=4 * c.delta_readout_dim * t**2 if c.use_delta_readout else 0,
                   expert_padding=math.ceil(max_pad * expert / 2))
    if c.use_doc_trigger or c.use_doc_routing:
        per_row["doc"] = 2 * c.doc_routing_in_dim * t**2
    if c.lm_head_moe_experts:
        per_row["head_padding"] = 4 * c.hidden_size * c.lm_head_moe_rank * c.lm_head_moe_experts * 16
    if c.use_morph_embed:
        per_row["morph"] = c.vocab_size * c.morph_dim * (4 * c.hidden_size + 3 * c.morph_max_ngrams + 2)
    # 20% above forward matmuls for spline, pointer, MoS, ROSA and other pointwise work.
    per_row["reserve"] = (sum(per_row.values()) + 4) // 5
    # One training forward/backward plus EMA forwards for the complete second-half route panel.
    panel = passes - n
    items = dict(backbone=ledger["source_flops"], interpolation=3 * params,
                 frozen=passes * sum(per_row.values()), wider_routes=extra * n // 2 * layers * expert * t * 12 // 10,
                 gate_matmuls=gate_params * t * (6 * n + 2 * panel),
                 adamw_clip_ema=24 * gate_params * (n // 2),
                 # Reserve 256 ops per logit for dense mixtures, their backward, probes and reductions.
                 posthoc_reserve=(n + panel) * t * (256 * c.vocab_size + 16 * t))
    total = sum(items.values())
    if total > LIMIT:
        raise ValueError(f"{total} exceeds {LIMIT}")
    return dict(charges=items, forward_per_row=per_row, frozen_rows=passes, flops_total=total,
                limit=LIMIT, remaining=LIMIT - total, integer_build=0, inference_training_flops=0)


def gains(bits: np.ndarray, sizes: np.ndarray, langs: np.ndarray, mode: str) -> dict:
    """Paired row bootstrap within languages. Positive gains mean lower BPB."""
    names = ["interp", "bpe", "ngram", "phrase_gate", mode]
    rng = np.random.default_rng(101)
    delta = (bits[:, :-1] - bits[:, 1:]) * 1000
    sample = np.zeros((2000, len(names)))
    point = np.zeros(len(names))
    for lang, weight in WEIGHTS.items():
        rows = np.flatnonzero(langs == lang)
        if not len(rows) or not sizes[rows].sum():
            raise ValueError(f"no prequential bytes for {lang}")
        point += weight * delta[rows].sum(0) / sizes[rows].sum()
        idx = rng.choice(rows, (len(sample), len(rows)))
        sample += weight * delta[idx].sum(1) / sizes[idx].sum(1)[:, None]
    return {name: {"gain_mBPB": float(point[j]), "CI95": np.quantile(sample[:, j], [.025, .975]).tolist()}
            for j, name in enumerate(names)}
