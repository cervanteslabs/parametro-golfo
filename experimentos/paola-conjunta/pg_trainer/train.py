#!/usr/bin/env python3
"""Entrenamiento de GolfoUltra para Minigolfo. Véase el README para la receta.

  `--arch golfo_ultra` builds pg_trainer.model_golfo_ultra.GolfoUltraAdapter from the JSON key "golfo_ultra"
  (GolfoUltraConfig fields; trust_remote_code export). Its budget is the executed-FLOP audit of
  pg_trainer/flops_audit.py (matmuls + executed attention + pointer + optimizer <= flop_target), saved as
  flops_audit.json; it needs data_mode=exact, seq_len=1000, doc_mask=True and no batch ramp.
  loss_weight_mode="stratum" passes per-token weights as a 6th forward argument (w [B, T]); the models then also
  return 'main_raw' (unweighted sum), which is what gets logged as "perdida".
  v7 loss_weight_mode="stratum_interp" (StratumInterpWeights) does the same with piecewise-linear per-stratum vectors.
  v7 golfo_ultra train options (all off by default): router_weight_* (weighted MoE balance statistics, router_w
  keyword of forward), bias_taper_start_frac (bias-update speed tapered linearly to 0 at bias_freeze_frac),
  dropout_schedule (in-place dropout-rate buffer), z_loss_cooldown_half (z-loss *= 1 - cooldown progress / 2) and
  ademamix_* (AdEMAMix on the AdamW groups listed in ademamix_groups, see optim.py).

Multi-epoch (max_distinct_rows = R > 0, data_mode=exact): only the first min(rows, R) rows are loaded and row r of the
run reads dataset row r % R (the same rows again, in the same order). The plan, flops_audit.json and resumen.json
then record filas_distintas = min(rows, R) and filas_repetidas = max(0, rows - R) (Mini-Golfo rule:
tokens - 1000 * filas_repetidas <= 500M).

Default optimizer/schedule hyperparameters are placeholders (baseline schedule, nanochat/Parameter Golf Muon
values), not tuned for this task.
"""
import argparse
import contextlib
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pg_trainer.data import BLOCK, STRATA, ParquetStreamLoader, compute_doc_mask_ids, compute_run_ids
from pg_trainer.export_hf import export_model_hf, verify_hf_parity
from pg_trainer.optim import ModelEMA, ScheduleController, build_optimizer

ROOT = Path(__file__).resolve().parents[3]
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"flops": 3e17, "rows": 500_000},
          "golfo": {"flops": 1.2e18, "rows": 2_000_000},
          "quarter": {"flops": 7.5e16, "rows": 500_000}}
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


@dataclass
class TrainConfig:
    # run
    stage: str = "minigolfo"
    flop_budget: float = 0.0          # 0 = stage budget
    max_rows: int = 0                 # 0 = stage rows (500k minigolfo/quarter, 2M golfo)
    max_distinct_rows: int = 0        # >0: load only this many rows and wrap around them (multi-epoch, exact mode)
    out: str = str(ROOT / "resultados" / "pg_trainer")
    seed: int = 101
    steps: int = 0                    # >0: short partial run (smoke test)
    compile: bool = True
    log_every: int = 25
    save_every: int = 0               # extra resume.pt saves (0 = only at checkpoints)
    only_final_ckpt: bool = False
    parity_tol: float = 1e-4
    dry_run: bool = False
    # model
    arch: str = "golfo_ultra"
    n_layer: int = 12
    d_model: int = 768
    n_head: int = 6
    n_kv_head: int = 6
    head_dim: int = 128
    d_ff: int = 3072
    hidden_act: str = "relu2"
    leaky_slope: float = 0.5
    rope_theta: float = 100000.0
    tie_embeddings: bool = True
    qk_gain: float = 1.0
    qk_gain_learnable: bool = True
    resid_lambdas: bool = False
    resid_lambda_init: float = 1.0
    swa_pattern: str = "L"
    sliding_window: int = 0
    mtp_num_heads: int = 0
    mtp_loss_weight: float = 0.3
    embed_init_std: float = 0.005
    query_pre_attn_scalar: float = 0.0     # gemma3: 0 = head_dim
    rope_local_theta: float = 10000.0      # gemma3: RoPE base of sliding layers (rope_theta = full layers)
    final_logit_softcapping: float = 0.0   # gemma3: 0 = off
    attn_backend: str = "auto"
    fused_ce: str = "auto"
    moe: dict = field(default_factory=dict)   # glm4_moe settings (JSON config only)
    bias_decay_with_lr: bool = False  # glm4_moe: expert-bias step = moe.bias_update_speed * the step's lr_mult
    golfo_ultra: dict = field(default_factory=dict)  # golfo_ultra: GolfoUltraConfig fields (JSON config only)
    bias_freeze_frac: float = 0.90    # golfo_ultra: expert-bias updates and aux losses stop at this step fraction
    flop_target: float = 0.0          # golfo_ultra: executed-FLOP target (0 = 0.99 * flop_budget)
    ng_joint: bool = False            # [memoria conjunta] train the exact n-gram memory gate with the network
    ng_joint_net_w: float = 0.5       # [memoria conjunta] weight of the network-only NLL in the loss (#267: 0.5)
    ng_joint_tramo: int = 62400       # [memoria conjunta] rows per tranche of the S_k / L_k tables
    ng_joint_offset: int = 0          # [memoria conjunta] smoke tests only (steps > 0): shift the table choice
    ng_joint_phrase: bool = False     # [memoria de frases conjunta] also train the phrase gate on the full mixture
    fork_from: str = ""               # [B-late] resume.pt of the same run without the phrase gate: continue from its
                                      # step with ng_joint_phrase on (weights, optimizer, EMA and data order kept)
    flops_crosscheck: bool = True     # golfo_ultra: FlopCounterMode cross-check of the audit before training
    attn_bwd_products: int = 4        # golfo_ultra audit: attention backward products (7 = 9-product flex bound)
    # data
    data_mode: str = "exact"          # exact | batch_stitch
    seq_len: int = 1000
    doc_mask: bool = False
    eos_id: int = 1
    global_batch_rows: int = 128
    micro_rows: int = 16
    batch_ramp_rows: int = 0          # >0: phase-2 batch rows (B2); phase 1 uses global_batch_rows
    batch_ramp_frac: float = 0.5      # fraction of the rows trained at global_batch_rows
    batch_ramp_lr_scale: float = 1.0  # LR multiplier during phase 2
    # loss weighting by (lang, source) stratum
    loss_weight_mode: str = "uniform"  # uniform | stratum | stratum_interp
    loss_weight_table: dict = field(default_factory=dict)  # JSON config only: {"es_web": w, ..., "eu_wiki": w}
    loss_weight_anneal_start_frac: float = 0.0
    loss_weight_alpha_start: float = 1.0
    loss_weight_alpha_end: float = 1.0
    # v7 stratum_interp: knots [p, alpha, beta, wiki] (JSON config only); w[lang, src] = (Q_l / P_l) ** alpha *
    # (R_es / R_l) ** beta * (wiki if src == wiki), normalised to sum_s freq_s w_s = 1, interpolated linearly in p
    # from the uniform weights at p = 0 (Q = target language mix, P = data mix, R = bytes per token)
    loss_weight_phases: list = field(default_factory=list)
    loss_weight_lang_q: list = field(default_factory=lambda: [0.4, 0.2, 0.2, 0.2])     # es, ca, gl, eu
    loss_weight_lang_p: list = field(default_factory=lambda: [0.7, 0.1, 0.1, 0.1])
    loss_weight_lang_bpt: list = field(default_factory=lambda: [4.347, 3.452, 4.014, 3.567])
    # v7 golfo_ultra weighted router balancing (the same stratum formula, constant from step 0; off at 0 / 0 / 1)
    router_weight_alpha: float = 0.0
    router_weight_beta: float = 0.0
    router_weight_wiki: float = 1.0
    bias_taper_start_frac: float = 0.0  # >0: expert-bias speed *= (freeze - p) / (freeze - start) for p >= start
    # v7 golfo_ultra dropout schedule: knots [p, lex, whole_table, resid, routed] (JSON config only), piecewise linear
    # in p = step / total (repeated p = a step), constant outside the knots; replaces the config dropout rates
    dropout_schedule: list = field(default_factory=list)
    z_loss_cooldown_half: bool = False  # golfo_ultra: z-loss *= 1 - 0.5 * cooldown progress (wsd warmdown)
    # optimizer
    optimizer: str = "muon"           # muon | adamw (baseline AdamW groups)
    muon_lr: float = 0.02
    muon_beta2: float = 0.9
    muon_wd: float = 0.0
    muon_wd_schedule: str = "constant"
    ns_steps: int = 5
    mom_start: float = 0.85
    mom_peak: float = 0.97
    mom_end: float = 0.90
    mom_warmup_frac: float = 0.1
    embed_lr: float = 0.02
    embed_betas: tuple = (0.8, 0.99)
    embed_wd: float = 0.0
    head_lr: float = 0.008
    head_betas: tuple = (0.8, 0.96)
    head_wd: float = 0.0
    router_lr: float = 0.001
    router_betas: tuple = (0.9, 0.95)
    router_wd: float = 0.0
    scalar_lr: float = 0.02
    scalar_betas: tuple = (0.8, 0.95)
    scalar_wd: float = 0.0
    scalar_wd_to_one: float = 0.0     # >0: norm weights get their own group decaying the scale toward 1
    expert_optimizer: str = "adamw"   # golfo_ultra routed experts: adamw | muon_ns3 | muon_ns2 | muon_gram_ns3
    expert_lr: float = 0.004          # golfo_ultra, expert_optimizer=adamw (placeholder, not tuned)
    expert_betas: tuple = (0.9, 0.95)
    expert_wd: float = 0.0
    lex_lr: float = 0.008             # golfo_ultra lexical tables (AdamW, wd lex_wd)
    lex_betas: tuple = (0.8, 0.99)
    lex_wd: float = 0.0               # golfo_ultra: weight decay of the lexical-table AdamW group
    expert_muon_lr: float = 0.0       # golfo_ultra Muon experts: LR (0 = muon_lr)
    expert_muon_wd: float = -1.0      # golfo_ultra Muon experts: weight decay (< 0 = muon_wd), muon_wd_schedule shape
    expert_muon_mom: float = 0.0      # golfo_ultra Muon experts: fixed momentum (0 = the backbone momentum schedule)
    expert_aspect_scale: bool = True  # golfo_ultra Muon experts: LR * max(1, out / in) ** 0.5 (False = plain LR)
    expert_token_scale: bool = False  # golfo_ultra Muon experts: update of expert e *= sqrt(n_e / mean n).clamp(0, 2)
    bigram_logit_lr: float = 0.004    # golfo_ultra use_bigram_logits: the V x V table (AdamW)
    bigram_logit_betas: tuple = (0.8, 0.99)
    bigram_logit_wd: float = 0.01
    tok_router_lr: float = 0.004      # golfo_ultra router_type token_hybrid: per-token router tables (AdamW)
    tok_router_betas: tuple = (0.8, 0.99)
    tok_router_wd: float = 0.01
    gen_anchor_coef: float = 0.0      # golfo_ultra mixture: loss = (1 - lam) NLL_mix + lam NLL_gen, lam = coef *
    gen_anchor_end_frac: float = 1.0  # max(0, 1 - step / total / gen_anchor_end_frac) (0 = off)
    ademamix_alpha: float = 0.0       # >0: AdEMAMix on the AdamW groups in ademamix_groups (slow EMA weight)
    ademamix_beta3: float = 0.995
    ademamix_warmup_frac: float = 0.25  # alpha and beta3 warm up over this fraction of the steps
    ademamix_groups: list = field(default_factory=lambda: ["embed", "lm_head"])  # JSON config only
    # v8 (golfo_ultra; every default keeps the v7.1 optimizer)
    optim_grouping_v8: bool = False   # muon_2d = attention q/k/v/o + shared expert only; aux_dense / gates /
                                      # sym_value / spline AdamW groups (aux_dense joins AdEMAMix; beta3 < sqrt(beta2))
    aux_dense_lr: float = 0.0016
    aux_dense_betas: tuple = (0.9, 0.992)
    aux_dense_wd: float = 0.015
    gates_lr: float = 0.0016
    gates_betas: tuple = (0.9, 0.95)
    gates_wd: float = 0.0
    sym_value_lr: float = 0.008
    sym_value_betas: tuple = (0.9, 0.95)
    sym_value_wd: float = 0.01
    spline_lr: float = 0.006
    spline_betas: tuple = (0.9, 0.95)
    spline_wd: float = 0.0
    decouple_muon_aspect_wd: bool = False  # Muon cautious WD uses the LR without the max(1, sqrt(out / in)) factor
    muon_w7_mode: bool = False        # #212 NorMuonW7 Muon step (active experts, trust cap, raw-grad NorMuon, split-Q)
    router_keep_aux_after_freeze: bool = False  # golfo_ultra: bias_freeze_frac stops only the bias updates
    ema_w7_warmup: bool = False       # EMA rate max(1 / n, 1 - ema_decay) (#212)
    ema_include_router_bias: bool = False  # EMA also tracks the routers' expert_bias buffers
    export_raw_final: bool = False    # with ema_decay > 0: also export the raw final weights as ck_100_raw
    adam_eps: float = 1e-10
    adamw_lr: float = 6e-4
    adamw_betas: tuple = (0.9, 0.95)
    adamw_wd: float = 0.1
    grad_clip: float = 1.0
    # schedule
    lr_schedule: str = "cosine"       # cosine | wsd (= wsd_linear) | wsd_1sqrt
    warmup_frac: float = 0.02
    warmdown_frac: float = 0.0
    min_lr_frac: float = 0.1
    ema_decay: float = 0.0
    tail_ema_start_frac: float = 0.0  # >0: EMA started from the weights at int(total * frac), exported as ck_100_ema
    tail_ema_decay: float = 0.99
    soup_save_fracs: list = field(default_factory=list)  # e.g. [0.92, 0.95, 0.975, 1.0]: bf16 soup_<step>.pt snapshots
    # export
    eval_max_pos: int = 0             # 0 = seq_len
    rope_scaling: dict | None = None  # JSON config only


# Dict, nested-list and string-list fields: JSON config only (no CLI flag)
JSON_ONLY = ("moe", "rope_scaling", "loss_weight_table", "golfo_ultra", "loss_weight_phases", "dropout_schedule",
             "ademamix_groups")


def parse_config(argv=None) -> TrainConfig:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    known, _ = pre.parse_known_args(argv)
    base = json.loads(known.config.read_text()) if known.config else {}
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(base) - names
    assert not unknown, f"unknown config keys: {sorted(unknown)}"
    ap = argparse.ArgumentParser(parents=[pre], description=__doc__.split("\n")[0])
    for f in dataclasses.fields(TrainConfig):
        if f.name in JSON_ONLY:
            continue
        default = base.get(f.name, f.default if f.default is not dataclasses.MISSING else f.default_factory())
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        elif f.type in (tuple, "tuple"):
            ap.add_argument(flag, type=float, nargs=2, default=tuple(default))
        elif f.type in (list, "list"):
            ap.add_argument(flag, type=float, nargs="*", default=list(default))
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type, f.type)
            ap.add_argument(flag, type=typ, default=default)
    ns = vars(ap.parse_args(argv))
    ns.pop("config", None)
    defaults = {f.name: f.default if f.default is not dataclasses.MISSING else f.default_factory()
                for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**ns, **{k: base.get(k, defaults[k]) for k in JSON_ONLY})
    cfg.embed_betas, cfg.head_betas = tuple(cfg.embed_betas), tuple(cfg.head_betas)
    cfg.expert_betas, cfg.lex_betas = tuple(cfg.expert_betas), tuple(cfg.lex_betas)
    cfg.bigram_logit_betas, cfg.tok_router_betas = tuple(cfg.bigram_logit_betas), tuple(cfg.tok_router_betas)
    cfg.router_betas, cfg.scalar_betas, cfg.adamw_betas = (tuple(cfg.router_betas), tuple(cfg.scalar_betas),
                                                           tuple(cfg.adamw_betas))
    for k in ("aux_dense", "gates", "sym_value", "spline"):  # v8
        setattr(cfg, f"{k}_betas", tuple(getattr(cfg, f"{k}_betas")))
    return cfg


def build_model(cfg: TrainConfig) -> torch.nn.Module:
    max_pos = max(cfg.seq_len, cfg.eval_max_pos or cfg.seq_len)
    if cfg.arch != "golfo_ultra":
        raise ValueError("Esta versión solo incluye GolfoUltra")
    from pg_trainer.model_golfo_ultra import GolfoUltraAdapter
    check_golfo_ultra(cfg)
    return GolfoUltraAdapter(cfg.golfo_ultra, max_pos=max_pos)


def ramp_steps(cfg: TrainConfig, rows: int) -> tuple[int, int]:
    """(steps1, steps2) of the batch ramp for at most `rows` rows (see the module docstring)."""
    B1, B2 = cfg.global_batch_rows, cfg.batch_ramp_rows
    assert B2 > 0 and 0.0 < cfg.batch_ramp_frac < 1.0
    if cfg.steps:
        steps1 = round(cfg.steps * cfg.batch_ramp_frac)
        return steps1, cfg.steps - steps1
    steps1 = int(rows * cfg.batch_ramp_frac) // B1
    return steps1, (rows - steps1 * B1) // B2


def make_rows_at(cfg: TrainConfig, plan: dict):
    """rows_at(d) = rows consumed by the first d optimizer steps (the row cursor of step d)."""
    B1 = cfg.global_batch_rows
    if "ramp" not in plan:
        return lambda d: d * B1
    s1, B2 = plan["ramp"]["steps1"], plan["ramp"]["B2"]
    return lambda d: min(d, s1) * B1 + max(d - s1, 0) * B2


def checkpoint_steps(cfg: TrainConfig, plan: dict) -> dict:
    """{step: percent}: round(total * f) without a ramp, else the steps nearest to f of the rows."""
    total = plan["total_steps"]
    if "ramp" not in plan:
        return {round(total * f): round(f * 100) for f in CHECKPOINTS}
    rows_at = make_rows_at(cfg, plan)
    rows = [rows_at(d) for d in range(total + 1)]
    cuts = {min(range(1, total + 1), key=lambda d: (abs(rows[d] - f * rows[-1]), d)): round(f * 100)
            for f in CHECKPOINTS}
    assert len(cuts) == len(CHECKPOINTS) and max(cuts) == total, cuts
    return cuts


def check_golfo_ultra(cfg: TrainConfig) -> None:
    """golfo_ultra trains exactly like it is evaluated: 1,000-token rows, never stitched, eos document masks."""
    assert cfg.data_mode == "exact" and cfg.seq_len == BLOCK and cfg.eval_max_pos in (0, BLOCK), \
        "golfo_ultra: data_mode=exact, seq_len=1000, eval_max_pos=1000"
    assert cfg.doc_mask and cfg.eos_id == 1, "golfo_ultra: doc_mask=True (eos=1 opens a document)"
    assert cfg.batch_ramp_rows == 0 and cfg.mtp_num_heads == 0 and cfg.rope_scaling is None
    assert cfg.optimizer == "muon" and cfg.expert_optimizer in ("adamw", "muon_ns3", "muon_ns2", "muon_gram_ns3")
    assert 0.0 <= cfg.gen_anchor_coef <= 1.0 and 0.0 < cfg.gen_anchor_end_frac <= 1.0
    assert not cfg.gen_anchor_coef or cfg.golfo_ultra.get("use_output_mixture", True), \
        "gen_anchor_coef anchors the generator inside the output mixture"
    assert 0.0 < cfg.bias_freeze_frac <= 1.0
    assert cfg.attn_bwd_products >= 4, "attn_bwd_products below the 4-product backward would undercount"
    assert not cfg.expert_token_scale or cfg.expert_optimizer != "adamw", "expert_token_scale scales the Muon update"
    assert 0.0 <= cfg.bias_taper_start_frac < cfg.bias_freeze_frac, "bias_taper_start_frac must be < bias_freeze_frac"
    if cfg.dropout_schedule:
        knots = [tuple(map(float, k)) for k in cfg.dropout_schedule]
        assert all(len(k) == 5 and all(0.0 <= v < 1.0 for v in k[1:]) for k in knots), \
            "dropout_schedule knots are [p, lex, whole_table, resid, routed] with rates in [0, 1)"
        assert all(a[0] <= b[0] for a, b in zip(knots, knots[1:])), "dropout_schedule knots must be sorted by p"
    if cfg.z_loss_cooldown_half:
        assert cfg.golfo_ultra.get("z_loss_coef", 0.0) > 0 and cfg.lr_schedule != "cosine" and cfg.warmdown_frac > 0, \
            "z_loss_cooldown_half needs z_loss_coef > 0 and a wsd warmdown"


def router_weighting(cfg: TrainConfig) -> bool:
    """v7: weighted MoE balance statistics are on (router_weight_* away from 0 / 0 / 1)."""
    return cfg.router_weight_alpha != 0.0 or cfg.router_weight_beta != 0.0 or cfg.router_weight_wiki != 1.0


def dropout_rates(cfg: TrainConfig, p: float) -> tuple:
    """v7 (lex, whole_table, resid, routed) at progress p: piecewise-linear interpolation of dropout_schedule (a
    repeated p is a step: the later knot holds from that p on), the first / last knot outside the range."""
    knots = [tuple(map(float, k)) for k in cfg.dropout_schedule]
    return tuple(interp_knots([k[0] for k in knots], [k[1:] for k in knots], p))


def interp_knots(ps: list, vals: list, p: float) -> list:
    """Right-continuous piecewise-linear interpolation of vectors vals[i] at sorted knots ps[i]."""
    if p < ps[0]:
        return list(vals[0])
    i = max(j for j, q in enumerate(ps) if q <= p)
    if i == len(ps) - 1:
        return list(vals[i])
    t = (p - ps[i]) / (ps[i + 1] - ps[i])
    return [a + (b - a) * t for a, b in zip(vals[i], vals[i + 1])]


def bias_speed_factor(cfg: TrainConfig, step: int, total: int) -> float:
    """v7 bias taper: 1 before bias_taper_start_frac, then linear to 0 at bias_freeze_frac (p = step / total)."""
    if cfg.bias_taper_start_frac <= 0:
        return 1.0
    p = step / total
    return min(1.0, max(0.0, (cfg.bias_freeze_frac - p) / (cfg.bias_freeze_frac - cfg.bias_taper_start_frac)))


def gen_anchor_lam(cfg: TrainConfig, step: int, total: int) -> float:
    """v6 generator-NLL weight at optimizer step `step` (0-based) of `total`."""
    return cfg.gen_anchor_coef * max(0.0, 1.0 - step / total / cfg.gen_anchor_end_frac)


def plan_golfo_ultra(cfg: TrainConfig, model, world: int = 1) -> dict:
    """Executed-FLOP plan: the most steps with total_executed_flops <= flop_target (<= flop_budget) and
    rows <= max_rows. Returns the usual plan keys plus the full audit under "flops_audit"."""
    from pg_trainer import flops_audit as fa
    budget = cfg.flop_budget or STAGES[cfg.stage]["flops"]
    target = cfg.flop_target or 0.99 * budget
    assert target <= budget, f"flop_target {target:.4g} > budget {budget:.4g}"
    max_rows = cfg.max_rows or STAGES[cfg.stage]["rows"]
    inv = fa.optimizer_inventory(model, cfg)
    impl = fa.training_attn_impl(model.config)
    full_steps = fa.plan_steps(model.config, cfg, inv, target, max_rows, impl, world)
    total_steps = cfg.steps or full_steps
    assert 0 < total_steps <= full_steps, f"{total_steps} steps do not fit the budget ({full_steps} max)"
    a = fa.audit(model.config, cfg, inv, total_steps, impl, world)
    rows_by_flops = fa.plan_steps(model.config, cfg, inv, target, 10 ** 12, impl, world) * cfg.global_batch_rows
    plan = {
        "flop_budget": budget, "flop_target": target, "max_rows": max_rows,
        "limited_by": "flops" if rows_by_flops < max_rows else "rows",
        "total_steps": total_steps, "full_steps": full_steps, "rows_used": a["rows"], "tokens": a["tokens"],
        "flops_6nd": a["model_matmul_flops"], "flops_6nd_backbone": a["model_matmul_flops"],
        "flops_attn_causal": a["attn_executed_flops"], "flops_total_executed": a["total_executed_flops"],
        "budget_fraction": a["total_executed_flops"] / budget, "flops_audit": a,
    }
    plan.update(row_usage(cfg, a["rows"]))
    assert a["total_executed_flops"] <= target <= budget and a["rows"] <= max_rows, plan
    return plan


def row_usage(cfg: TrainConfig, rows_used: int) -> dict:
    """{} without max_distinct_rows; else filas_distintas / filas_repetidas of a run over rows_used rows."""
    if cfg.max_distinct_rows <= 0:
        return {}
    return {"filas_distintas": min(rows_used, cfg.max_distinct_rows),
            "filas_repetidas": max(0, rows_used - cfg.max_distinct_rows)}


def plan_budget(cfg: TrainConfig, counts: dict, attn_flops_per_seq: int) -> dict:
    """Exact token/step plan under the FLOP and row caps. Raises if the plan exceeds either."""
    budget = cfg.flop_budget or STAGES[cfg.stage]["flops"]
    max_rows = cfg.max_rows or STAGES[cfg.stage]["rows"]
    n_train, n_backbone = counts["n_active_train"], counts["n_active"]
    max_tokens_by_flops = int(budget // (6 * n_train))
    max_tokens_by_rows = max_rows * BLOCK
    target_tokens = min(max_tokens_by_flops, max_tokens_by_rows)
    if cfg.batch_ramp_rows:
        return _plan_ramp(cfg, budget, max_rows, n_train, n_backbone, max_tokens_by_flops, max_tokens_by_rows,
                          target_tokens, attn_flops_per_seq)
    tokens_per_step = cfg.global_batch_rows * BLOCK
    full_steps = target_tokens // tokens_per_step
    total_steps = cfg.steps or full_steps
    assert 0 < total_steps <= full_steps, f"{total_steps} steps do not fit the budget ({full_steps} max)"
    tokens = total_steps * tokens_per_step
    seqs_per_step = cfg.global_batch_rows // (cfg.seq_len // BLOCK)
    plan = {
        "flop_budget": budget, "max_rows": max_rows, "max_tokens_by_flops": max_tokens_by_flops,
        "max_tokens_by_rows": max_tokens_by_rows, "target_tokens": target_tokens,
        "limited_by": "flops" if max_tokens_by_flops < max_tokens_by_rows else "rows",
        "total_steps": total_steps, "full_steps": full_steps, "rows_used": total_steps * cfg.global_batch_rows,
        "tokens": tokens, "flops_6nd": 6 * n_train * tokens, "flops_6nd_backbone": 6 * n_backbone * tokens,
        "flops_attn_causal": attn_flops_per_seq * seqs_per_step * total_steps,
    }
    plan["budget_fraction"] = plan["flops_6nd"] / budget
    plan.update(row_usage(cfg, plan["rows_used"]))
    assert plan["flops_6nd"] <= budget, plan
    assert plan["rows_used"] <= max_rows, plan
    return plan


def _plan_ramp(cfg, budget, max_rows, n_train, n_backbone, max_tokens_by_flops, max_tokens_by_rows, target_tokens,
               attn_flops_per_seq) -> dict:
    B1, B2 = cfg.global_batch_rows, cfg.batch_ramp_rows
    target_rows = target_tokens // BLOCK
    full = ramp_steps(dataclasses.replace(cfg, steps=0), target_rows)
    steps1, steps2 = ramp_steps(cfg, target_rows)
    rows_used = steps1 * B1 + steps2 * B2
    assert steps1 > 0 and steps2 > 0 and rows_used <= target_rows, \
        f"ramp {steps1}x{B1} + {steps2}x{B2} rows does not fit {target_rows} rows"
    tokens = rows_used * BLOCK
    plan = {
        "flop_budget": budget, "max_rows": max_rows, "max_tokens_by_flops": max_tokens_by_flops,
        "max_tokens_by_rows": max_tokens_by_rows, "target_tokens": target_tokens,
        "limited_by": "flops" if max_tokens_by_flops < max_tokens_by_rows else "rows",
        "total_steps": steps1 + steps2, "full_steps": sum(full), "rows_used": rows_used,
        "tokens": tokens, "flops_6nd": 6 * n_train * tokens, "flops_6nd_backbone": 6 * n_backbone * tokens,
        "flops_attn_causal": attn_flops_per_seq * (rows_used // (cfg.seq_len // BLOCK)),
        "ramp": {"B1": B1, "B2": B2, "steps1": steps1, "steps2": steps2, "rows1": steps1 * B1, "rows2": steps2 * B2},
    }
    plan["budget_fraction"] = plan["flops_6nd"] / budget
    assert plan["flops_6nd"] <= budget and rows_used <= max_rows, plan
    return plan


class StratumWeights:
    """Per-stratum loss weights w_s ** a(p) / E[w ** a(p)], E over the target tokens of the run's rows.

    a(p) = loss_weight_alpha_start until p = loss_weight_anneal_start_frac (p = fraction of the run's rows already
    consumed), then linear to loss_weight_alpha_end at p = 1. The normalisation keeps the expected loss scale at 1.
    max_distinct_rows > 0: the expectation is over the rows the run consumes, [0, rows_used) % len(row_stratum).
    """

    def __init__(self, cfg: TrainConfig, row_stratum: torch.Tensor, rows_used: int | None = None):
        assert set(cfg.loss_weight_table) == set(STRATA), f"loss_weight_table needs exactly {STRATA}"
        self.cfg = cfg
        self.w = torch.tensor([float(cfg.loss_weight_table[s]) for s in STRATA], dtype=torch.float64)
        assert (self.w > 0).all(), "stratum weights must be positive"
        if cfg.max_distinct_rows > 0 and rows_used is not None:
            row_stratum = row_stratum[torch.arange(rows_used) % len(row_stratum)]
        self.freq = torch.bincount(row_stratum.long(), minlength=len(STRATA)).double() / len(row_stratum)
        assert 0.0 <= cfg.loss_weight_anneal_start_frac < 1.0

    def alpha(self, p: float) -> float:
        c = self.cfg
        if p < c.loss_weight_anneal_start_frac:
            return c.loss_weight_alpha_start
        t = (p - c.loss_weight_anneal_start_frac) / (1.0 - c.loss_weight_anneal_start_frac)
        return c.loss_weight_alpha_start + (c.loss_weight_alpha_end - c.loss_weight_alpha_start) * min(t, 1.0)

    def table(self, p: float) -> torch.Tensor:
        wa = self.w ** self.alpha(p)
        return (wa / (self.freq * wa).sum()).float()


def stratum_lang_weights(cfg: TrainConfig, alpha: float, beta: float, wiki: float) -> torch.Tensor:
    """Unnormalised per-stratum weights [8] (STRATA order lang * 2 + source): (Q_l / P_l) ** alpha *
    (R_es / R_l) ** beta, times wiki on the wiki strata."""
    q, pr, r = (torch.tensor([float(v) for v in x], dtype=torch.float64)
                for x in (cfg.loss_weight_lang_q, cfg.loss_weight_lang_p, cfg.loss_weight_lang_bpt))
    assert len(q) == len(pr) == len(r) == len(STRATA) // 2 and (q > 0).all() and (pr > 0).all() and (r > 0).all()
    lang = (q / pr) ** alpha * (r[0] / r) ** beta
    return torch.stack([lang, lang * wiki], dim=-1).reshape(-1)


class StratumInterpWeights:
    """v7 loss_weight_mode="stratum_interp": per-stratum loss weights interpolated linearly in p (fraction of the run's
    rows already consumed) between the knot vectors w_k = stratum_lang_weights(alpha_k, beta_k, wiki_k) / E[w_k]
    (E = sum_s freq_s w_k[s]), with the uniform vector (all 1) at p = 0 and the last knot's vector after it.
    freq = stratum shares of the loaded rows (loader.stratum: the distinct rows with max_distinct_rows). Every knot
    vector and every interpolation has sum_s freq_s w_s = 1."""

    def __init__(self, cfg: TrainConfig, row_stratum: torch.Tensor):
        knots = [tuple(map(float, k)) for k in cfg.loss_weight_phases]
        assert knots and all(len(k) == 4 for k in knots), "loss_weight_phases: [[p, alpha, beta, wiki], ...]"
        assert all(0.0 < k[0] <= 1.0 for k in knots) and all(a[0] <= b[0] for a, b in zip(knots, knots[1:])), \
            "loss_weight_phases p must be sorted in (0, 1]"
        self.freq = torch.bincount(row_stratum.long(), minlength=len(STRATA)).double() / len(row_stratum)
        self.ps = [0.0] + [k[0] for k in knots]
        self.vecs = [torch.ones(len(STRATA), dtype=torch.float64)]
        for _, a, b, wk in knots:
            w = stratum_lang_weights(cfg, a, b, wk)
            self.vecs.append(w / (self.freq * w).sum())

    def table(self, p: float) -> torch.Tensor:
        return torch.tensor(interp_knots(self.ps, [v.tolist() for v in self.vecs], p), dtype=torch.float64).float()


def router_weight_table(cfg: TrainConfig, row_stratum: torch.Tensor) -> torch.Tensor:
    """v7 per-stratum MoE balance weights [8]: stratum_lang_weights(router_weight_*) / E over the loaded rows."""
    freq = torch.bincount(row_stratum.long(), minlength=len(STRATA)).double() / len(row_stratum)
    w = stratum_lang_weights(cfg, cfg.router_weight_alpha, cfg.router_weight_beta, cfg.router_weight_wiki)
    return (w / (freq * w).sum()).float()


# flop_target: the phrase gate adds FLOPs per token; the fork raises the target just enough to keep the same plan
# (total steps), still under flop_budget. The audit then charges the phrase gate on every step, prefix included
# (an upper bound on the FLOPs the fork really executes).
FORK_FIELDS = {"ng_joint_phrase", "fork_from", "out", "save_every", "flop_target"}


def fork_state(model, opt, ema, state: dict, cfg, total: int) -> tuple:
    """[B-late] Continue a run from its resume.pt with the phrase gate added. Same config except FORK_FIELDS, same
    plan (total steps), same step and data order. The new parameters are only the phrase gate (phrase_gate.*): it
    starts from its prior (zero last layer, as pg_posthoc init_gates), with a fresh AdamW state, and its EMA shadow
    starts from its current value. Returns (step, elapsed, hf_parity, hf_parity_ema)."""
    saved, current = state["config"], dataclasses.asdict(cfg)
    assert state["total"] == total, "the fork keeps the plan of the run"
    diff = {k for k in set(saved) | set(current) if saved.get(k) != current.get(k) and
            not (isinstance(saved.get(k), (list, tuple)) and list(saved.get(k)) == list(current.get(k) or []))}
    assert diff <= FORK_FIELDS, f"fork: config differs in {sorted(diff - FORK_FIELDS)}"
    assert cfg.ng_joint_phrase and not saved.get("ng_joint_phrase"), "a fork adds the phrase gate"
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    assert not unexpected and missing and all(k.startswith("phrase_gate.") for k in missing), (missing, unexpected)
    new = {id(p) for p in model.phrase_gate.parameters()}
    # optimizer: same groups in the same order; the phrase parameters are appended to one group (gates)
    old_sd, cur_sd = state["opt"], opt.state_dict()
    assert len(old_sd["param_groups"]) == len(cur_sd["param_groups"])
    flat = [p for g in opt.param_groups for p in g["params"]]
    remap, state_out, i_old = {}, {}, 0
    groups = []
    for g_old, g_cur, g_live in zip(old_sd["param_groups"], cur_sd["param_groups"], opt.param_groups):
        kept = [i for i, p in zip(g_cur["params"], g_live["params"]) if id(p) not in new]
        assert len(kept) == len(g_old["params"]), "fork: optimizer groups differ beyond the phrase gate"
        for i_new, i_o in zip(kept, g_old["params"]):
            remap[i_o] = i_new
        groups.append({**g_old, "params": g_cur["params"]})
        i_old += len(g_old["params"])
    for i_o, s in old_sd["state"].items():
        state_out[remap[i_o]] = s
    assert len(flat) == len(remap) + len(new)
    opt.load_state_dict({"state": state_out, "param_groups": groups})
    if ema is not None:
        old = dict(zip(state["ema"]["names"] + state["ema"].get("buffer_names", []), state["ema"]["shadow"]))
        assert set(old) == set(ema.names + ema.buffer_names) - {n for n in ema.names if n.startswith("phrase_gate.")}
        for name, s in zip(ema.names + ema.buffer_names, ema.shadow):
            if name in old:
                s.copy_(old[name])
        ema.decay, ema.updates = state["ema"]["decay"], state["ema"]["updates"]
    assert state.get("tail_ema") is None, "fork: tail EMA not supported"
    return state["step"], state["elapsed"], state.get("hf_parity"), state.get("hf_parity_ema")


def config_matches(saved: dict, current: dict) -> bool:
    """resume.pt check; fields added after the resume.pt was written must be at their defaults.
    Tuples and lists compare equal (config.json stores tuples as lists)."""
    def norm(v):
        return list(v) if isinstance(v, tuple) else v
    defaults = {f.name: f.default if f.default is not dataclasses.MISSING else f.default_factory()
                for f in dataclasses.fields(TrainConfig)}
    if not set(saved) <= set(current):
        return False
    return all(norm(current[k]) == norm(defaults[k]) for k in set(current) - set(saved)) and \
        all(norm(saved[k]) == norm(current[k]) for k in saved)


def batch_segments(cfg: TrainConfig, x, run_id):
    if cfg.doc_mask:
        return compute_doc_mask_ids(x, cfg.eos_id, run_id)
    if run_id is not None:
        return compute_run_ids(run_id)
    return None, None


def soup_steps(cfg: TrainConfig, total: int) -> set:
    """Optimizer steps (completed-step counts) at which soup_<step>.pt snapshots are saved (soup_save_fracs)."""
    return {max(1, min(total, round(f * total))) for f in cfg.soup_save_fracs}


def save_soup(model, path: Path) -> None:
    """Checkpoint-soup snapshot for eval_soup.py: floating parameters in bf16, buffers in their own dtype (a bf16 cast
    would corrupt the int64 id maps and round the fp32 routing biases). Written to <name>.pt.tmp, then renamed, so
    an S3 sync never uploads a partial file."""
    params = {n for n, _ in model.named_parameters()}
    sd = {k: v.detach().to("cpu", torch.bfloat16) if k in params and v.is_floating_point() else v.detach().cpu().clone()
          for k, v in model.state_dict().items()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(sd, tmp)
    try:
        tmp.chmod(0o666)
    except OSError:
        pass
    os.replace(tmp, path)


def save_flops_audit(cfg: TrainConfig, model, plan: dict) -> dict:
    """Writes <out>/flops_audit.json: the plan's audit, plus a FlopCounterMode cross-check (flops_crosscheck)."""
    from pg_trainer import flops_audit as fa
    rec = {"audit": plan["flops_audit"], "plan": {k: v for k, v in plan.items() if k != "flops_audit"},
           "params": model.count_params()}
    if cfg.flops_crosscheck:
        rec["flop_counter_crosscheck"] = fa.flop_counter_crosscheck(model.net)
        print("flop_counter_crosscheck", {k: v for k, v in rec["flop_counter_crosscheck"].items() if k != "by_op"},
              flush=True)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "flops_audit.json"
    path.write_text(json.dumps(rec, indent=1) + "\n")
    try:
        path.chmod(0o666)
    except OSError:
        pass
    return rec


def main(argv=None):
    cfg = parse_config(argv)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    main_rank = rank == 0
    k = cfg.seq_len // BLOCK
    assert cfg.seq_len % BLOCK == 0 and (cfg.data_mode == "batch_stitch" or k == 1)
    assert cfg.global_batch_rows % k == 0 and (cfg.global_batch_rows // k) % world == 0
    assert cfg.batch_ramp_rows % k == 0 and (cfg.batch_ramp_rows // k) % world == 0
    assert cfg.loss_weight_mode in ("uniform", "stratum", "stratum_interp"), cfg.loss_weight_mode
    assert cfg.loss_weight_mode == "stratum" or not cfg.loss_weight_table, "loss_weight_table needs mode 'stratum'"
    assert cfg.loss_weight_mode == "stratum_interp" or not cfg.loss_weight_phases, \
        "loss_weight_phases needs mode 'stratum_interp'"
    assert cfg.arch == "golfo_ultra" or not (router_weighting(cfg) or cfg.dropout_schedule or cfg.z_loss_cooldown_half
                                             or cfg.bias_taper_start_frac), \
        "router_weight_* / dropout_schedule / z_loss_cooldown_half / bias_taper_start_frac are golfo_ultra options"
    assert cfg.ademamix_alpha >= 0 and 0.0 < cfg.ademamix_beta3 < 1.0 and 0.0 < cfg.ademamix_warmup_frac <= 1.0
    assert not (cfg.scalar_wd_to_one and cfg.qk_gain != 1.0), "scalar_wd_to_one would decay the q_norm gain to 1"
    assert all(0.0 < f <= 1.0 for f in cfg.soup_save_fracs), "soup_save_fracs must be in (0, 1]"
    assert not cfg.expert_token_scale or cfg.arch == "golfo_ultra", "expert_token_scale is a golfo_ultra option"
    assert cfg.arch == "golfo_ultra" or not (cfg.optim_grouping_v8 or cfg.router_keep_aux_after_freeze or
                                             cfg.ema_include_router_bias), \
        "optim_grouping_v8 / router_keep_aux_after_freeze / ema_include_router_bias are golfo_ultra options"
    assert not (cfg.muon_w7_mode or cfg.decouple_muon_aspect_wd) or cfg.optimizer == "muon"
    assert not (cfg.ema_w7_warmup or cfg.ema_include_router_bias or cfg.export_raw_final) or cfg.ema_decay > 0, \
        "ema_w7_warmup / ema_include_router_bias / export_raw_final need ema_decay > 0"
    assert cfg.max_distinct_rows >= 0 and (cfg.max_distinct_rows == 0 or cfg.data_mode == "exact"), \
        "max_distinct_rows (multi-epoch wrap-around) needs data_mode=exact"
    eval_max_pos = cfg.eval_max_pos or cfg.seq_len

    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    if cfg.ng_joint:  # [memoria conjunta] before the optimizer, EMA and torch.compile see the model
        assert cfg.arch == "golfo_ultra" and world == 1 and cfg.data_mode == "exact" and cfg.max_distinct_rows
        assert cfg.ng_joint_offset == 0 or cfg.steps > 0, "ng_joint_offset is only for short smoke tests"
        model.enable_ng_joint(cfg.ng_joint_net_w, cfg.seed, phrase=cfg.ng_joint_phrase)
    assert cfg.ng_joint or not cfg.ng_joint_phrase, "ng_joint_phrase needs ng_joint"
    anchor = cfg.arch == "golfo_ultra" and cfg.gen_anchor_coef > 0
    if anchor:  # v6: register the lam buffer before the optimizer, EMA and torch.compile see the model
        model.net.enable_gen_anchor()
    rweighted = router_weighting(cfg)
    if rweighted:  # v7: buffers registered before the optimizer, EMA and torch.compile see the model
        model.enable_router_weights()
    if cfg.dropout_schedule:
        model.net.enable_dynamic_dropout()
    if cfg.z_loss_cooldown_half:
        model.net.enable_z_loss_scale()
    counts = model.count_params()
    golfo = cfg.arch == "golfo_ultra"
    if golfo:
        plan = plan_golfo_ultra(cfg, model, world)
        if main_rank:
            save_flops_audit(cfg, model, plan)
    else:
        plan = plan_budget(cfg, counts, model.attn_flops_per_seq(cfg.seq_len))
    if main_rank:
        shown = {k: v for k, v in plan.items() if k != "flops_audit"}
        print(json.dumps({"counts": counts, "plan": shown}, indent=1), flush=True)
    if cfg.dry_run:
        return plan
    total = plan["total_steps"]
    rows_at = make_rows_at(cfg, plan)
    weighted = cfg.loss_weight_mode in ("stratum", "stratum_interp")
    loader = ParquetStreamLoader(plan["rows_used"], mode=cfg.data_mode, target_seq_len=cfg.seq_len,
                                 load_meta=weighted or rweighted, max_distinct_rows=cfg.max_distinct_rows)
    if cfg.loss_weight_mode == "stratum_interp":  # v7
        weights = StratumInterpWeights(cfg, loader.stratum)
    else:
        weights = StratumWeights(cfg, loader.stratum, plan["rows_used"]) if weighted else None
    router_table = router_weight_table(cfg, loader.stratum) if rweighted else None
    tables = None
    if cfg.ng_joint:  # [memoria conjunta] every micro-batch must sit inside one tranche of the tables
        from pg_trainer.ng_joint import JointTables
        assert cfg.ng_joint_tramo % cfg.micro_rows == 0 and cfg.max_distinct_rows % cfg.micro_rows == 0
        mem_rows = loader.np_tokens
        if mem_rows.shape[0] < cfg.max_distinct_rows:  # short smoke test: the loader only read the rows it trains on
            assert cfg.steps > 0, "a full run reads the 500,000 distinct rows"
            mem_rows = ParquetStreamLoader(cfg.max_distinct_rows, load_meta=False,
                                           max_distinct_rows=cfg.max_distinct_rows).np_tokens
        tables = JointTables(mem_rows, device, cfg.ng_joint_tramo, cfg.max_distinct_rows, phrase=cfg.ng_joint_phrase)
    ng_acc = torch.zeros(2, device=device, dtype=torch.float64)  # [memoria conjunta] NLL with memory, memory mass

    opt = build_optimizer(model, cfg, distributed=False if world > 1 else None)
    sched = ScheduleController(opt, total, cfg)
    ema = None
    if cfg.ema_decay > 0:
        bias_bufs = tuple(n for n, _ in model.named_buffers() if n.endswith("expert_bias")) \
            if cfg.ema_include_router_bias else ()  # v8
        ema = ModelEMA(model, cfg.ema_decay, w7_warmup=cfg.ema_w7_warmup, buffers=bias_bufs) \
            if cfg.ema_w7_warmup or bias_bufs else ModelEMA(model, cfg.ema_decay)
    tail_start = max(int(total * cfg.tail_ema_start_frac), 1) if cfg.tail_ema_start_frac > 0 else None
    tail, parity_ema = None, None
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None) if world > 1 else None
    forward = ddp or model
    if cfg.compile and cuda:
        forward = torch.compile(forward)

    out = Path(cfg.out)
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1) + "\n")
    start, elapsed, parity, resume = 0, 0.0, None, out / "resume.pt"
    if not resume.exists() and cfg.fork_from:  # [B-late] first start of a fork; later restarts use its own resume.pt
        state = torch.load(cfg.fork_from, map_location="cpu", weights_only=False)
        start, elapsed, parity, parity_ema = fork_state(model, opt, ema, state, cfg, total)
        log_fork = {"bifurcacion": cfg.fork_from, "paso": start}
        print(log_fork, flush=True)
        del state
    elif resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["total"] == total and config_matches(state["config"], dataclasses.asdict(cfg)), \
            "resume.pt is from another run"
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        if state.get("tail_ema") is not None:
            tail = ModelEMA(model, cfg.tail_ema_decay, warmup=False)
            tail.load_state_dict(state["tail_ema"])
        start, elapsed, parity = state["step"], state["elapsed"], state.get("hf_parity")
        parity_ema = state.get("hf_parity_ema")
    cuts = checkpoint_steps(cfg, plan)
    soups = soup_steps(cfg, total)
    parity_cut = 100 if cfg.only_final_ckpt else 10
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if cuda else contextlib.nullcontext()
    n_mtp = cfg.mtp_num_heads
    acc = torch.zeros(2 + 2 * n_mtp, device=device, dtype=torch.float64)  # main sum/count, mtp sums/counts
    steps_in_window, t0, mark, grad_norm, moe_stats = 0, time.time(), time.time(), torch.zeros(()), None
    # golfo_ultra: w_gen, w_ptr, w_suf sums, tokens, then (induction heads / doc cache only) w_ind, w_cache sums
    mix_acc = torch.zeros(6, device=device, dtype=torch.float64)
    mix_ext = False
    token_scale = golfo and cfg.expert_token_scale
    freeze_step = int(total * cfg.bias_freeze_frac) if golfo else None

    def save_resume(done):
        tmp = resume.with_suffix(".pt.tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema.state_dict() if ema else None,
                    "step": done, "total": total, "elapsed": elapsed + time.time() - t0,
                    "config": dataclasses.asdict(cfg), "hf_parity": parity,
                    "tail_ema": tail.state_dict() if tail else None, "hf_parity_ema": parity_ema}, tmp)
        try:
            tmp.chmod(0o666)
        except OSError:
            pass
        os.replace(tmp, resume)

    for step in range(start, total):
        batch = loader.get_batch_rows(rows_at(step), rows_at(step + 1))
        x, y, run_id = batch["x"][rank::world], batch["y"][rank::world], batch["run_id"]
        run_id = run_id[rank::world] if run_id is not None else None
        sched_info = sched.apply(step)
        if "ramp" in plan and step >= plan["ramp"]["steps1"] and cfg.batch_ramp_lr_scale != 1.0:
            for g in opt.param_groups:
                g["lr"] *= cfg.batch_ramp_lr_scale
            sched_info["lr_mult"] *= cfg.batch_ramp_lr_scale
        if golfo:
            model.set_aux_enabled(step < freeze_step or cfg.router_keep_aux_after_freeze)  # v8 keep-aux
        if anchor:  # v6 generator anchoring, linear decay to 0 at gen_anchor_end_frac of the run
            sched_info["gen_anchor_lam"] = gen_anchor_lam(cfg, step, total)
            model.set_gen_anchor(sched_info["gen_anchor_lam"])
        if weights is not None:
            if cfg.loss_weight_mode == "stratum":
                sched_info["loss_alpha"] = weights.alpha(rows_at(step) / plan["rows_used"])
            w_tok = weights.table(rows_at(step) / plan["rows_used"])[batch["stratum"]][rank::world]
        if router_table is not None:  # v7 per-token MoE balance weights
            r_tok = router_table[batch["stratum"]][rank::world]
        if cfg.dropout_schedule:  # v7: in-place buffer update (no recompile)
            sched_info["dropout"] = dropout_rates(cfg, step / total)
            model.set_dropout_rates(*sched_info["dropout"])
        if cfg.z_loss_cooldown_half:
            sched_info["z_loss_scale"] = 1.0 - 0.5 * sched.cooldown_progress(step)
            model.set_z_loss_scale(sched_info["z_loss_scale"])
        micro = max(cfg.micro_rows // k, 1)
        n_chunks = math.ceil(x.shape[0] / micro)
        for i in range(n_chunks):
            sl = slice(i * micro, (i + 1) * micro)
            xb, yb = x[sl].to(device, non_blocking=True), y[sl].to(device, non_blocking=True)
            rb = run_id[sl].to(device) if run_id is not None else None
            seg, pos = batch_segments(cfg, xb, rb)
            masks = model.make_attn_masks(seg, xb.shape[1], device)
            sync = ddp.no_sync() if ddp is not None and i < n_chunks - 1 else contextlib.nullcontext()
            # [memoria conjunta] counts of this micro-batch from rows already seen, outside its own tranche
            ngk = {} if tables is None else {"ng": tables.lookup(xb, yb, rows_at(step) + i * micro + cfg.ng_joint_offset)}
            with sync:
                with autocast:
                    wb = w_tok[sl].to(device, non_blocking=True) if weights is not None else None
                    if router_table is not None:  # v7
                        res = forward(xb, yb, seg, pos, masks, wb, router_w=r_tok[sl].to(device, non_blocking=True),
                                      **ngk)
                    elif weights is None:
                        res = forward(xb, yb, seg, pos, masks, **ngk)
                    else:
                        res = forward(xb, yb, seg, pos, masks, wb, **ngk)
                    loss = res["main_sum"] + res.get("extra_sum", 0)
                    if n_mtp:
                        loss = loss + cfg.mtp_loss_weight / n_mtp * res["mtp_sums"].sum()
                (loss * world / batch["n_targets"]).backward()
            parts = [res.get("main_raw", res["main_sum"]).detach(), res["main_count"]]
            if n_mtp:
                parts += [res["mtp_sums"].detach(), res["mtp_counts"]]
            acc += torch.cat([p.reshape(-1).double() for p in parts])
            if "ng_raw" in res:
                ng_acc += torch.stack((res["ng_raw"], res["ng_use"])).double()
            if "mix_sum" in res:
                mix_acc[:3] += res["mix_sum"].double()
                mix_acc[3] += res["main_count"].double()
            if "mix_sum_ext" in res:
                mix_acc[4:] += res["mix_sum_ext"].double()
                mix_ext = True
        if cfg.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if token_scale:  # per-expert Muon update scales from this step's routed-token counts (before the bias update)
            opt.expert_update_scales = model.expert_token_scales()
        opt.step()
        if token_scale:
            opt.expert_update_scales = None
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)
        if hasattr(model, "update_expert_biases"):
            taper = bias_speed_factor(cfg, step, total) if golfo else 1.0  # v7 bias taper (1.0 when off)
            if golfo and step >= freeze_step:  # frozen: measure routing health only
                moe_stats = model.update_expert_biases(speed=0.0)
            elif cfg.bias_decay_with_lr:
                moe_stats = model.update_expert_biases(
                    speed=model.config.bias_update_speed * sched_info["lr_mult"] * taper)
            elif cfg.bias_taper_start_frac > 0:
                moe_stats = model.update_expert_biases(speed=model.config.bias_update_speed * taper)
            else:
                moe_stats = model.update_expert_biases()
            if cfg.bias_taper_start_frac > 0:
                moe_stats["moe/bias_speed_mult"] = taper

        done, steps_in_window = step + 1, steps_in_window + 1
        if tail_start is not None:
            if done == tail_start:
                tail = ModelEMA(model, cfg.tail_ema_decay, warmup=False)
            elif tail is not None:
                tail.update(model)
        if done % cfg.log_every == 0 or done == total:
            stats = acc.clone()
            if world > 1:
                dist.all_reduce(stats)
            stats = stats.tolist()
            loss_main = stats[0] / stats[1]
            if not math.isfinite(loss_main):
                raise RuntimeError(f"non-finite loss at step {done}")
            tps = (rows_at(done) - rows_at(done - steps_in_window)) * BLOCK / (time.time() - mark)
            line = {"paso": done, "tokens": rows_at(done) * BLOCK, "perdida": round(loss_main, 4),
                    "lr": sched_info["lr_mult"], "muon_momentum": sched_info["muon_momentum"],
                    "muon_wd": sched_info["muon_wd"], "grad_norm": round(float(grad_norm), 4),
                    "tokens_por_s": round(tps)}
            for j in range(n_mtp):
                line[f"perdida_mtp{j + 1}"] = round(stats[2 + j] / max(stats[2 + n_mtp + j], 1), 4)
            if tables is not None:  # [memoria conjunta] NLL of the network mixed with the memory, same targets
                line["perdida_memoria"] = round(float(ng_acc[0]) / stats[1], 4)
                line["uso_memoria"] = round(float(ng_acc[1]) / stats[1], 4)
                line["tabla"] = tables.name or "-"
                ng_acc.zero_()
            if moe_stats:
                line.update(moe_stats)
            if golfo and mix_acc[3] > 0:
                mix = mix_acc.clone()
                if world > 1:
                    dist.all_reduce(mix)
                line.update({f"mix/w_{n}": round(float(mix[i] / mix[3]), 4) for i, n in enumerate(("gen", "ptr", "suf"))})
                if mix_ext:  # parts of w_suf (induction heads) and w_ptr (document cache)
                    line.update({"mix/w_ind": round(float(mix[4] / mix[3]), 4),
                                 "mix/w_cache": round(float(mix[5] / mix[3]), 4)})
                line["moe/bias_frozen"] = done > freeze_step
                mix_acc.zero_()
            if "ramp" in plan:
                line["batch_rows"] = rows_at(done) - rows_at(done - 1)
            if "loss_alpha" in sched_info:  # "stratum" mode only (stratum_interp has no single alpha)
                line["loss_alpha"] = round(sched_info["loss_alpha"], 4)
            if anchor:
                line["gen_anchor_lam"] = round(sched_info["gen_anchor_lam"], 6)
            if cfg.dropout_schedule:  # v7
                line.update({f"drop/{n}": round(v, 5) for n, v in zip(("lex", "whole_table", "resid", "routed"),
                                                                      sched_info["dropout"])})
            if cfg.z_loss_cooldown_half:
                line["z_loss_scale"] = round(sched_info["z_loss_scale"], 5)
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            acc.zero_()
            steps_in_window, mark = 0, time.time()
        if done in soups and main_rank:
            save_soup(model, out / f"soup_{done:06d}.pt")
        if done in cuts and main_rank and (not cfg.only_final_ckpt or cuts[done] == 100):
            ckpt = out / f"ck_{cuts[done]:03d}"
            with ema.applied(model) if ema is not None else contextlib.nullcontext():
                export_model_hf(model, ckpt, eval_max_pos, cfg.rope_scaling)
                if cuts[done] == parity_cut:
                    sample = loader.rows(0, 2)[:, : min(eval_max_pos, BLOCK)]
                    parity = verify_hf_parity(model, ckpt, sample, tol=cfg.parity_tol)
                    print("hf_parity", parity, flush=True)
            if cuts[done] == 100 and ema is not None and cfg.export_raw_final:  # v8: the raw (non-EMA) weights
                export_model_hf(model, out / "ck_100_raw", eval_max_pos, cfg.rope_scaling)
                print("checkpoint", out / "ck_100_raw", flush=True)
            if cuts[done] == 100 and tail is not None:
                ck_ema = out / "ck_100_ema"
                with tail.applied(model):
                    export_model_hf(model, ck_ema, eval_max_pos, cfg.rope_scaling)
                    sample = loader.rows(0, 2)[:, : min(eval_max_pos, BLOCK)]
                    parity_ema = verify_hf_parity(model, ck_ema, sample, tol=cfg.parity_tol)
                print("checkpoint", ck_ema, "hf_parity_ema", parity_ema, flush=True)
            save_resume(done)
            print("checkpoint", ckpt, flush=True)
        elif cfg.save_every and done % cfg.save_every == 0 and main_rank:
            save_resume(done)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = plan["tokens"]
        summary = {
            "etapa": cfg.stage, "parcial": bool(cfg.steps), "semilla": cfg.seed, "parametros": counts["n_active_train"],
            "tokens": tokens, "flops_6nd": plan["flops_6nd"], "gpus": world,
            "gpu": torch.cuda.get_device_name() if cuda else "cpu", "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 2), "tokens_por_s": round(tokens / seconds),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0.0,
            "dataset": DATASET, "revision": REVISION, "torch": torch.__version__,
            "arch": cfg.arch, "params": counts, "plan": plan, "flops_6nd_backbone": plan["flops_6nd_backbone"],
            "flops_attn_causal": plan["flops_attn_causal"], "data_mode": cfg.data_mode, "seq_len": cfg.seq_len,
            "doc_mask": cfg.doc_mask, "eval_max_pos": eval_max_pos, "ema_decay": cfg.ema_decay,
            "hf_parity": parity, "config": dataclasses.asdict(cfg),
        }
        if parity_ema is not None:
            summary["hf_parity_ema"] = parity_ema
        if golfo:
            summary["flops_total_executed"] = plan["flops_total_executed"]
        if tables is not None:
            summary["memoria_conjunta"] = {"tablas": tables.built, "peso_red": cfg.ng_joint_net_w,
                                           "tramo": cfg.ng_joint_tramo, "frases": cfg.ng_joint_phrase}
        summary.update(row_usage(cfg, plan["rows_used"]))
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()
    return plan


if __name__ == "__main__":
    main()
