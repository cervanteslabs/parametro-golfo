#!/usr/bin/env python3
"""Entrenador de referencia en PyTorch estandar para LexicalCopyMoE Gen-8 (Minigolfo).

Reproduce la arquitectura y matematica exacta de `lexical-copy-moe-gen8` (`gen8_m2_clean_full_s101`):
- 16 capas MoE-128 top-6 + 1 compartido con puerta (`d=448`, `h_moe=144`, `h_shared=448`, `GQA 6/2`, `hd=64`)
- Activacion Spline-KAN cuadratica C1 de 7 nudos compartida por capa
- 3 modulos Engram en capas `[5, 11, 15]` (6 tablas coprimas 32d + RMSNorm + gate + conv k=4)
- Embeddings morfologicos `morph_embs` (`4 x 48d`: canon, pref3, suf3, suf4 + RMSNorm + proj + gate)
- Saltos de lectura `ReadoutSkip` desde capas `[5, 8, 12]` hacia `h`
- Memoria lexica causal `v6` (9 tablas coprimas de 96d + RMSNorm + gates) + proyeccion PLE rango 48 por capa
- Calendario `epoch_taper` de dropout (`0.08/0.02 -> 0.12/0.03 -> 0.03/0.00`), LagEmb, XSA, ROSA-0/ROSA-mid,
  CanonConv (`k=8`), Gated Attention, Value Residual, skips U-Net, `lm_head` desatado y calibracion logit
- Puntero de copia multicapa de 4 cabezas (32 buckets, freq causal, null key, pred key, lex bonus)
  + rama de sufijos `v5_dirichlet` (regularizador de entropia `0.005`) + z-loss `0.0001`
- Optimizador NorMuon (`NS=5` tronco y expertos, `CWD=0.02`) + DenseAdEMAMix (`alpha=3.0`) + AdamW
- Datos estrictos: primeras 500.000 filas sin barajar x 2,00 epocas (1.000.000 filas; 500.000 repetidas)
- Calendario WSD `1-sqrt` (`cooldown=0.60`, `warmup=0.015`, `min_lr=0.005`), balanceo MoE ponderado
  por idioma (`CausalLangRouterWeighter`) y EMA (`0.002`).

Ejemplo (prueba corta sintetica en CPU):
  python experimentos/lexical_copy_moe_gen8/train.py --pasos 2 --micro-batch 1 --lote 2 --dispositivo cpu --sintetico --salida /tmp/test_gen8
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from lang_router import CausalLangRouterWeighter
from modeling import LexicalCopyMoEConfig, LexicalCopyMoEModel
from normuon import NorMuonAdamW

RAIZ_REPO = Path(__file__).resolve().parents[2]
TOKENIZADOR_OFICIAL = RAIZ_REPO / "tokenizer" / "spanislm-16k-baseline"
DATASET_OFICIAL = "rubenfb23/parametro-golfo-train"
REVISION_DATOS = "afaac338583a34e7437504a26f2bfb12f7424285"
MAX_DISTINCT_ROWS = 500_000
CTX_LEN = 1000
BATCH_ROWS = 50
TOTAL_STEPS = 20_000
CORTES_OFICIALES = (
    (0.10, "ck_010"),
    (0.25, "ck_025"),
    (0.50, "ck_050"),
    (0.75, "ck_075"),
    (1.00, "ck_100"),
)


def build_gen8_config() -> LexicalCopyMoEConfig:
    return LexicalCopyMoEConfig(
        vocab_size=16384,
        hidden_size=448,
        num_hidden_layers=16,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=64,
        first_k_dense_replace=0,
        dense_intermediate_size=0,
        n_routed_experts=128,
        num_experts_per_tok=6,
        moe_intermediate_size=144,
        n_shared_experts=1,
        shared_intermediate_size=448,
        ffn_act="splinekan7",
        moe_aux_weight=0.005,
        moe_shared_gate=True,
        routed_scaling_factor=1.0,
        max_position_embeddings=CTX_LEN,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        eos_token_id=1,
        residual_init_scale=True,
        use_lexical_memory=True,
        lex_mode="v6",
        lex_v6_buckets=(
            262139, 262133, 262127, 262121, 262111, 262109, 262099, 262079, 262069,
        ),
        lexical_dim=96,
        lex_mid_inject=False,
        lex_ple_rank=48,
        lex_dropout=0.0,
        resid_dropout=0.0,
        engram_layers=(5, 11, 15),
        engram_buckets=(65521, 65519, 65497, 65479, 65449, 65447),
        engram_dim=32,
        engram_conv_k=4,
        engram_dropout=0.10,
        use_morph_emb=True,
        morph_dim=48,
        use_readout_skip=True,
        use_lag_emb=True,
        use_xsa=True,
        use_rosa_layer0=True,
        use_rosa_mid=True,
        use_doc_mask=True,
        use_copy_head=True,
        copy_dim=128,
        copy_heads=4,
        copy_dist_buckets=32,
        copy_null_key=True,
        copy_freq_bias=True,
        copy_multilayer=True,
        copy_pred_key=True,
        copy_lex_bonus=True,
        use_suffix_branch=True,
        suffix_mode="v5_dirichlet",
        suffix_entropy_weight=0.005,
        use_value_res=True,
        use_gated_attn=True,
        use_canon_conv=True,
        canon_kernel=8,
        use_unet_skips=True,
        untied_lm_head=True,
        z_loss_weight=0.0001,
        use_logit_calib=True,
    )


def compute_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    cooldown_start_ratio: float = 0.60,
    min_lr_ratio: float = 0.005,
) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    cooldown_start = int(total_steps * cooldown_start_ratio)
    if step < cooldown_start:
        return 1.0
    prog = min(1.0, (step - cooldown_start) / max(1, total_steps - cooldown_start))
    return min_lr_ratio + (1.0 - min_lr_ratio) * max(0.0, 1.0 - math.sqrt(prog))


def compute_moe_gamma(
    step_1idx: int, total_steps: int, gamma_init: float = 0.005, freeze_ratio: float = 0.90
) -> float:
    frac = step_1idx / max(1, total_steps)
    if frac <= 0.70:
        return gamma_init
    if frac >= freeze_ratio:
        return 0.0
    span = max(1e-6, freeze_ratio - 0.70)
    return gamma_init * (freeze_ratio - frac) / span


class ModelEMA:
    """Media movil exponencial en FP32 solo sobre parametros entrenables."""

    def __init__(self, model: torch.nn.Module, min_decay: float = 0.002) -> None:
        self.min_decay = float(min_decay)
        self.shadow = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step_1idx: int) -> None:
        alpha = max(1.0 / max(1, step_1idx), self.min_decay)
        for name, p in model.named_parameters():
            s = self.shadow.get(name)
            if s is not None:
                s.lerp_(p.detach().float(), alpha)

    @contextlib.contextmanager
    def apply_to(self, model: torch.nn.Module):
        backups = {}
        try:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    s = self.shadow.get(name)
                    if s is not None:
                        backups[name] = p.detach().clone()
                        p.data.copy_(s.to(device=p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backups:
                        p.data.copy_(backups[name])


def _iter_rows_hf_strict_500k(revision: str = REVISION_DATOS, max_rows: int = MAX_DISTINCT_ROWS):
    """Itera estrictamente sobre las primeras `max_rows` filas en orden y vuelve a empezar."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_OFICIAL, split="train", streaming=True, revision=revision)
    cache: list[np.ndarray] = []
    for row in ds.take(max_rows):
        arr = np.asarray(row["tokens"], dtype=np.int64)
        cache.append(arr)
        yield arr
    if not cache:
        raise RuntimeError("No se recibieron filas del dataset")
    idx = 0
    n = len(cache)
    while True:
        yield cache[idx]
        idx = (idx + 1) % n


def _iter_rows_synthetic(vocab_size: int, seed: int):
    rng = np.random.default_rng(seed)
    while True:
        row = rng.integers(11, vocab_size, size=CTX_LEN + 1, dtype=np.int64)
        row[CTX_LEN // 2] = 1
        yield row


def next_batch(row_iter, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = np.stack([next(row_iter) for _ in range(batch_size)], axis=0)
    t = torch.from_numpy(rows).to(device=device, dtype=torch.long)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--lote", type=int, default=BATCH_ROWS)
    ap.add_argument("--pasos", type=int, default=TOTAL_STEPS)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--tokenizador", type=Path, default=TOKENIZADOR_OFICIAL)
    ap.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--sintetico", action="store_true", help="Usa filas sinteticas para smoke test")
    ap.add_argument("--sin-checkpoints", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.micro_batch <= 0 or args.lote % args.micro_batch != 0:
        raise ValueError("--micro-batch debe dividir a --lote")

    random.seed(args.semilla)
    np.random.seed(args.semilla)
    torch.manual_seed(args.semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.semilla)

    if args.dispositivo == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.dispositivo)

    cfg = build_gen8_config()
    model = LexicalCopyMoEModel(cfg, tokenizer_dir=args.tokenizador).to(device)
    model.train()

    lang_weighter = CausalLangRouterWeighter(
        tokenizer_dir=args.tokenizador,
        vocab_size=cfg.vocab_size,
        eos_token_id=cfg.eos_token_id,
    ).to(device)

    opt = NorMuonAdamW(
        model,
        muon_lr=0.016,
        muon_wd=0.02,
        embed_lr=0.009,
        embed_wd=0.0,
        lex_lr=0.008,
        lex_wd=0.03,
        head_lr=0.0018,
        head_wd=0.02,
        norm_lr=0.0015,
        router_lr=0.0015,
        ns_steps=5,
        expert_ns_steps=5,
        use_cwd=True,
        split_qkv=True,
        decoupled_clip=True,
        use_ademamix_dense=True,
        ademamix_alpha=3.0,
        ademamix_beta2=0.999,
        ademamix_beta3=0.995,
        ademamix_t_warmup=2500,
    )
    ema = ModelEMA(model, min_decay=0.002)

    acct = model.param_and_flops_accounting(CTX_LEN)
    ns_per_step = opt.ns_flops_per_step()
    total_rows = args.pasos * args.lote
    distinct_rows = min(total_rows, MAX_DISTINCT_ROWS)
    filas_repetidas = max(0, total_rows - MAX_DISTINCT_ROWS)
    total_tokens = total_rows * CTX_LEN
    print(
        json.dumps(
            {
                "total_params": acct["total_params"],
                "active_params": acct["active_params"],
                "tokens": total_tokens,
                "distinct_rows": distinct_rows,
                "filas_repetidas": filas_repetidas,
                "flops_6nd": acct["flops_6n_per_tok"] * total_tokens,
                "flops_ftri": acct["flops_ftri_per_tok"] * total_tokens,
                "flops_ns": ns_per_step * args.pasos,
                "flops_ftri_mas_ns": acct["flops_ftri_per_tok"] * total_tokens + ns_per_step * args.pasos,
            },
            indent=2,
        ),
        flush=True,
    )

    grad_accum = args.lote // args.micro_batch
    warmup_steps = max(1, int(args.pasos * 0.015))
    milestone_map = {max(1, round(args.pasos * f)): name for f, name in CORTES_OFICIALES}
    row_iter = (
        _iter_rows_synthetic(cfg.vocab_size, args.semilla)
        if args.sintetico
        else _iter_rows_hf_strict_500k(REVISION_DATOS, MAX_DISTINCT_ROWS)
    )
    use_bf16 = device.type == "cuda"

    args.salida.mkdir(parents=True, exist_ok=True)
    for step in range(args.pasos):
        prog = step / max(1, args.pasos)
        ep1_end = min(0.85, float(MAX_DISTINCT_ROWS) / max(1.0, float(args.pasos * args.lote)))
        if prog < ep1_end:
            model.set_dropout_probs(0.08, 0.02, 0.08)
        elif prog < 0.88:
            model.set_dropout_probs(0.12, 0.03, 0.12)
        else:
            t_dp = min(1.0, (prog - 0.88) / 0.12)
            lex_p = round(0.12 + (0.03 - 0.12) * t_dp, 5)
            res_p = round(0.03 + (0.00 - 0.03) * t_dp, 5)
            model.set_dropout_probs(lex_p, res_p, lex_p)
        lr_scale = compute_lr_scale(step, args.pasos, warmup_steps)
        opt.set_lr_scale(lr_scale)
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        z_loss_scale = 0.5 if step >= int(args.pasos * 0.60) else 1.0
        for _ in range(grad_accum):
            x, y = next_batch(row_iter, args.micro_batch, device)
            rw = lang_weighter(x)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with amp_ctx:
                loss = model(x, targets=y, router_weights=rw, z_loss_scale=z_loss_scale) / grad_accum
            loss.backward()
            step_loss += float(loss.detach().item())

        opt.clip_grads(1.0)
        opt.step()
        gamma = compute_moe_gamma(step + 1, args.pasos)
        model.finalize_moe_step(gamma=gamma, center_bias=True)
        ema.update(model, step + 1)

        if (step + 1) == 1 or (step + 1) % 250 == 0 or (step + 1) == args.pasos:
            print(f"paso {step + 1}/{args.pasos} | loss={step_loss:.4f} | lr_scale={lr_scale:.4f}", flush=True)

        if not args.sin_checkpoints and (step + 1) in milestone_map:
            cut_name = milestone_map[step + 1]
            with ema.apply_to(model):
                model.export_hf(args.salida / cut_name, args.tokenizador, dtype=torch.bfloat16)


if __name__ == "__main__":
    main()
