"""Official Minigolfo trainer for DPC-KAN-Picaro (seed 101, 5 checkpoints, EMA 0.005, full diagnostics)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from .audit import LIMIT_MINIGOLFO, T, audit_config
from .data_utils import (
    DATASET_REPO,
    DATASET_REV,
    SHARD0_SHA256,
    TOK_SHA256,
    compute_row_weights,
    load_minigolfo_shard0,
)
from .modeling_dpc_kan_picaro import DPCKanPicaroForCausalLM, rms_norm, spline7
from .optim_dpc_kan_picaro import FusedOptim
from .recipes import get_recipe

DEFAULT_OUT = Path("resultados/dpc_kan_picaro/s101")
TOK_PATH = Path("tokenizer/spanislm-16k-baseline/tokenizer.json")


@torch.no_grad()
def collect_diagnostics(net: DPCKanPicaroForCausalLM, sample_ids: torch.Tensor) -> dict:
    """Collect SplineKAN curve stats, DPCNet Branch A/B health, and L0 ROSA trigram coverage & |g|."""
    diag: dict = {}
    # 1) SplineKAN curves (PR #89)
    coeffs = [layer.ffn.coeff.detach().cpu() for layer in net.layers if layer.ffn.coeff is not None]
    if coeffs:
        c = torch.cat(coeffs, dim=1)
        grid = torch.linspace(-4, 4, 81)[:, None]
        delta = spline7(grid, c) - grid.relu().square()
        diag["splinekan"] = {
            "num_curves": int(c.size(1)),
            "curve_rmse_vs_relu2": float(delta.square().mean().sqrt().item()),
            "extra_knot_rmse": float(
                (spline7(grid, c) - spline7(grid, torch.cat([c[:3], torch.zeros_like(c[3:])])))
                .square()
                .mean()
                .sqrt()
                .item()
            ),
            "coeff_mean": [round(x, 4) for x in c.mean(1).tolist()],
            "coeff_std": [round(x, 4) for x in c.std(1).tolist()],
        }

    # 2) DPCNet Branch A decay half-lives & Branch B retention
    dpc_layers = [(i, layer.dpc) for i, layer in enumerate(net.layers) if layer.is_dpc]
    if dpc_layers:
        half_slow, half_fast = [], []
        for _, dpc in dpc_layers:
            b = dpc.product.gate.bias[2::3].detach().float()
            u = torch.nn.functional.softplus(b)
            lam = u / (1.0 + u)
            hl = math.log(2.0) / lam.clamp_min(1e-6)
            half_slow.append(float(hl.max().item()))
            half_fast.append(float(hl.min().item()))
        diag["dpcnet"] = {
            "num_dpc_layers": len(dpc_layers),
            "dpc_layer_indices": [i for i, _ in dpc_layers],
            "branch_a_bias_half_slow_mean": round(float(np.mean(half_slow)), 2),
            "branch_a_bias_half_fast_mean": round(float(np.mean(half_fast)), 2),
        }

    # 3) L0 ROSA trigram coverage and |g| on sample rows
    tri_layers = [(i, layer) for i, layer in enumerate(net.layers) if layer.trigram is not None]
    if tri_layers:
        ids = sample_ids.to(next(net.parameters()).device)
        eos = net.config.eos_token_id
        doc = (ids == eos).cumsum(-1)
        tok_e = rms_norm(net.tokens(ids))
        i0, layer0 = tri_layers[0]
        g = (
            layer0.trigram.cap
            * torch.nn.functional.linear(
                tok_e.float(), layer0.trigram.gate.weight.float(), layer0.trigram.gate.bias.float()
            )
            .tanh()
            .squeeze(-1)
        )
        # Check exact trigram hit rate within doc
        b, t = ids.shape
        hits = 0
        total_pos = b * max(1, t - 3)
        for bi in range(b):
            seq = ids[bi].tolist()
            dseq = doc[bi].tolist()
            seen = {}
            for pos in range(2, t):
                if dseq[pos - 2] == dseq[pos]:
                    key = (dseq[pos], seq[pos - 2], seq[pos - 1], seq[pos])
                    if pos >= 3 and key in seen and (pos - seen[key]) <= layer0.trigram.window:
                        hits += 1
                    seen[key] = pos
        diag["rosa_trigram"] = {
            "layer": i0,
            "intra_doc_coverage_pct": round(100.0 * hits / max(1, total_pos), 2),
            "gate_abs_mean": round(float(g.abs().mean().item()), 4),
            "gate_weight_norm": round(float(layer0.trigram.gate.weight.norm().item()), 4),
        }
    return diag


def save_hf_checkpoint(net: DPCKanPicaroForCausalLM, state_dict: dict, dst: Path):
    assert hashlib.sha256(TOK_PATH.read_bytes()).hexdigest() == TOK_SHA256
    tmp = dst.with_name("." + dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    PreTrainedTokenizerFast(
        tokenizer_file=str(TOK_PATH),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(tmp)
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def run_minigolfo(
    recipe_name: str = "dpc2_kan_rosa",
    out_dir: Path = DEFAULT_OUT,
    data_dir: Path = Path("datos"),
    max_steps_override: int | None = None,
    no_compile: bool = False,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg, hp = get_recipe(recipe_name)
    batch = hp["batch"]
    micro = hp["micro"]
    assert batch % micro == 0

    torch.manual_seed(hp["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(hp["seed"])

    net = DPCKanPicaroForCausalLM(cfg).to(device).train()
    warmup = max(1, round(30 * (25.0 / batch)))
    ramp = max(1, round(1000 * (25.0 / batch)))
    opt = FusedOptim(
        net,
        batch=batch,
        lr_muon=hp["lr_muon"],
        lr_tokens=hp["lr_tokens"],
        lr_pairs=hp["lr_pairs"],
        lr_head=hp["lr_head"],
        lr_spline=hp["lr_spline"],
        lr_dpc_aux=hp["lr_dpc_aux"],
        lr_scalar=hp["lr_scalar"],
        wd_muon=hp["wd_muon"],
        wd_tokens=hp["wd_tokens"],
        wd_pairs=hp["wd_pairs"],
        wd_head=hp["wd_head"],
        ns_iters=hp["ns_iters"],
        normuon_power=hp["normuon_power"],
        warmup=warmup,
        ramp=ramp,
        decay_frac=hp["decay_frac"],
        decay_shape=hp["decay_shape"],
        floor=hp["floor"],
        cautious_wd=hp["cautious_wd"],
    )

    report = audit_config(cfg, batch=batch, ns_iters=hp["ns_iters"], net=net, opt=opt)
    print("AUDIT:", json.dumps(report), flush=True)
    if not report["under_limit"]:
        raise RuntimeError(f"FLOP budget exceeded: {report['flops_reported']} > {LIMIT_MINIGOLFO}")

    toks, lids, is_wiki = load_minigolfo_shard0(data_dir)
    row_weights = compute_row_weights(
        lids,
        is_wiki,
        lang_alpha=hp["lang_alpha"],
        byte_lang_beta=hp["byte_lang_beta"],
        wiki_boost=hp["wiki_boost"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "recipe.json").write_text(
        json.dumps({"recipe": recipe_name, "config": cfg.to_dict(), "hparams": hp}, indent=2) + "\n",
        encoding="utf-8",
    )

    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    params = list(net.state_dict().values())
    ema_vals = list(ema.values())

    if (not no_compile) and device == "cuda":
        net.compile_submodules()

    total_steps = report["steps"]
    stop_steps = min(total_steps, max_steps_override) if max_steps_override else total_steps
    cuts = {v: k for k, v in report["cuts"].items()}

    start_t = mark_t = time.monotonic()
    last_log = 0
    win_loss = torch.zeros((), device=device)
    win_unw = 0.0
    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]

    with (out_dir / "log.jsonl").open("w", encoding="utf-8", buffering=1) as log_f:
        for i in range(stop_steps):
            step = i + 1
            if step * report["cost_per_step"] > LIMIT_MINIGOLFO or step * batch > 500_000:
                raise RuntimeError("Minigolfo budget guard triggered")

            s_idx, e_idx = i * batch, step * batch
            tok_np = np.asarray(toks[s_idx:e_idx], dtype=np.int64)
            rw_np = row_weights[s_idx:e_idx]
            if hp["lang_ramp_frac"] > 0.0:
                ramp_p = min(1.0, step / max(1.0, total_steps * hp["lang_ramp_frac"]))
                rw_np = (1.0 - ramp_p) + ramp_p * rw_np
                rw_np = (rw_np / max(1e-6, float(rw_np.mean()))).astype(np.float32)
            lid_np = lids[s_idx:e_idx]

            net.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device)
            step_unw = 0.0
            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.enable_grad():
                    loss, tok_nll = net.objective(b_tok[:, :-1], b_tok[:, 1:], row_weights=b_rw)
                    scaled = loss * (micro / batch)
                scaled.backward()
                step_loss += scaled.detach()
                rn = tok_nll.mean(dim=-1).cpu().numpy()
                step_unw += float(rn.mean()) * (micro / batch)
                for lv, nv in zip(lid_np[m0:m1], rn):
                    lang_sum[int(lv)] += float(nv)
                    lang_cnt[int(lv)] += 1

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, total_steps)
            alpha = max(1.0 / step, hp["ema_rate"])
            torch._foreach_lerp_(ema_vals, params, alpha)

            win_loss += step_loss
            win_unw += step_unw

            if step <= 3 or step % 100 == 0 or step in cuts or step == stop_steps:
                if device == "cuda":
                    torch.cuda.synchronize()
                now = time.monotonic()
                n_win = step - last_log
                mean_loss = float(win_loss.item() / n_win)
                mean_unw = float(win_unw / n_win)
                if not math.isfinite(mean_loss + float(grad)):
                    raise ValueError(f"Non-finite loss or grad at step {step}")
                rec = {
                    "step": step,
                    "tokens": step * batch * T,
                    "loss": round(mean_loss, 5),
                    "unw_nll": round(mean_unw, 5),
                    "lang_nll": {
                        l: round(lang_sum[k] / max(1, lang_cnt[k]), 5) for k, l in enumerate(("es", "ca", "gl", "eu"))
                    },
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
                    "tok_s": round(n_win * batch * T / max(1e-6, now - mark_t)),
                    "sec": round(now - start_t, 2),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 2) if device == "cuda" else 0.0,
                }
                line = json.dumps(rec)
                print(line, file=log_f, flush=True)
                print(line, flush=True)
                win_loss.zero_()
                win_unw = 0.0
                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                mark_t, last_log = now, step

            if step in cuts:
                ck_name = cuts[step]
                save_hf_checkpoint(net, ema, out_dir / ck_name)
                if ck_name == "ck_100":
                    sample_ids = torch.from_numpy(np.asarray(toks[:16, :-1], dtype=np.int64))
                    diag = collect_diagnostics(net, sample_ids)
                    (out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
                mark_t = time.monotonic()
                print(f"SAVED {ck_name} at step {step}/{total_steps}", flush=True)

    seconds = time.monotonic() - start_t
    summary = {
        "recipe": recipe_name,
        "params_total": report["params_total"],
        "params_active_reported": report["params_active_reported"],
        "params_active_sparse_excluding_lookup": report["params_active_sparse_excluding_lookup"],
        "steps": stop_steps,
        "tokens": stop_steps * batch * T,
        "flops_6nd_total": 6 * report["params_total"] * stop_steps * batch * T,
        "flops_exact_conservative": report["cost_per_step"] * stop_steps,
        "flops_reported": max(6 * report["params_total"] * stop_steps * batch * T, report["cost_per_step"] * stop_steps),
        "cuts": report["cuts"],
        "seconds": round(seconds, 2),
        "gpu_hours": round(seconds / 3600.0, 4),
        "tok_s": round((stop_steps * batch * T) / max(1e-6, seconds), 1),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "peak_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 2) if device == "cuda" else 0.0,
        "seed": hp["seed"],
        "torch": torch.__version__,
        "dataset": DATASET_REPO,
        "revision": DATASET_REV,
        "sha256": SHARD0_SHA256,
    }
    (out_dir / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", type=str, default=os.environ.get("RECIPE", "dpc2_kan_rosa"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--data-dir", type=Path, default=Path("datos"))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    run_minigolfo(
        recipe_name=args.recipe,
        out_dir=args.out,
        data_dir=args.data_dir,
        max_steps_override=args.max_steps,
        no_compile=args.no_compile,
    )


if __name__ == "__main__":
    main()
