"""Official Parámetro Minigolfo training runner for KAN v4 (v4_fusion_mhc2)."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import PreTrainedTokenizerFast

from .audit import BATCH, LIMIT, T, audit
from .model import KANv4Config, KANv4LM, delta3, spline5, spline7
from .optim import CLIP, KANv4Optim, schedule

OUT = Path("resultados/kan_v4/s101")
DATA = Path("datos/train-00000-of-00004.parquet")
SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"


def save_checkpoint(net, path):
    net.save_pretrained(path)
    PreTrainedTokenizerFast(
        tokenizer_file="tokenizer/spanislm-16k-baseline/tokenizer.json",
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(path)


@torch.no_grad()
def diagnostic(net):
    c = torch.cat([b.coeff.detach().cpu() for b in net.blocks], dim=1)
    grid = torch.linspace(-4, 4, 81)[:, None]
    y = spline5(grid, c)
    delta_relu2 = y - grid.relu().square()
    init_curve = grid.square() * (2.0**-0.5)
    delta_init = y - init_curve
    extra_knots = y - spline5(grid, torch.cat([c[:3], torch.zeros_like(c[3:])]))
    couplings = [b.coupling.detach().cpu().float() for b in net.blocks]
    scales = [b.scale.detach().cpu().float() for b in net.blocks]
    kr = net.kan_read.detach().cpu()
    ke = net.kan_evidence.detach().cpu()
    return {
        "layer_rmse": delta_relu2.reshape(81, len(net.blocks), -1)
        .square()
        .mean((0, 2))
        .sqrt()
        .tolist(),
        "layer_rmse_init": delta_init.reshape(81, len(net.blocks), -1)
        .square()
        .mean((0, 2))
        .sqrt()
        .tolist(),
        "extra_knot_rmse": extra_knots.square().mean().sqrt().item(),
        "mean": c.mean(1).tolist(),
        "std": c.std(1).tolist(),
        "abs_max": c.abs().amax(1).tolist(),
        "curve_rmse": delta_relu2.square().mean().sqrt().item(),
        "curve_rmse_init": delta_init.square().mean().sqrt().item(),
        "coupling_layer_mean": [t.mean().item() for t in couplings],
        "coupling_layer_std": [t.std().item() for t in couplings],
        "scale_layer_mean": [t.mean().item() for t in scales],
        "scale_layer_std": [t.std().item() for t in scales],
        "kan_read_rmse": spline7(grid.clamp(-5, 5), kr).square().mean().sqrt().item(),
        "kan_evidence_rmse": delta3(grid, ke).square().mean().sqrt().item(),
        "collapse_weights": net.collapse.detach().cpu().float().softmax(0).tolist(),
        "sample_curves": y[:, :: net.config.hidden].T.tolist(),
    }


def _save_resume(net, opt, step, elapsed, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "elapsed": elapsed,
            "model": net.state_dict(),
            "optim": opt.state_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--microbatch", type=int, default=64)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=101)
    return p.parse_args()


def main():
    args = parse_args()
    assert BATCH % args.microbatch == 0 and 1 <= args.microbatch <= BATCH
    chunks = BATCH // args.microbatch

    report = audit(microbatch=args.microbatch)
    print(json.dumps(report), flush=True)
    assert report["flops"] <= LIMIT, f"FLOPs {report['flops']} > {LIMIT}"

    with DATA.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    col = pq.read_table(DATA, columns=["tokens"]).column(0).combine_chunks()
    assert len(col) == 500000 and np.all(col.value_lengths().to_numpy() == T + 1)
    rows = col.flatten().to_numpy().reshape(-1, T + 1)

    resume_path = OUT / ".resume.pt"
    if args.resume and resume_path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        (OUT / "audit.json").write_text(json.dumps(report, indent=2))

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    net = KANv4LM(KANv4Config()).cuda()
    assert sum(p.numel() for p in net.parameters()) == report["params"]
    opt = KANv4Optim(net, read_betas=(0.8, 0.999), use_bf16_polar=True)

    start_step = 0
    prior_elapsed = 0.0
    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cuda", weights_only=True)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optim"])
        start_step = int(ckpt["step"])
        prior_elapsed = float(ckpt["elapsed"])
        print(f"RESUMED from step {start_step} (prior_elapsed={prior_elapsed:.1f}s)", flush=True)

    compiled = False
    if not args.no_compile:
        try:
            net.compile(dynamic=False)
            compiled = True
            print("COMPILE: enabled net.compile(dynamic=False)", flush=True)
        except Exception as exc:
            print(f"COMPILE WARNING: net.compile failed ({exc}), trying block.compile", flush=True)
            try:
                for block in net.blocks:
                    block.compile(dynamic=False)
                compiled = True
                print("COMPILE: enabled block.compile(dynamic=False)", flush=True)
            except Exception as exc2:
                print(f"COMPILE WARNING: falling back to eager ({exc2})", flush=True)

    total = report["steps"]
    cuts = {v: k for k, v in report["cuts"].items()}
    start = mark = time.monotonic()
    window = torch.zeros((), device="cuda")
    last = start_step

    log_mode = "a" if start_step > 0 else "w"
    with (OUT / "log.jsonl").open(log_mode) as log:
        for i in range(start_step + 1, total + 1):
            if i * report["cost"] > LIMIT or i * BATCH > 500000:
                raise RuntimeError("budget")
            batch_np = rows[(i - 1) * BATCH : i * BATCH].astype(np.int64)
            net.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device="cuda")
            for c_idx in range(chunks):
                sub = torch.from_numpy(
                    batch_np[c_idx * args.microbatch : (c_idx + 1) * args.microbatch]
                ).cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = net(sub[:, :-1], targets=sub[:, 1:]) / chunks
                loss.backward()
                step_loss += loss.detach()

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step(i, total)
            window += step_loss
            if i % 50 == 0 or i in cuts or i in (1, 5, 20):
                mean = window.item() / (i - last)
                if not math.isfinite(mean + grad.item()):
                    raise ValueError(f"nonfinite at step {i}: loss={mean} grad={grad.item()}")
                now = time.monotonic()
                line = {
                    "step": i,
                    "tokens": i * BATCH * T,
                    "loss": mean,
                    "grad": grad.item(),
                    "scale": schedule(i, total, warm=75),
                    "tok_s": round((i - last) * BATCH * T / max(now - mark, 1e-6)),
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
                mark, last = now, i
                window.zero_()
            if i in cuts:
                ck_name = cuts[i]
                ck_dir = OUT / ck_name
                if not ck_dir.exists():
                    tmp = OUT / ("." + ck_name)
                    if tmp.exists():
                        import shutil

                        shutil.rmtree(tmp)
                    save_checkpoint(net, tmp)
                    (tmp / "curves.json").write_text(json.dumps(diagnostic(net)))
                    tmp.rename(ck_dir)
                if i < total:
                    _save_resume(net, opt, i, prior_elapsed + (time.monotonic() - start), resume_path)

    if resume_path.exists():
        resume_path.unlink()

    seconds = prior_elapsed + (time.monotonic() - start)
    summary = dict(
        **report,
        seconds=seconds,
        gpu_hours=seconds / 3600,
        tok_s=report["tokens"] / seconds,
        gpu=torch.cuda.get_device_name(),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        microbatch=args.microbatch,
        compiled=compiled,
        seed=args.seed,
        torch=torch.__version__,
        dataset="rubenfb23/parametro-golfo-train",
        revision="afaac338583a34e7437504a26f2bfb12f7424285",
        sha256=SHA,
    )
    (OUT / "resumen.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
