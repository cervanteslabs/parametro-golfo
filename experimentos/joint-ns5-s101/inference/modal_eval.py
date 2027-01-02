"""Separate bounded Modal app for CPU packaging/downloads and GPU screening/evaluation.

Never modifies or interrupts the training app (minigolfo-joint-ns5-v1).
Preview by default; append --spawn to actually launch a job. Run one billable job at a time.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

NAME = "minigolfo-joint-ns5-eval-v1"
EXP = "experimentos/joint-ns5-s101"
ROOT = "/opt/parametro-golfo"
VOL = "minigolfo-moe-experiments"
OUT = "/vol/resultados/joint-ns5-v1"

app = modal.App(NAME)
volume = modal.Volume.from_name(VOL, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "ca-certificates", "coreutils")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("lm_eval[hf]==0.4.13", "transformers==4.57.6", "datasets==4.4.2")
)
if modal.is_local():
    exp_dir = Path(__file__).resolve().parent.parent
    repo_root = exp_dir.parent.parent
    image = (
        image.add_local_dir(exp_dir, f"{ROOT}/{EXP}", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(repo_root / "evals/bpb_heldout", f"{ROOT}/evals/bpb_heldout", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(repo_root / "tokenizer/spanislm-16k-baseline", f"{ROOT}/tokenizer/spanislm-16k-baseline")
        .add_local_file(repo_root / "LICENSE", f"{ROOT}/LICENSE")
    )


@app.function(
    image=image,
    cpu=(4, 4),
    memory=(32768, 49152),
    volumes={"/vol": volume},
    timeout=3600,
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def run_cpu(task: str, params_json: str, deadline: int):
    """CPU-only tasks: download verified phrase shards, inspect training state, or export checkpoints."""
    if not 0 < deadline - time.time() <= 3500:
        raise ValueError("Expired or excessive CPU time limit")
    params = json.loads(params_json)
    volume.reload()
    env = dict(os.environ, HF_HOME="/vol/hf", PYTHONPATH=f"{ROOT}/{EXP}/inference:{ROOT}/{EXP}:{ROOT}")
    left = int(deadline - time.time()) - 30
    if left < 15:
        raise TimeoutError("CPU stage window exhausted")
    try:
        if task == "download_phrases":
            cmd = [
                "python", "-u", "-c",
                "from pathlib import Path; import export_candidate as ec; "
                "cache = Path('/vol/hf/phrase_cache'); "
                "[print(c, ec.fetch_phrase_shard(cache, c), flush=True) for c in ('ck_010','ck_025','ck_050','ck_075')]",
            ]
        elif task == "inspect_state":
            state_path = params["state_path"]
            cmd = [
                "python", "-u", "-c",
                f"import json, torch; from pathlib import Path; p = Path({state_path!r}); "
                "d = torch.load(p, map_location='cpu', weights_only=True); "
                "print(json.dumps({'step': d['step'], 'elapsed_s': d.get('elapsed_s'), 'has_ema': d.get('ema') is not None, 'recipe': d.get('recipe')}, indent=2))",
            ]
        elif task == "export":
            cmd = [
                "python", "-u", f"{ROOT}/{EXP}/inference/export_candidate.py",
                "--prefix-run", params["prefix_run"],
                "--arm-run", params["arm_run"],
                "--tables", params["tables"],
                "--out", params["out"],
                "--cuts", params.get("cuts", "ck_010,ck_025,ck_050,ck_075,ck_100"),
                "--phrase-cache", params.get("phrase_cache", "/vol/hf/phrase_cache"),
            ]
            if params.get("interp"):
                cmd.append("--interp")
            if params.get("phrase"):
                cmd.append("--phrase")
            if params.get("calibrate"):
                cmd.append("--calibrate")
                cmd.extend(["--calibrate-mode", params.get("calibrate_mode", "full")])
            if params.get("row_isolated"):
                cmd.append("--row-isolated")
        elif task == "audit_phrases":
            cmd = [
                "python", "-u", f"{ROOT}/{EXP}/inference/audit_phrases.py",
                "--cache", params.get("cache", "/vol/hf/phrase_cache"),
                "--report", params.get("report", f"{OUT}/phrase_audit.json"),
            ]
        elif task == "bootstrap":
            cmd = [
                "python", "-u", f"{ROOT}/evals/bpb_heldout/tools/bootstrap_pareado.py",
                "--repo", ROOT,
                "--run-a", params["run_a"],
                "--run-b", params["run_b"],
                "--replicates", str(params.get("replicates", 5000)),
                "--seed", str(params.get("seed", 20261228)),
                "--json", params["out_json"],
            ]
        else:
            raise ValueError(f"Unknown CPU task: {task}")
        subprocess.run(["timeout", "--kill-after=10s", str(left), *cmd], cwd=ROOT, env=env, check=True)
        volume.commit()
    finally:
        volume.commit()
    return {"task": task, "done": time.time()}


@app.function(
    image=image,
    gpu="H200",
    cpu=(4, 4),
    memory=(32768, 49152),
    volumes={"/vol": volume},
    timeout=6300,
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def run_gpu(task: str, params_json: str, deadline: int):
    """Bounded H200 GPU tasks: dev screening, GPU correctness checks, and official evaluations."""
    if not 0 < deadline - time.time() <= 6100:
        raise ValueError("Expired or excessive GPU time limit")
    params = json.loads(params_json)
    volume.reload()
    env = dict(os.environ, HF_HOME="/vol/hf", PYTHONPATH=f"{ROOT}/{EXP}/inference:{ROOT}/{EXP}:{ROOT}")
    left = int(deadline - time.time()) - 45
    if left < 15:
        raise TimeoutError("GPU stage window exhausted")
    try:
        if task == "screen":
            cmd = [
                "python", "-u", f"{ROOT}/{EXP}/inference/screen_dev.py",
                "--datos", "/vol/datos",
                "--cache", "/vol/hf/phrase_cache",
                "--out", params["out"],
                "--batch-size", str(params.get("batch_size", 8)),
                "--device", "cuda",
            ]
            if params.get("checkpoint_dir"):
                cmd.extend(["--checkpoint-dir", params["checkpoint_dir"]])
        elif task == "verify_gpu":
            cmd = [
                "python", "-u", f"{ROOT}/{EXP}/inference/verify_gpu_checkpoint.py",
                params["checkpoint"],
                "--datos", "/vol/datos",
                "--batch-bench", str(params.get("batch_bench", 8)),
            ]
            if params.get("out"):
                cmd.extend(["--out", params["out"]])
        elif task == "eval_cuts":
            cmd = [
                "python", "-u", f"{ROOT}/evals/bpb_heldout/tools/evaluar_ejecucion.py",
                params["run_dir"],
                "--salida", params["eval_dir"],
                "--device", "cuda:0",
                "--batch-size", str(params.get("batch_size", 8)),
                "--model-args-extra", "trust_remote_code=True,dtype=float32",
                "--log-samples",
            ]
            if params.get("cuts"):
                cmd.extend(["--cortes", *params["cuts"]])
        elif task == "bootstrap":
            cmd = [
                "python", "-u", f"{ROOT}/evals/bpb_heldout/tools/bootstrap_pareado.py",
                "--repo", ROOT,
                "--run-a", params["run_a"],
                "--run-b", params["run_b"],
                "--replicates", str(params.get("replicates", 5000)),
                "--seed", str(params.get("seed", 20261228)),
                "--json", params["out_json"],
            ]
        else:
            raise ValueError(f"Unknown GPU task: {task}")
        subprocess.run(["timeout", "--kill-after=10s", str(left), *cmd], cwd=ROOT, env=env, check=True)
        volume.commit()
    finally:
        volume.commit()
    return {"task": task, "done": time.time()}


if __name__ == "__main__":
    import argparse
    import math
    from datetime import datetime

    parser = argparse.ArgumentParser(description="Preview or spawn one bounded eval/CPU task.")
    parser.add_argument("target", choices=("cpu", "gpu"))
    parser.add_argument("task")
    parser.add_argument("--params", default="{}", help="JSON dict of task parameters")
    parser.add_argument("--until", required=True, help="ISO timestamp WITH offset, before confirmed credit boundary")
    parser.add_argument("--usd", type=float, required=True, help="Budget for this call alone")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()

    until = datetime.fromisoformat(args.until)
    if not (until.tzinfo and 0 < args.usd <= 10):
        parser.error("Use an explicit timezone and call budget in (0, 10]")
    # Validate params JSON
    json.loads(args.params)
    rate_hr = 0.45 if args.target == "cpu" else 5.85
    max_wall = 3450 if args.target == "cpu" else 6090
    now = time.time()
    deadline = math.floor(min(until.timestamp(), now + args.usd * 3600 / rate_hr, now + max_wall))
    if deadline - now < 90:
        parser.error("Too little time before cutoff")
    print(
        "Maximum wall seconds", int(deadline - now), "deadline", deadline,
        "target", args.target, "task", args.task, "spawn", args.spawn, flush=True,
    )
    if args.spawn:
        fn = modal.Function.from_name(NAME, "run_cpu" if args.target == "cpu" else "run_gpu")
        call = fn.spawn(args.task, args.params, deadline)
        print("Call ID", call.object_id, flush=True)
