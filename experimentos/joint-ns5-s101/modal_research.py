"""Bounded Modal runner for the training stages of experimentos/joint-ns5-s101.

No job runs on import. No uploads, eval or scheduler.
Use a deployed function with an absolute expiration on each call.
"""
import os
from pathlib import Path
import subprocess
import time

import modal

NAME = "minigolfo-joint-ns5-v1"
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
    exp_dir = Path(__file__).resolve().parent
    image = image.add_local_dir(exp_dir, f"{ROOT}/{EXP}", ignore=["__pycache__", "*.pyc"])


@app.function(image=image, gpu="H200", cpu=(4, 4), memory=(32768, 49152),
              volumes={"/vol": volume}, timeout=6300, retries=0, max_containers=1,
              scaledown_window=5)
def run(stage: str, seed: int, deadline: int, stop: int = 7813):
    """Deadline is Unix time, kept across preemptions. No automatic stage chaining across days."""
    if not (1 <= stop <= 7813 and seed in (101, 102, 103)):
        raise ValueError("Check seed and stop step")
    if not 0 < deadline - time.time() <= 6100:
        raise ValueError("Expired or excessive time limit")
    groups = {
        "prepare": [("cache",), ("tables", "S1,S2,S3,S4"), ("tables", "S5,S6,S7,S8,L0")],
        "finish_tables": [("tables", "L1,L2"), ("tables", "L3,L4,R")],
        "prefix": [("prefix", str(stop))],
        "primary": [("primary",)],
        "control": [("control",)],
        "pack_primary": [("pack", "primary")],
        "pack_control": [("pack", "control")],
    }
    jobs = groups[stage]
    volume.reload()
    env = dict(os.environ, HF_HOME="/vol/hf", RESEARCH_ROOT=OUT, SEED=str(seed),
               MINIGOLFO_CACHE="/vol/datos", STAGE_DEADLINE_UNIX=str(deadline))
    try:
        for args in jobs:
            left = int(deadline - time.time()) - 45
            if left < 15:
                raise TimeoutError("Stage window exhausted")
            print("Stage", args, "remaining seconds", left, flush=True)
            subprocess.run(["timeout", "--kill-after=10s", str(left), "bash", f"{EXP}/stages.sh", *args],
                           cwd=ROOT, env=env, check=True)
            volume.commit()
    finally:
        volume.commit()
    return {"stage": stage, "seed": seed, "done": time.time()}


if __name__ == "__main__":
    import argparse
    from datetime import datetime
    import math

    parser = argparse.ArgumentParser(description="Preview one stage. --spawn spends Modal credits.")
    parser.add_argument("stage", choices=("prepare", "finish_tables", "prefix", "primary", "control",
                                          "pack_primary", "pack_control"))
    parser.add_argument("--seed", type=int, default=101, choices=(101, 102, 103))
    parser.add_argument("--stop", type=int, default=7813)
    parser.add_argument("--until", required=True, help="ISO timestamp WITH offset, before confirmed credit boundary")
    parser.add_argument("--usd", type=float, required=True, help="Budget for this call alone after other reservations")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()
    until = datetime.fromisoformat(args.until)
    if not (until.tzinfo and 0 < args.usd <= 10 and 1 <= args.stop <= 7813):
        parser.error("Use an explicit timezone, call budget in (0,10], and step 1..7813")
    now = time.time()
    deadline = math.floor(min(until.timestamp(), now + args.usd * 3600 / 5.85, now + 6090))
    if deadline - now < 90:
        parser.error("Too little time before cutoff")
    print("Maximum wall seconds", int(deadline-now), "deadline", deadline, "stage", args.stage,
          "seed", args.seed, "spawn", args.spawn, flush=True)
    if args.spawn:
        call = modal.Function.from_name(NAME, "run").spawn(args.stage, args.seed, deadline, args.stop)
        print("Call ID", call.object_id, flush=True)
