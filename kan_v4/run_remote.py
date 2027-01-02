"""Remote end-to-end Minigolfo pipeline for Verda GPU instance."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(stage, cmd):
    print(f"\n=== STAGE: {stage} ===", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    print(f"=== DONE: {stage} ({time.monotonic() - t0:.1f}s) ===", flush=True)


def write_sha256sums(root: Path):
    lines = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if rel.name == "SHA256SUMS" or any(
            s.startswith(".") or s == "__pycache__" for s in rel.parts
        ):
            continue
        with p.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        lines.append(f"{sha}  {rel.as_posix()}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"Wrote SHA256SUMS ({len(lines)} files)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--microbatch", type=int, default=32)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    py = sys.executable
    base = Path("resultados/kan_v4")
    s101 = base / "s101"

    run("unit tests", [py, "-m", "unittest", "-v", "kan_v4.test_kan_v4"])
    run("verify tokenizer", [py, "tokenizer/spanislm-16k-baseline/verify.py"])
    run("verify exam", [py, "evals/bpb_heldout/tools/verify_bpb_heldout.py"])

    if not Path("datos/train-00000-of-00004.parquet").exists():
        if Path("get_data.py").exists():
            run("download corpus", [py, "get_data.py"])
        else:
            run("download corpus", [py, "-m", "kan_v4.get_data"])

    train_cmd = [py, "-u", "-m", "kan_v4.train", "--microbatch", str(args.microbatch)]
    if args.no_compile:
        train_cmd.append("--no-compile")
    if args.resume:
        train_cmd.append("--resume")
    if not (s101 / "resumen.json").exists():
        run("train 500M tokens", train_cmd)
    else:
        print("Training already completed (resumen.json exists), proceeding to eval.", flush=True)

    # Locate lm_eval binary next to current python
    lm_eval_bin = str(Path(py).with_name("lm_eval"))
    if not Path(lm_eval_bin).exists():
        lm_eval_bin = "lm_eval"

    for ck in sorted(s101.glob("ck_*")):
        dest = base / "eval_bpb" / ck.name
        existing = list(dest.rglob("results_*.json")) if dest.exists() else []
        if not existing:
            run(
                f"lm_eval {ck.name}",
                [
                    lm_eval_bin,
                    "--model",
                    "hf",
                    "--model_args",
                    f"pretrained={ck},prefix_token_id=1,trust_remote_code=True",
                    "--tasks",
                    "spanislm_bpb_heldout",
                    "--include_path",
                    "evals/bpb_heldout/tasks",
                    "--batch_size",
                    "auto",
                    "--output_path",
                    str(dest),
                ],
            )
        run(f"bpb_ponderado {ck.name}", [py, "evals/bpb_heldout/tools/bpb_ponderado.py", str(dest)])

    run("diagnose ck_100", [py, "-u", "-m", "kan_v4.diagnose"])
    write_sha256sums(base)
    print("\nALL_DONE_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
