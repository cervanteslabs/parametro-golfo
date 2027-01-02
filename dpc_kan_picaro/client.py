"""Client to launch and securely collect HF Job runs (pilot or full Minigolfo + lm_eval)."""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import json
import os
import re
import secrets
import sys
import time
import zipfile
from pathlib import Path

import httpx
import huggingface_hub as hf

HERE = Path(__file__).parent.resolve()
REPO_ROOT = HERE.parent
PILOT = "pilot" in sys.argv
DEST = REPO_ROOT / ("resultados/dpc_kan_picaro/pilot" if PILOT else "resultados/dpc_kan_picaro")
CACHE = DEST / ".private"
PORT = 8321


def load_hf_token() -> str:
    tok_file = os.environ.get("HF_TOKEN_FILE")
    if tok_file and Path(tok_file).is_file():
        return Path(tok_file).read_text(encoding="utf-8").strip()
    tok = os.environ.get("HF_TOKEN") or hf.get_token()
    if not tok:
        raise RuntimeError("No HF token configured (set HF_TOKEN_FILE or HF_TOKEN)")
    return tok.strip()


def pack() -> str:
    required = {}
    for root in ("tokenizer/spanislm-16k-baseline", "evals/bpb_heldout"):
        if PILOT and root.startswith("evals"):
            continue
        for p in (REPO_ROOT / root).rglob("*"):
            if (
                p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix in (".py", ".json", ".jsonl", ".yaml")
            ):
                rel = p.relative_to(REPO_ROOT).as_posix()
                required[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_LZMA) as z:
        z.writestr("required.json", json.dumps(required))
        z.write(HERE / "server.py", "server.py")
        for n in (
            "__init__.py",
            "configuration_dpc_kan_picaro.py",
            "kernels_dpc_kan_picaro.py",
            "modeling_dpc_kan_picaro.py",
            "optim_dpc_kan_picaro.py",
            "audit.py",
            "recipes.py",
            "data_utils.py",
            "train.py",
            "pilot.py",
            "requirements.txt",
        ):
            z.write(HERE / n, "dpc_kan_picaro/" + n)
    return base64.b64encode(data.getvalue()).decode()


def launch(recipe: str = "dpc2_kan_rosa", flavor: str = "h200") -> str:
    token = load_hf_token()
    DEST.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = {
        "PAYLOAD": pack(),
        "PILOT": str(int(PILOT)),
        "RECIPE": recipe,
        "PILOT_STEPS": os.environ.get("PILOT_STEPS", "1000"),
        "PILOT_RECIPES": os.environ.get("PILOT_RECIPES", ""),
        "OMP_NUM_THREADS": "4",
        "PIP_BREAK_SYSTEM_PACKAGES": "1",
        "TRITON_DEFAULT_FP_FUSION": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_COMPILE_THREADS": "6",
    }
    job = hf.run_job(
        image="pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel",
        command=["python", "-u", "-c", (HERE / "bootstrap.py").read_text(encoding="utf-8")],
        env=env,
        secrets={"TRANSFER_KEY": key},
        flavor=flavor,
        timeout=3000 if PILOT else 9000,
        attempts=1,
        name="dpc-kan-picaro-pilot" if PILOT else f"dpc-kan-picaro-{recipe}-s101",
        expose=[PORT],
        namespace="EduardGM",
        token=token,
    )
    print(job.id, job.url, job.status.stage, job.expose, job.expose_public, flush=True)
    path = CACHE / job.id
    path.touch(mode=0o600, exist_ok=False)
    path.write_text(key, encoding="utf-8")
    (DEST / "job-id").write_text(job.id, encoding="utf-8")
    return job.id


def digest(p: Path) -> str:
    with p.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def collect(jid: str):
    assert re.fullmatch("[a-f0-9]{24}", jid)
    token = load_hf_token()
    key = (CACHE / jid).read_text(encoding="utf-8")
    dest = REPO_ROOT / "resultados/dpc_kan_picaro"
    dest.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(
        base_url=f"https://{jid}--{PORT}.hf.jobs",
        headers={"Authorization": "Bearer " + token, "X-Transfer-Key": key},
        timeout=60,
        follow_redirects=False,
    )

    def get(path: str) -> bytes:
        r = client.get(path)
        r.raise_for_status()
        return r.content

    def load(name: str, pair: list, block_sz: int):
        size, sha = pair
        assert re.fullmatch("[a-f0-9]{64}", sha)
        p = dest / name
        assert p.resolve().is_relative_to(dest.resolve()) and not p.is_symlink()
        if p.exists() and p.stat().st_size == size and digest(p) == sha:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name("." + p.name + ".part")

        def chunk(i: int) -> bytes:
            for retries in range(5):
                try:
                    val = get("/block/" + sha + "/" + str(i))
                    if name.endswith("log.jsonl"):
                        val = val[: size - i * block_sz]
                    if len(val) != min(size - i * block_sz, block_sz):
                        raise ValueError("chunk size")
                    return val
                except Exception:
                    if retries == 4:
                        raise
                    time.sleep(2**retries)

        with tmp.open("wb") as f:
            if size > 1e6:
                print("downloading", name, size, flush=True)
            if size > block_sz:
                with concurrent.futures.ThreadPoolExecutor(16) as pool:
                    for part in pool.map(chunk, range((size + block_sz - 1) // block_sz)):
                        f.write(part)
            elif size:
                f.write(chunk(0))
        if digest(tmp) != sha:
            raise ValueError(f"checksum {name}")
        tmp.replace(p)
        if size > 1e6 or "results_" in name or p.name in ("resumen.json", "results.json"):
            print("verified", name, sha[:16], flush=True)

    prev = {}
    stage = None
    last_progress = None
    errors = 0
    while True:
        try:
            index = json.loads(get("/index"))
            if index["stage"] != stage:
                stage = index["stage"]
                print("stage", stage, time.asctime(), flush=True)
            files = index["files"]
            for name, pair in sorted(files.items(), key=lambda x: x[1][0]):
                if prev.get(name) == pair:
                    continue
                load(name, pair, index["block"])
                prev[name] = pair
            log_file = dest / ("pilot/log.jsonl" if PILOT else "s101/log.jsonl")
            if log_file.is_file():
                lines = log_file.read_text(encoding="utf-8").splitlines()
                if lines and lines[-1] != last_progress:
                    last_progress = lines[-1]
                    print(last_progress, flush=True)
            if index["done"]:
                for name, pair in files.items():
                    if digest(dest / name) != pair[1]:
                        raise ValueError(name)
                (DEST / ("manifest-" + jid + ".json")).write_text(json.dumps(index, indent=2), encoding="utf-8")
                print("ALL VERIFIED", len(files), stage, flush=True)
                client.post("/confirm").raise_for_status()
                return
            errors = 0
            time.sleep(7 if stage in ("train", "pilot") else 3)
        except (httpx.HTTPError, OSError, ValueError) as e:
            errors += 1
            if errors in (1, 3) or errors % 6 == 0:
                print("retry", type(e).__name__, str(e)[:230], flush=True)
                try:
                    job = hf.inspect_job(job_id=jid, namespace="EduardGM", token=token)
                    print("HF", job.status.stage, flush=True)
                    if job.status.stage in ("COMPLETED", "ERROR", "FAILED", "CANCELED", "DELETED"):
                        return
                except Exception as exc:
                    print("status unavailable", type(exc).__name__, flush=True)
            time.sleep(min(2 + errors, 5))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pack":
        print(len(pack()))
    elif cmd == "launch":
        recipe = os.environ.get("RECIPE", "dpc2_kan_rosa")
        flavor = os.environ.get("HF_FLAVOR", "h200")
        if (DEST / "job-id").exists():
            raise ValueError(f"Job already exists in {DEST / 'job-id'}; remove or archive first")
        collect(launch(recipe=recipe, flavor=flavor))
    elif cmd == "collect":
        collect((DEST / "job-id").read_text(encoding="utf-8").strip())
    elif cmd == "status":
        token = load_hf_token()
        jid = (DEST / "job-id").read_text(encoding="utf-8").strip()
        job = hf.inspect_job(job_id=jid, namespace="EduardGM", token=token)
        print(job.status.stage, job.started_at, job.finished_at, job.status.message)
        for x in hf.fetch_job_logs(job_id=jid, namespace="EduardGM", token=token, tail=int(sys.argv[2]) if len(sys.argv) > 2 else 15):
            print(x[:500])
