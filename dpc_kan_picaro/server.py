"""Private, authenticated transfer server running inside the HF Job."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import subprocess
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PILOT = os.environ.get("PILOT", "0") == "1"
RECIPE = os.environ.get("RECIPE", "dpc2_kan_rosa")
base = pathlib.Path("resultados/dpc_kan_picaro").resolve()
base.mkdir(exist_ok=True, parents=True)
key = os.environ.pop("TRANSFER_KEY")
ready = threading.Event()
done = threading.Event()
confirmed = threading.Event()
status = {"stage": "setup"}
known: dict = {}
snapshots: dict = {}
block = 16 * 1024 * 1024


def manifest():
    files = {}
    for p in base.rglob("*"):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(base):
            continue
        rel = p.relative_to(base)
        if any(s.startswith((".tmp", ".ck", ".anterior")) or s == "__pycache__" for s in rel.parts):
            continue
        if p.suffix not in (".md", ".py", ".json", ".jsonl", ".safetensors", ".txt", ".pt") or p.name.endswith(".tmp"):
            continue
        if rel.parts[0] not in ("s101", "eval_bpb", "pilot"):
            continue
        st = p.stat()
        ident = (rel.as_posix(), st.st_ino, st.st_size, st.st_mtime_ns)
        if ident not in known:
            with p.open("rb") as fd:
                sha = hashlib.file_digest(fd, "sha256").hexdigest()
            known[ident] = sha
        sha = known[ident]
        files[rel.as_posix()] = [st.st_size, sha]
        snapshots[sha] = (p, st.st_ino)
    return files


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, b, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "private, no-store")
        self.end_headers()
        self.wfile.write(b)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("X-Transfer-Key", ""), key)

    def do_GET(self):
        if not self.authorized():
            self.send_error(403)
            return
        if self.path == "/index":
            ready.set()
            self.send(json.dumps(dict(**status, done=done.is_set(), files=manifest(), block=block)).encode())
            return
        parts = self.path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "block" and parts[1] in snapshots and parts[2].isdecimal():
            p, inode = snapshots[parts[1]]
            if p.stat().st_ino != inode:
                self.send_error(409)
                return
            with p.open("rb") as f:
                f.seek(block * int(parts[2]))
                self.send(f.read(block), "application/octet-stream")
            return
        self.send_error(404)

    def do_POST(self):
        if self.authorized() and self.path == "/confirm" and done.is_set():
            self.send(b"{}")
            confirmed.set()
            return
        self.send_error(403)


def stage(name, *cmd, **kwargs):
    status["stage"] = name
    print("STAGE", name, flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def main():
    srv = ThreadingHTTPServer(("0.0.0.0", 8321), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        stage(
            "dependencies",
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--root-user-action=ignore",
            "-q",
            "-r",
            "dpc_kan_picaro/requirements.txt",
        )
        if not ready.wait(120):
            raise RuntimeError("No se ha podido confirmar la transferencia privada")
        stage("verify tokenizer", sys.executable, "tokenizer/spanislm-16k-baseline/verify.py")
        if PILOT:
            stage("pilot", sys.executable, "-u", "-m", "dpc_kan_picaro.pilot")
            status["stage"] = "completed"
            return
        stage("verify exam", sys.executable, "evals/bpb_heldout/tools/verify_bpb_heldout.py")
        stage("train", sys.executable, "-u", "-m", "dpc_kan_picaro.train", "--recipe", RECIPE)
        for ck in sorted((base / "s101").glob("ck_*")):
            dest = base / "eval_bpb" / ck.name
            stage(
                "eval " + ck.name,
                "lm_eval",
                "--model",
                "hf",
                "--model_args",
                f"pretrained={ck},prefix_token_id=1,trust_remote_code=True",
                "--tasks",
                "spanislm_bpb_heldout",
                "--include_path",
                "evals/bpb_heldout/tasks",
                "--batch_size",
                "16",
                "--output_path",
                str(dest),
            )
            stage(
                "validate " + ck.name,
                sys.executable,
                "evals/bpb_heldout/tools/bpb_ponderado.py",
                str(dest),
            )
        status["stage"] = "completed"
        print("READY FOR VALIDATION", flush=True)
    except BaseException:
        traceback.print_exc()
        status["stage"] = "error " + status["stage"]
        raise
    finally:
        done.set()
        if ready.is_set():
            print("waiting for local verification", flush=True)
            print("CONFIRMED", confirmed.wait(420 if (base / "s101/ck_010").is_dir() else 60), flush=True)
        srv.shutdown()


if __name__ == "__main__":
    main()
