"""UltraGolfo v9 + memoria conjunta (Paola-Golfo) en Modal.

  modal run modal_paola.py::prueba      # ~40 pasos en H200: tok/s, VRAM, tablas L0 -> L1, exportación
  modal run --detach modal_paola.py::entrenar   # entreno completo (reanuda desde /vol/run1/resume.pt)
  modal run --detach modal_paola.py::ajuste     # pg_posthoc (--ng-joint) + release de los 5 cortes

Nada de tokens en el código: el dataset es público y se baja sin credenciales.
"""
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent
APP = "paola-golfo"
REPO = "/repo"
EXP = f"{REPO}/experimentos/gu"
SHARD = f"{REPO}/datos/hf/data/train-00000-of-00004.parquet"
SHARD_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"

app = modal.App(APP)
vol = modal.Volume.from_name("paola-golfo-v2", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", index_url="https://download.pytorch.org/whl/cu132")
    .pip_install("transformers==4.57.6", "datasets==3.6.0", "pyarrow==27.0.0", "safetensors==0.8.0",
                 "accelerate", "huggingface_hub", "numpy", "lm_eval[hf]==0.4.13")
    .env({"PYTHONPATH": EXP, "TRITON_DEFAULT_FP_FUSION": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(LOCAL / "experimentos" / "gu", EXP,
                   ignore=["**/__pycache__/**", "v9_ref/**", "config_tiny_cpu.json"])
    .add_local_dir(LOCAL / "tokenizer", f"{REPO}/tokenizer")
)


def ensure_shard():
    p = Path(SHARD)
    if not p.exists():
        from huggingface_hub import hf_hub_download
        got = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                              repo_type="dataset", revision=REVISION, token=False,
                              local_dir=f"{REPO}/datos/hf")
        assert Path(got).resolve() == p.resolve(), got
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    assert h.hexdigest() == SHARD_SHA, "shard distinto del oficial"


TOTAL_TOKENS = 783_808_000  # tokens de entreno de la v9 (12.247 pasos x 64 filas x 1.000)
MAX_HOURS = 3.9             # tope de coste: ~5,9 $/h (H200 + 8 CPU + 32 GiB) -> ~23 $


def too_slow(log_path: Path) -> str | None:
    """Proyección del entreno completo con la velocidad mediana de las últimas ventanas del registro."""
    try:
        lines = [json.loads(s) for s in log_path.read_text().splitlines() if s.startswith("{")]
    except (OSError, ValueError):
        return None
    lines = [x for x in lines if "tokens_por_s" in x and x.get("paso", 0) >= 100]
    if len(lines) < 6:
        return None
    speeds = sorted(x["tokens_por_s"] for x in lines[-12:])
    tok_s = speeds[len(speeds) // 2]
    hours = TOTAL_TOKENS / max(tok_s, 1) / 3600
    print(f"[vigilante] paso {lines[-1]['paso']}: {tok_s} tok/s -> {hours:.2f} h proyectadas", flush=True)
    return f"{hours:.2f} h > {MAX_HOURS} h" if hours > MAX_HOURS else None


def run(cmd: list, env: dict | None = None, commit_every: float = 0.0, watch_log: Path | None = None):
    """Lanza cmd mostrando la salida; con commit_every > 0 confirma el volumen cada tantos segundos.
    Con watch_log, mata el proceso si la proyección del entreno supera MAX_HOURS."""
    print("$", " ".join(cmd), flush=True)
    stop = threading.Event()
    proc = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, **(env or {})})
    killed = []

    def committer():
        while not stop.wait(commit_every):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("[commit]", e, flush=True)
            if watch_log is not None and not killed:
                why = too_slow(watch_log)
                if why:
                    killed.append(why)
                    print("[vigilante] demasiado lento, paro:", why, flush=True)
                    proc.terminate()

    t = threading.Thread(target=committer, daemon=True) if commit_every else None
    if t:
        t.start()
    try:
        code = proc.wait()
    finally:
        stop.set()
        if commit_every:
            vol.commit()
    if killed:
        raise SystemExit(f"parado por el vigilante de coste ({killed[0]})")
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def config(overrides: dict) -> str:
    c = json.load(open(f"{EXP}/config_paola_conjunta.json"))
    c.update(overrides)
    path = "/tmp/config_run.json"
    json.dump(c, open(path, "w"), indent=1)
    return path


GPU_KW = dict(image=image, gpu="H200", cpu=8, memory=32768, volumes={"/vol": vol})


@app.function(image=image, cpu=4, memory=16384, timeout=20 * 60)
def comprobar():
    """Solo CPU: construye la imagen y pasa las pruebas de la memoria conjunta dentro del contenedor."""
    import torch
    print("torch", torch.__version__, "grouped_mm", hasattr(torch, "_grouped_mm"), flush=True)
    subprocess.run(["python", "-m", "unittest", "pg_trainer.test_ng_joint"], cwd=EXP, check=True)


LATE = dict(ng_joint_phrase=True, fork_from="/vol/fork25/resume.pt", flop_target=2.97188e17)


@app.function(image=image, cpu=4, memory=32768, timeout=30 * 60)
def plan_late():
    """Solo CPU: el plan del B-late (dry_run) tiene que dar los mismos 12.247 pasos que el A y quedar bajo 3e17."""
    cfg = config(dict(LATE, dry_run=True, out="/tmp/plan_late"))
    run(["python", "-m", "pg_trainer.train", "--config", cfg])
    audit = json.loads(Path("/tmp/plan_late/flops_audit.json").read_text()) \
        if Path("/tmp/plan_late/flops_audit.json").exists() else {}
    print("auditoria", {k: audit.get(k) for k in ("steps", "total_executed_flops", "ng_joint_flops")}, flush=True)


@app.function(image=image, cpu=8, memory=16384, timeout=60 * 60)
def prueba_fork():
    """Solo CPU, modelo diminuto: entreno A de 40 pasos; copia su resume.pt del paso 20; bifurca el B-late con
    la compuerta de frases desde ahí y lo termina. Comprueba que la pérdida sigue donde iba y que se exporta todo."""
    import shutil
    import torch
    ensure_shard()
    base = json.load(open(f"{EXP}/config_tiny_frases.json"))
    a = dict(base, ng_joint_phrase=False, out="/tmp/ta", save_every=10)
    json.dump(a, open("/tmp/ta.json", "w"))
    proc = subprocess.Popen(["python", "-m", "pg_trainer.train", "--config", "/tmp/ta.json"], cwd=REPO)
    got = None
    while proc.poll() is None:
        r = Path("/tmp/ta/resume.pt")
        if got is None and r.exists():
            try:
                s = torch.load(r, map_location="cpu", weights_only=False)
            except Exception:  # noqa: BLE001 (se está escribiendo)
                s = None
            if s is not None and s["step"] == 20:
                shutil.copyfile(r, "/tmp/fork20.pt")
                got = 20
                print("copiado resume.pt del paso 20", flush=True)
        time.sleep(0.3)
    assert proc.returncode == 0 and got == 20, (proc.returncode, got)
    b = dict(base, ng_joint_phrase=True, out="/tmp/tb", save_every=10, fork_from="/tmp/fork20.pt")
    json.dump(b, open("/tmp/tb.json", "w"))
    run(["python", "-m", "pg_trainer.train", "--config", "/tmp/tb.json"])
    la = [json.loads(s) for s in Path("/tmp/ta/log.jsonl").read_text().splitlines() if s.startswith("{")]
    lb = [json.loads(s) for s in Path("/tmp/tb/log.jsonl").read_text().splitlines() if s.startswith("{")]
    for x in la + lb:
        if "paso" in x:
            print({k: x.get(k) for k in ("paso", "perdida", "perdida_memoria", "uso_memoria", "tabla")})
    assert min(x["paso"] for x in lb if "paso" in x) > 20
    print("ficheros tb/ck_100:", sorted(p.name for p in (Path("/tmp/tb") / "ck_100").iterdir()))
    assert (Path("/tmp/tb") / "ck_100" / "phrase_joint.safetensors").exists()
    print("OK prueba_fork", flush=True)


@app.function(timeout=45 * 60, **GPU_KW)
def prueba():
    """40 pasos con la tabla L0 (filas 62.400..500.000, sin las filas 0..2.559 que entrena la prueba): la tabla más
    grande de la segunda pasada. El desplazamiento solo existe para pruebas cortas."""
    ensure_shard()
    cfg = config(dict(steps=40, ng_joint_offset=500_000, only_final_ckpt=True,
                      export_raw_final=False, save_every=0, log_every=5, out="/tmp/prueba"))
    t0 = time.time()
    run(["python", "-m", "pg_trainer.train", "--config", cfg])
    out = Path("/tmp/prueba")
    for s in (out / "log.jsonl").read_text().splitlines()[-6:]:
        x = json.loads(s)
        print({k: x.get(k) for k in ("paso", "perdida", "perdida_memoria", "uso_memoria", "tabla", "tokens_por_s")})
    res = json.loads((out / "resumen.json").read_text())
    print(json.dumps({k: res.get(k) for k in ("segundos", "tokens_por_s", "vram_max_gb", "gpu", "torch",
                                              "hf_parity", "memoria_conjunta")}, indent=1))
    print("plan", json.dumps({k: res["plan"].get(k) for k in ("total_steps", "full_steps", "flops_total_executed")}))
    print("ficheros ck_100:", sorted(p.name for p in (out / "ck_100").iterdir()))
    print(f"total {time.time() - t0:.0f} s", flush=True)


@app.function(image=image, cpu=2, memory=8192, timeout=3 * 3600, volumes={"/vol": vol})
def guardar_25():
    """Copia el resume.pt del corte del 25 % del entreno A (paso entre 3001 y 3999: ck_025 ya exportado y todavía
    no sobrescrito por el guardado del paso 4000) a /vol/fork25, para bifurcar el B-late desde ahí."""
    import shutil
    import torch
    run1, dst = Path("/vol/run1"), Path("/vol/fork25")
    while True:
        vol.reload()
        if (run1 / "ck_025" / "model.safetensors").exists() and (run1 / "resume.pt").exists():
            try:  # puede verse a medio escribir o a medio confirmar: se reintenta
                step = torch.load(run1 / "resume.pt", map_location="cpu", weights_only=False, mmap=True)["step"]
            except Exception as e:  # noqa: BLE001
                print("resume.pt ilegible todavía:", str(e)[:80], flush=True)
                time.sleep(20)
                continue
            print("resume.pt paso", step, flush=True)
            if 3000 < step < 4000:
                dst.mkdir(exist_ok=True)
                shutil.copyfile(run1 / "resume.pt", dst / "resume.pt.tmp")
                try:
                    got = torch.load(dst / "resume.pt.tmp", map_location="cpu", weights_only=False, mmap=True)["step"]
                except Exception as e:  # noqa: BLE001 (se copió mientras cambiaba)
                    print("copia ilegible, repito:", str(e)[:80], flush=True)
                    continue
                if got != step:
                    continue
                (dst / "resume.pt.tmp").rename(dst / "resume.pt")
                shutil.copyfile(run1 / "config.json", dst / "config.json")
                vol.commit()
                print("copiado fork25, paso", got, flush=True)
                return step
            if step >= 4000:
                raise SystemExit(f"tarde: resume.pt ya va por el paso {step}")
        time.sleep(45)


@app.function(timeout=60 * 60, **GPU_KW)
def panel(cut: str = "ck_025", first: int = 450_000, n: int = 256):
    """Compara en filas de desarrollo nunca vistas por los cortes ni por sus tablas (ni examen ni calibración):
    Iker v9-Clean (red), Iker v9 (paquete) y nuestro A (red, +n-gramas, +frases+BPE) con las compuertas a priori y
    con la compuerta conjunta. BPB ponderado 0,4 es + 0,2 ca/gl/eu."""
    import math
    import sys
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM
    sys.path.insert(0, f"{EXP}/pg_posthoc")
    from fit_posthoc_v9 import load_joint_gate, token_sizes
    from packaging_v9 import load_v8, stage
    from tables import TableCache, read_shard
    ensure_shard()
    vol.reload()
    prefix = {"ck_010": 78_400, "ck_025": 195_968, "ck_050": 391_936}[cut]
    assert first >= prefix, "las filas de desarrollo tienen que estar fuera de las tablas y del entreno del corte"
    rows, langs = read_shard(Path(SHARD))
    dev, dl = rows[first:first + n].long(), langs[first:first + n]
    sizes = token_sizes(Path(f"{REPO}/tokenizer/spanislm-16k-baseline/tokenizer.json"))
    nbytes = sizes[dev[:, 1:].numpy()].sum(-1)
    out = {}

    def score(name, fn):
        bits = []
        with torch.no_grad():
            for i in range(0, n, 4):
                b = dev[i:i + 4].cuda()
                x, y = b[:, :-1], b[:, 1:]
                for k, lp in fn(x).items():
                    nll = -lp.float().log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).sum(1) / math.log(2)
                    bits.append((k, nll.double().cpu().numpy()))
        for k in dict.fromkeys(k for k, _ in bits):
            per_row = np.concatenate([v for kk, v in bits if kk == k])
            bpb = {lg: per_row[dl == lg].sum() / nbytes[dl == lg].sum() for lg in ("es", "ca", "gl", "eu")}
            out[f"{name}/{k}"] = {"bpb": 0.4 * bpb["es"] + 0.2 * (bpb["ca"] + bpb["gl"] + bpb["eu"]),
                                  **{lg: round(float(v), 5) for lg, v in bpb.items()}, "_rows": per_row}
            print(name, k, round(float(out[f"{name}/{k}"]["bpb"]), 5), flush=True)

    def stacked(model):
        def fn(x):
            cached = model.frozen(x)
            ng, final = model.stack(x, cached, model.retrieve(x), model.gates)
            return {"red": cached[0], "ngramas": ng, "completo": final}
        return fn

    for repo in ("Iker/UltraGolfo-v9-Clean", "Iker/UltraGolfo-v9"):
        d = Path(snapshot_download(repo, allow_patterns=[f"{cut}/*"], token=False)) / cut
        m = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
        score(repo.split("/")[1], (lambda x, m=m: {"red": m(x).logits}) if repo.endswith("Clean") else stacked(m))
        del m
        torch.cuda.empty_cache()
    src, dst = Path("/vol/run1") / cut, Path("/tmp/pkg") / cut
    stage(src, dst)
    m = load_v8(src, dst, "cuda")
    m.init_gates()
    tables, _ = TableCache(Path("/tmp/cache"), rows, dst / "tokenizer.json", "cuda").get(prefix)
    m.install(tables, rows.size(1), "none", "auto")
    m.eval()
    score("A_priori", stacked(m))
    load_joint_gate(m, src)
    score("A_conjunta", stacked(m))
    base = out["UltraGolfo-v9/completo"]["_rows"]
    res = {}
    for k, v in out.items():  # diferencia pareada por fila (bits) frente al paquete de Iker, con su error típico
        dlt = v["_rows"] - base
        res[k] = {kk: float(vv) for kk, vv in v.items() if kk != "_rows"}
        res[k]["dif_bits_fila"] = [round(float(dlt.mean()), 3), round(float(dlt.std() / math.sqrt(len(dlt))), 3)]
    dest = Path("/vol/paneles") / f"{cut}_{first}_{n}.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(res, indent=1))
    vol.commit()
    print(json.dumps(res, indent=1))


@app.function(timeout=7 * 3600, **GPU_KW)
def entrenar():
    ensure_shard()
    cfg = config(dict(out="/vol/run1", save_every=1000))
    run(["python", "-m", "pg_trainer.train", "--config", cfg], commit_every=300,
        watch_log=Path("/vol/run1/log.jsonl"))
    print((Path("/vol/run1") / "resumen.json").read_text()[:3000])


@app.function(timeout=4 * 3600, **GPU_KW)
def ajuste(freeze: bool = False):
    ensure_shard()
    src, out = "/vol/run1", "/vol/post1"
    cmd = ["python", f"{EXP}/pg_posthoc/fit_posthoc_v9.py", "--device", "cuda", "--source", src, "--output", out,
           "--shard", SHARD, "--cache", "/tmp/cache-posthoc", "--interp-ck075-weight", "0.2", "--rutas", "rutas6",
           "--table-device", "auto", "--ng-joint"] + (["--ng-joint-freeze"] if freeze else [])
    run(cmd, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, commit_every=300)
    for cut in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
        run(["python", f"{EXP}/pg_posthoc/release.py", f"{out}/{cut}", f"/vol/publico/{cut}"])
    vol.commit()
    print((Path(out) / "posthoc_audit.json").read_text()[:4000])
