"""Runner Modal B200 para Golfo-Titán v5 (ablaciones paralelas + corrida completa + eval 5/5 + HF).

Basado en el patrón de `modal_w7.py` (Apache-2.0, @Iznardo) adaptado a Golfo-Titán v5.
Volume persistente: `minigolfo-titan-v5-vol` (cachea shard 0, tokenizador y repo de eval 1 sola vez).

Uso:
  1) Preparar caché + auditoría FLOPs completa + PR #149 en GPU (~2 min, ~$0.20):
       .venv/bin/modal run investigacion/v5/modal_v5.py::prep_and_verify
  2) Ablaciones paralelas B0..B4 en 5× B200 (~5-6 min de reloj, ~$2.50):
       .venv/bin/modal run investigacion/v5/modal_v5.py::run_ablations
  3) Corrida oficial completa + 5/5 cortes FP32 + subida directa a HF (~1.15 h, ~$8.50):
       .venv/bin/modal run investigacion/v5/modal_v5.py::run_v5_full --preset v5_full --run-name golfo-titan-v5-s101
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "minigolfo-titan-v5"
VOL_NAME = "minigolfo-titan-v5-vol"
VOL_PATH = "/vol"
REPO_URL = "https://github.com/cervanteslabs/parametro-golfo.git"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

LOCAL_DIR = Path(__file__).resolve().parent

image_v5 = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.9.0",
        "transformers==4.57.6",
        "lm_eval[hf]==0.4.13",
        "datasets==4.4.2",
        "pyarrow>=17.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "accelerate>=1.2.0",
        "numpy>=1.26.0",
    )
    .add_local_file(str(LOCAL_DIR / "modeling_v5.py"), "/code/modeling_v5.py")
    .add_local_file(str(LOCAL_DIR / "optim_v5.py"), "/code/optim_v5.py")
    .add_local_file(str(LOCAL_DIR / "flops_audit_v5.py"), "/code/flops_audit_v5.py")
    .add_local_file(str(LOCAL_DIR / "train_v5.py"), "/code/train_v5.py")
    .add_local_file(str(LOCAL_DIR / "memoria_v2.py"), "/code/memoria_v2.py")
    .add_local_file(str(LOCAL_DIR / "fit_memoria_v2.py"), "/code/fit_memoria_v2.py")
)


def _ensure_eval_repo() -> Path:
    eval_repo = Path(VOL_PATH) / "parametro-golfo-eval"
    if not (eval_repo / "evals" / "bpb_heldout" / "tasks").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(eval_repo)], check=True)
    return eval_repo


def _run_official_eval(ck_dir: Path, eval_out: Path, batch_size: str = "16") -> dict:
    eval_repo = _ensure_eval_repo()
    tasks_dir = eval_repo / "evals" / "bpb_heldout" / "tasks"
    bpb_tool = eval_repo / "evals" / "bpb_heldout" / "tools" / "bpb_ponderado.py"
    eval_out.mkdir(parents=True, exist_ok=True)
    model_args = f"pretrained={ck_dir},prefix_token_id=1,trust_remote_code=True,dtype=float32"
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", "spanislm_bpb_heldout",
        "--include_path", str(tasks_dir),
        "--batch_size", batch_size,
        "--output_path", str(eval_out),
    ]
    subprocess.run(cmd, check=True, cwd=str(eval_repo))
    found = list(eval_out.rglob("results_*.json"))
    assert len(found) == 1, f"Se esperaba 1 results_*.json en {eval_out}, encontrados {found}"
    proc = subprocess.run(
        [sys.executable, str(bpb_tool), str(found[0])],
        check=True, capture_output=True, text=True, cwd=str(eval_repo),
    )
    print(f"OFFICIAL BPB ({ck_dir.name}):\n{proc.stdout}", flush=True)
    scores: dict = {"results_json": str(found[0])}
    for line in proc.stdout.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                scores[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return scores


def _run_pr149_gpu(ck_dir: Path) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(ck_dir), trust_remote_code=True, dtype=torch.float32).cuda().eval()
    torch.manual_seed(123)
    x = torch.randint(2, 16384, (2, 128), device="cuda")
    x[:, 0] = 1
    x_fut = x.clone()
    x_fut[:, 64:] = torch.randint(2, 16384, (2, 64), device="cuda")
    with torch.no_grad():
        l2 = m(x).logits
        l1 = m(x[:1]).logits
        lf = m(x_fut).logits
    res = {
        "future_diff": float((l2[:, :64] - lf[:, :64]).abs().max().item()),
        "batch_diff": float((l2[:1] - l1).abs().max().item()),
        "logsumexp_err": float(l2.logsumexp(dim=-1).abs().max().item()),
    }
    del m
    torch.cuda.empty_cache()
    print(f"PR149 ({ck_dir.name}): {json.dumps(res)}", flush=True)
    assert res["future_diff"] == 0.0 and res["batch_diff"] < 1e-4 and res["logsumexp_err"] < 1e-5, res
    return res


@app.function(image=image_v5, volumes={VOL_PATH: vol}, gpu="B200", cpu=8, memory=49152, timeout=1800)
def prep_and_verify_remote() -> dict:
    sys.path.insert(0, "/code")
    import torch
    from train_v5 import ensure_shard0_cache, ensure_tokenizer
    from modeling_v5 import GolfoTitanV5ForCausalLM, build_tokenizer_tables_v5, make_v5_config
    from optim_v5 import NorMuonV5Optim
    from flops_audit_v5 import audit_flops_v5

    vol.reload()
    cache_dir = Path(VOL_PATH) / "cache"
    tok_p = ensure_tokenizer(cache_dir)
    ensure_shard0_cache(cache_dir)
    _ensure_eval_repo()
    vol.commit()

    vocab = json.loads(tok_p.read_text(encoding="utf-8"))["model"]["vocab"]
    tbl = build_tokenizer_tables_v5(vocab)

    audits = {}
    for preset, max_rows, stride in [
        ("v5_b0_ctrl", 763_904, 1),
        ("v5_b1_eff", 829_952, 2),
        ("v5_full", 829_952, 2),
    ]:
        cfg = make_v5_config(preset, tbl["morph_vocab_size"], tbl["morph_nnz"], tbl["canon_vocab_size"])
        net = GolfoTitanV5ForCausalLM(cfg).cuda().train()
        net.load_tokenizer_tables(tbl)
        opt = NorMuonV5Optim(net, batch=64, ns_iters=6, expert_ns_iters=6, expert_ortho_stride=stride)
        rep = audit_flops_v5(net, opt, batch=64, micro=32, steps=max_rows // 64, seq_len=1000, device="cuda")
        # Quick GPU FP32 causality check on full model
        net.eval()
        g = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randint(2, 16384, (2, 128), generator=g, device="cuda")
        x[:, 0] = 1
        x2 = x[:1].clone()
        x2[:, 64:] = torch.randint(2, 16384, (1, 64), generator=g, device="cuda")
        with torch.no_grad():
            ob = net(x).logits
            o0 = net(x[:1]).logits
            om = net(x2).logits
        pr149 = {
            "future_diff": float((o0[:, :64] - om[:, :64]).abs().max().item()),
            "batch_diff": float((ob[:1] - o0).abs().max().item()),
            "logsumexp_err": float(ob.logsumexp(dim=-1).abs().max().item()),
        }
        audits[preset] = {
            "totales": rep["parametros"]["totales"],
            "activos": rep["parametros"]["activos"],
            "ratio_buffers_pct": rep["parametros"]["ratio_buffers_pct"],
            "flops_6nd": rep["flops_6nd_active"],
            "flops_ext": rep["flops_extended_causal"],
            "flops_reported": rep["flops_reported"],
            "margin_pf": rep["margin_pf"],
            "within_cap": rep["within_minigolfo_cap"],
            "pr149": pr149,
        }
        del net, opt
        torch.cuda.empty_cache()

    print("V5_AUDITS_SUMMARY:", json.dumps(audits, indent=2), flush=True)
    return audits


@app.function(image=image_v5, volumes={VOL_PATH: vol}, gpu="B200", cpu=8, memory=49152, timeout=3600)
def run_ablation_arm_remote(arm: dict) -> dict:
    vol.reload()
    out_dir = Path(VOL_PATH) / "ablations" / arm["name"]
    cache_dir = Path(VOL_PATH) / "cache"
    cmd = [
        sys.executable, "/code/train_v5.py",
        "--preset", arm["preset"],
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(arm.get("seed", 101)),
        "--max-rows", str(arm["max_rows"]),
        "--wrap-rows", str(arm["wrap_rows"]),
        "--batch", "64",
        "--micro", "32",
        "--cuts", "100",
        "--ns-iters", "6",
        "--expert-ns-iters", "6",
        "--expert-ortho-stride", str(arm.get("stride", 1)),
        "--wrouter-wiki-boost", str(arm.get("wrouter_wiki_boost", 1.0)),
        "--ema-rate", "0.0050",
        "--eval-proxy",
        "--allow-over-cap",
    ]
    if arm.get("byte_loss_norm"):
        cmd.append("--byte-loss-norm")
    if arm.get("antimem_v2"):
        cmd.append("--antimem-v2")
    print(f"RUNNING ARM {arm['name']}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()
    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {
        "name": arm["name"],
        "preset": arm["preset"],
        "horas_gpu": resumen["horas_gpu"],
        "tokens_por_s": resumen["tokens_por_s"],
        "vram_max_gb": resumen["vram_max_gb"],
        "activos": resumen["parametros_activos"],
        "proxy_ema": (resumen.get("proxy_eval") or {}).get("ema"),
        "proxy_raw": (resumen.get("proxy_eval") or {}).get("raw"),
    }


@app.function(image=image_v5, volumes={VOL_PATH: vol}, gpu="B200", cpu=8, memory=49152, timeout=14400)
def run_full_remote(
    preset: str = "v5_b0_ctrl",
    run_name: str = "golfo-titan-v5-s102",
    max_rows: int = 760_832,
    wrap_rows: int = 500_000,
    seed: int = 102,
    expert_ortho_stride: int = 1,
    wrouter_wiki_boost: float = 1.0,
    byte_loss_norm: bool = False,
    antimem_v2: bool = True,
    tail_swa: bool = False,
) -> dict:
    vol.reload()
    out_dir = Path(VOL_PATH) / "runs" / run_name
    cache_dir = Path(VOL_PATH) / "cache"
    cmd = [
        sys.executable, "/code/train_v5.py",
        "--preset", preset,
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--seed", str(seed),
        "--max-rows", str(max_rows),
        "--wrap-rows", str(wrap_rows),
        "--batch", "64",
        "--micro", "32",
        "--cuts", "10,25,50,75,100",
        "--ns-iters", "6",
        "--expert-ns-iters", "6",
        "--expert-ortho-stride", str(expert_ortho_stride),
        "--wrouter-wiki-boost", str(wrouter_wiki_boost),
        "--ema-rate", "0.0020",
    ]
    if byte_loss_norm:
        cmd.append("--byte-loss-norm")
    if antimem_v2:
        cmd.append("--antimem-v2")
    if tail_swa:
        cmd.append("--tail-swa")

    print("RUNNING V5 FULL:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results: dict = {}
    pr149 = None
    for ck_name in ("ck_100", "ck_075", "ck_050", "ck_025", "ck_010"):
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            if ck_name == "ck_100":
                pr149 = _run_pr149_gpu(ck_dir)
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name, batch_size="16")

    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    resumen = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
    return {"resumen": resumen, "pr149": pr149, "official_eval": eval_results}


def _build_one_order_worker(args_tuple):
    tok_path, n_s0, row_indices, out_dir_str, order, minc, rare_mask = args_tuple
    import numpy as np
    from pathlib import Path
    import sys
    sys.path.insert(0, "/code")
    from memoria_v2 import build_csr_exact64_tables
    tok_mm = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_s0, 1001))
    info = build_csr_exact64_tables(tok_mm, row_indices, Path(out_dir_str), orders=(order,), minc=minc, rare_mask=rare_mask)
    return order, info["entries"][str(order)]


@app.function(image=image_v5, volumes={VOL_PATH: vol}, cpu=8, memory=98304, timeout=3600)
def build_csr_table_cpu_remote(base_run_name: str, work_name: str, table_spec: dict) -> dict:
    """Construye 1 tabla CSR Exact-64 en contenedor solo-CPU (75x más barato que B200) paralelizando órdenes."""
    import concurrent.futures
    import numpy as np

    sys.path.insert(0, "/code")
    from memoria_v2 import DEFAULT_ORDERS, compute_rare_token_mask, select_stratified_fitset

    vol.reload()
    base_dir = Path(VOL_PATH) / "runs" / base_run_name
    cache_dir = Path(VOL_PATH) / "cache"
    work_dir = Path(VOL_PATH) / "work_memv2" / work_name
    out_dir = work_dir / table_spec["dir_name"]
    if (out_dir / "info.json").is_file():
        return {"dir_name": table_spec["dir_name"], "cached": True}

    receta = json.loads((base_dir / "receta.json").read_text(encoding="utf-8"))
    meta_s0 = json.loads((cache_dir / "shard_0.json").read_text(encoding="utf-8"))
    n_s0 = int(meta_s0["num_rows"])
    tok_path = str(cache_dir / "shard_0_tokens.uint16")
    tok_mm = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_s0, 1001))
    lids = np.asarray(np.memmap(cache_dir / "shard_0_lang.int8", dtype=np.int8, mode="r", shape=(n_s0,))[:500_000])
    is_w = np.asarray(np.memmap(cache_dir / "shard_0_wiki.uint8", dtype=np.uint8, mode="r", shape=(n_s0,))[:500_000])

    kind = table_spec["kind"]
    if kind == "fit_500":
        fit100 = select_stratified_fitset(lids, is_w, 265_000, 365_000, n_wiki_per_lang=320, n_web_per_lang=80)
        keep_m = np.ones(500_000, dtype=bool)
        keep_m[fit100] = False
        row_indices = np.flatnonzero(keep_m).astype(np.int64)
    elif kind == "full_500":
        row_indices = np.arange(500_000, dtype=np.int64)
    else:
        pct = int(table_spec["pct"])
        rows_seen = min(500_000, (int(receta["steps"]) * pct // 100) * int(receta["batch"]))
        if kind == "full_pct":
            row_indices = np.arange(rows_seen, dtype=np.int64)
        else:
            n_w = {10: 50, 25: 60, 50: 70}.get(pct, 60)
            n_b = {10: 13, 25: 15, 50: 18}.get(pct, 15)
            pool_lo = max(0, rows_seen - max(25_000, rows_seen // 4))
            fit_rows = select_stratified_fitset(lids, is_w, pool_lo, rows_seen, n_wiki_per_lang=n_w, n_web_per_lang=n_b)
            keep_m = np.ones(rows_seen, dtype=bool)
            keep_m[fit_rows] = False
            row_indices = np.flatnonzero(keep_m).astype(np.int64)

    out_dir.mkdir(parents=True, exist_ok=True)
    rare_mask = compute_rare_token_mask(tok_mm, row_indices)
    np.save(out_dir / "rare_mask.npy", rare_mask.astype(np.uint8))

    orders = DEFAULT_ORDERS
    # Paralelizar hasta 3 órdenes simultáneos en 96 GB RAM (~3x más rápido sin presión de memoria)
    work_items = [(tok_path, n_s0, row_indices, str(out_dir), o, 2, rare_mask) for o in orders]
    entries = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for o, ent in ex.map(_build_one_order_worker, work_items):
            entries[str(o)] = ent

    bytes_total = sum(
        (out_dir / f"{pfx}_{o}.npy").stat().st_size
        for o in orders
        for pfx in ("ck", "cb", "cs", "coff", "ptok", "pa")
    )
    info = {
        "n_rows": int(len(row_indices)),
        "orders": list(orders),
        "minc": 2,
        "entries": entries,
        "bytes_total": int(bytes_total),
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(f"[CPU-TABLE DONE] {table_spec['dir_name']}: {len(row_indices):,} rows, {bytes_total/1e6:.1f} MB", flush=True)
    return {"dir_name": table_spec["dir_name"], "n_rows": int(len(row_indices)), "mb": round(bytes_total / 1e6, 2)}


@app.function(image=image_v5, volumes={VOL_PATH: vol}, gpu="B200", cpu=16, memory=65536, timeout=7200)
def run_memoria_v2_remote(base_run_name: str, out_run_name: str, work_name: str, steps: int = 200) -> dict:
    vol.reload()
    base_dir = Path(VOL_PATH) / "runs" / base_run_name
    out_dir = Path(VOL_PATH) / "runs" / out_run_name
    cache_dir = Path(VOL_PATH) / "cache"
    work_dir = Path(VOL_PATH) / "work_memv2" / work_name
    cmd = [
        sys.executable, "/code/fit_memoria_v2.py",
        "--run", str(base_dir),
        "--out", str(out_dir),
        "--cache-dir", str(cache_dir),
        "--work-dir", str(work_dir),
        "--cuts", "10,25,50,75,100",
        "--steps", str(steps),
        "--batch-size", "16",
    ]
    print("RUNNING MEMORIA V2:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    eval_results: dict = {}
    pr149 = None
    for ck_name in ("ck_100", "ck_075", "ck_050", "ck_025", "ck_010"):
        ck_dir = out_dir / ck_name
        if ck_dir.is_dir():
            if ck_name == "ck_100":
                pr149 = _run_pr149_gpu(ck_dir)
            eval_results[ck_name] = _run_official_eval(ck_dir, out_dir / "eval_bpb" / ck_name, batch_size="16")

    (out_dir / "official_eval_summary.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    rep = json.loads((out_dir / "memoria_v2_report.json").read_text(encoding="utf-8"))
    return {"report": rep, "pr149": pr149, "official_eval": eval_results}


@app.function(
    image=image_v5,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-write-secret")],
    cpu=4,
    memory=16384,
    timeout=1800,
)
def publish_hf_remote(run_name: str, repo_suffix: str, card_md: str) -> dict:
    from huggingface_hub import HfApi
    import tempfile

    vol.reload()
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    user = api.whoami()["name"]
    repo_id = f"{user}/{repo_suffix}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    run_dir = Path(VOL_PATH) / "runs" / run_name
    with tempfile.TemporaryDirectory(prefix="hf_v5_") as td:
        stage = Path(td)
        for ck in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
            dst = stage / ck
            dst.mkdir(parents=True)
            for p in (run_dir / ck).iterdir():
                if p.is_file():
                    (dst / p.name).symlink_to(p.resolve())
        (stage / "README.md").write_text(card_md, encoding="utf-8")
        api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(stage), commit_message=f"Publica 5 cortes ({run_name})")
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    return {"repo": repo_id, "revision": info.sha}


@app.local_entrypoint()
def prep_and_verify():
    res = prep_and_verify_remote.remote()
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_ablations():
    # 5 brazos en paralelo sobre 5× B200 (~5-6 min de reloj, ~$2.50 total!):
    # - B0_ctrl, B1_eff, B2_canon_router, B3_delta_asym: 1.000 pasos (64 M tok, fresh [0:64k))
    # - B4_ctrl_2ep vs B4_antimem_2ep: 1.000 pasos sobre wrap_rows=38400 (1,67 épocas reales!)
    arms = [
        {"name": "b0_ctrl_s101", "preset": "v5_b0_ctrl", "max_rows": 64000, "wrap_rows": 496000, "stride": 1, "wrouter_wiki_boost": 1.0},
        {"name": "b1_eff_s101", "preset": "v5_b1_eff", "max_rows": 64000, "wrap_rows": 496000, "stride": 2, "wrouter_wiki_boost": 1.0},
        {"name": "b2_canon_router_s101", "preset": "v5_b2_canon_router", "max_rows": 64000, "wrap_rows": 496000, "stride": 1, "wrouter_wiki_boost": 2.5, "byte_loss_norm": True},
        {"name": "b3_delta_asym_s101", "preset": "v5_b3_delta_asym", "max_rows": 64000, "wrap_rows": 496000, "stride": 1, "wrouter_wiki_boost": 1.0},
        {"name": "b4_ctrl_167ep_s101", "preset": "v5_b1_eff", "max_rows": 64000, "wrap_rows": 38400, "stride": 2, "wrouter_wiki_boost": 1.0, "antimem_v2": False},
        {"name": "b4_antimem_167ep_s101", "preset": "v5_b1_eff", "max_rows": 64000, "wrap_rows": 38400, "stride": 2, "wrouter_wiki_boost": 1.0, "antimem_v2": True},
    ]
    results = list(run_ablation_arm_remote.map(arms))
    out_p = Path("resultados/v5/ablations_modal.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("ABLATIONS_RESULTS:")
    for r in results:
        pe = r.get("proxy_ema") or {}
        pr = r.get("proxy_raw") or {}
        print(
            f"  {r['name']:24s} | act={r['activos']/1e6:5.2f}M | tok/s={r['tokens_por_s']:6d} | "
            f"h={r['horas_gpu']:.3f} | EMA_exam={pe.get('proxy_bpb_exam')} | RAW_exam={pr.get('proxy_bpb_exam')} | "
            f"wiki={pe.get('wiki')}"
        )


@app.local_entrypoint()
def run_v5_full(
    preset: str = "v5_b0_ctrl",
    run_name: str = "golfo-titan-v5-s102",
    max_rows: int = 760_832,
    seed: int = 102,
    expert_ortho_stride: int = 1,
    wrouter_wiki_boost: float = 1.0,
    byte_loss_norm: bool = False,
    antimem_v2: bool = True,
    tail_swa: bool = False,
):
    res = run_full_remote.remote(
        preset=preset,
        run_name=run_name,
        max_rows=max_rows,
        seed=seed,
        expert_ortho_stride=expert_ortho_stride,
        wrouter_wiki_boost=wrouter_wiki_boost,
        byte_loss_norm=byte_loss_norm,
        antimem_v2=antimem_v2,
        tail_swa=tail_swa,
    )
    out_p = Path(f"resultados/v5/{run_name}_modal_summary.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_memoria_v2(
    base_run_name: str = "golfo-titan-v5-s102",
    out_run_name: str = "golfo-titan-v5-memoria-v21-s102",
    work_name: str = "golfo-titan-v5-memoria-v2-s102",
    steps: int = 200,
):
    # Fase 1: reutilizar 7 tablas cacheadas y construir SOLO T_fit_498400_v21 en solo-CPU (~3.5 min, ~$0.05!)
    specs = [
        {"dir_name": "T_fit_ck_010", "kind": "fit_pct", "pct": 10},
        {"dir_name": "T_full_ck_010", "kind": "full_pct", "pct": 10},
        {"dir_name": "T_fit_ck_025", "kind": "fit_pct", "pct": 25},
        {"dir_name": "T_full_ck_025", "kind": "full_pct", "pct": 25},
        {"dir_name": "T_fit_ck_050", "kind": "fit_pct", "pct": 50},
        {"dir_name": "T_full_ck_050", "kind": "full_pct", "pct": 50},
        {"dir_name": "T_fit_498400_v21", "kind": "fit_500"},
        {"dir_name": "T_full_500000", "kind": "full_500"},
    ]
    print("FASE 1: Verificando/construyendo tablas CSR-64 en solo-CPU...", flush=True)
    tbl_res = list(
        build_csr_table_cpu_remote.map(
            [base_run_name] * len(specs),
            [work_name] * len(specs),
            specs,
        )
    )
    print("TABLAS_CSR64_LISTAS:", json.dumps(tbl_res, indent=2), flush=True)

    # Fase 2: ajuste CV-4 (tau=1.0 fijo) + Zero-Loss Table Swap + PR #149 + eval oficial 5/5 FP32 en 1× B200!
    res = run_memoria_v2_remote.remote(
        base_run_name=base_run_name,
        out_run_name=out_run_name,
        work_name=work_name,
        steps=steps,
    )
    out_p = Path(f"resultados/v5/{out_run_name}_modal_summary.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def publish_hf(
    run_name: str,
    repo_suffix: str,
    card_file: str,
):
    card_md = Path(card_file).read_text(encoding="utf-8")
    res = publish_hf_remote.remote(run_name=run_name, repo_suffix=repo_suffix, card_md=card_md)
    print("HF_PUBLISHED:", json.dumps(res, indent=2))
