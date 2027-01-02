"""Entrenador autocontenido Golfo-Titán v5 para Modal B200 y Spark GB10 (<=500k filas distintas).

Soporta:
- Ablaciones A/B rápidas sobre held-out interno estratificado `[496000:500000)` (solo shard 0, NUNCA examen).
- Corrida completa `1,66` épocas (`829.952` filas = `12.968` pasos × `B=64`, `filas_repetidas=329.952`)
  o `1,53` épocas, con auditoría dual `max(6ND, FlopCounterMode MATH+X) <= 3e17` antes del paso 1.
- Palancas de entrenamiento Ronda 7 (Gemini Carbon):
  * `--wrouter-wiki-boost` (acopla wRouter a Wiki, ej. 2.5 vs 1.0)
  * `--byte-loss-norm` (normaliza la pérdida por bytes reales excluyendo y==<eos>)
  * `--antimem-v2` (Confidence-Damping η=0.25→0 + HashKey-Blank 0.10 + Topk-Drop 0.12 + wd_pairs 0.025→0.045 en Vuelta 2)
  * `--expert-ortho-stride 2` (ahorra ~9,5 PF en ext)
  * `Tail-SWA(0.91..1.00) + EMA(0.0020)` post-freeze router.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_v5 import MINIGOLFO_CAP, audit_flops_v5
from modeling_v5 import GolfoTitanV5ForCausalLM, build_tokenizer_tables_v5, make_v5_config
from optim_v5 import NorMuonV5Optim

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD0_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SEQ_LEN = 1000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    official = REPO_ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    if official.is_file() and sha256_file(official) == TOKENIZER_SHA256:
        return official
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
        return tok_path
    tmp = tok_path.with_name(f"tokenizer.{os.getpid()}.tmp")
    urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    if sha256_file(tmp) != TOKENIZER_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError("Tokenizer SHA256 mismatch")
    os.replace(tmp, tok_path)
    return tok_path


def ensure_shard0_cache(cache_dir: Path) -> tuple[Path, Path, Path, int]:
    import pyarrow.parquet as pq

    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / "shard_0.json"
    tok_f = cache_dir / "shard_0_tokens.uint16"
    lang_f = cache_dir / "shard_0_lang.int8"
    wiki_f = cache_dir / "shard_0_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    local_parquet = REPO_ROOT / "datos" / "data" / "train-00000-of-00004.parquet"
    if local_parquet.is_file() and sha256_file(local_parquet) == SHARD0_SHA:
        p = local_parquet
    else:
        from huggingface_hub import hf_hub_download

        p = Path(hf_hub_download(DATA_REPO, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=DATA_REV))
        if sha256_file(p) != SHARD0_SHA:
            raise ValueError(f"SHA256 incorrecto en shard 0: {p}")

    avail = set(pq.ParquetFile(p).schema_arrow.names)
    cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
    tbl = pq.read_table(p, columns=cols)
    toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, SEQ_LEN + 1).astype(np.uint16)
    n = toks.shape[0]
    lids = np.zeros(n, dtype=np.int8)
    is_w = np.zeros(n, dtype=np.uint8)
    lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
    if "lang" in cols:
        for idx, l in enumerate(tbl.column("lang").combine_chunks().to_pylist()):
            lids[idx] = lmap.get(str(l).lower(), 0)
    if "source" in cols:
        for idx, src in enumerate(tbl.column("source").combine_chunks().to_pylist()):
            if "wiki" in str(src).lower():
                is_w[idx] = 1

    pid = os.getpid()
    for arr, dst in ((toks, tok_f), (lids, lang_f), (is_w, wiki_f)):
        tmp = dst.with_name(dst.name + f".{pid}.tmp")
        arr.tofile(tmp)
        os.replace(tmp, dst)
    r_tmp = ready.with_name(ready.name + f".{pid}.tmp")
    r_tmp.write_text(json.dumps({"shard": 0, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_shard0_prefix(cache_dir: Path, distinct_rows: int):
    assert 0 < distinct_rows <= 500_000, f"Regla estricta Minigolfo: distinct_rows={distinct_rows} > 500000"
    tok_f, lang_f, wiki_f, n = ensure_shard0_cache(cache_dir)
    assert distinct_rows <= n
    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
    return tok_mm, np.array(l_mm[:distinct_rows], dtype=np.int8), np.array(w_mm[:distinct_rows], dtype=np.uint8), l_mm, w_mm


def slice_wrap_2d(mm: np.memmap, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return np.asarray(mm[s0:e0], dtype=np.int64)
    parts = [np.asarray(mm[s0:wrap_rows], dtype=np.int64)]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(np.asarray(mm[0:take], dtype=np.int64))
        rem -= take
    return np.concatenate(parts, axis=0)


def slice_wrap_1d(arr: np.ndarray, start: int, end: int, wrap_rows: int) -> np.ndarray:
    s0 = start % wrap_rows
    e0 = s0 + (end - start)
    if e0 <= wrap_rows:
        return arr[s0:e0]
    parts = [arr[s0:wrap_rows]]
    rem = e0 - wrap_rows
    while rem > 0:
        take = min(wrap_rows, rem)
        parts.append(arr[0:take])
        rem -= take
    return np.concatenate(parts, axis=0)


def compute_row_weights(lids: np.ndarray, is_w: np.ndarray, lang_alpha: float, byte_lang_beta: float, wiki_boost: float) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


@torch.no_grad()
def eval_internal_proxy_v5(
    net: GolfoTitanV5ForCausalLM,
    state_dict: dict,
    tok_mm: np.memmap,
    l_mm: np.memmap,
    w_mm: np.memmap,
    tok_bytes_np: np.ndarray,
    device: str,
    start_row: int = 496_000,
    end_row: int = 500_000,
    max_per_bucket: int = 160,
    batch_size: int = 32,
) -> dict:
    """Evalúa BPB interno estratificado sobre cola de shard 0 [496k:500k) (NUNCA examen)."""
    l_slice = np.asarray(l_mm[start_row:end_row], dtype=np.int8)
    w_slice = np.asarray(w_mm[start_row:end_row], dtype=np.uint8)
    chosen: list[int] = []
    for li in range(4):
        for dw in (1, 0):
            idxs = np.flatnonzero((l_slice == li) & (w_slice == dw))[:max_per_bucket]
            chosen.extend((start_row + idxs).tolist())
    chosen_arr = np.array(chosen, dtype=np.int64)
    toks = np.asarray(tok_mm[chosen_arr], dtype=np.int64)
    lids = np.asarray(l_mm[chosen_arr], dtype=np.int8)
    is_w = np.asarray(w_mm[chosen_arr], dtype=np.uint8)

    y_all = toks[:, 1:]
    valid_m = (y_all != 1)
    row_bytes = (tok_bytes_np[y_all] * valid_m).sum(axis=-1).astype(np.float64)

    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()

    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.no_grad():
            _, tok_nll, _ = net.objective(ids_in, y_tg, use_grouped_mm=True)
        nll_sums[pos:end] = (tok_nll * (y_tg != 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)

    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"n_rows": int(n), "rows_range": [start_row, end_row], "wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            b_sum = float(row_bytes[m].sum())
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, b_sum)), 6)
        out["exam_mix"][lang] = round(0.862 * out["wiki"][lang] + 0.138 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def save_hf_checkpoint_v5(net: GolfoTitanV5ForCausalLM, state_dict: dict, tok_path: Path, dst: Path) -> str:
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    (tmp / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(SCRIPT_DIR / "modeling_v5.py", tmp / "modeling_v5.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_v5.GolfoTitanV5Config",
        "AutoModelForCausalLM": "modeling_v5.GolfoTitanV5ForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    sha = sha256_file(tmp / "model.safetensors")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    return sha


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net, ema, tail_swa, tail_cnt: int, opt, shas: dict):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None),
        "tail_swa": ({k: v.detach().cpu() for k, v in tail_swa.items()} if tail_swa is not None else None),
        "tail_cnt": int(tail_cnt),
        "opt": opt.state_dict(),
        "shas": dict(shas),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net, ema, tail_swa, opt, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(device))
    if tail_swa is not None and payload.get("tail_swa") is not None:
        for k, v in payload["tail_swa"].items():
            tail_swa[k].copy_(v.to(device))
    opt.load_state_dict(payload["opt"], device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0)), int(payload.get("tail_cnt", 0)), dict(payload.get("shas", {}))


def dropout_schedule(frac: float, enabled: bool = True) -> tuple[float, float, float, float]:
    if not enabled:
        return 0.0, 0.0, 0.0, 0.0
    if frac < 0.58:
        return 0.08, 0.08, 0.02, 0.02
    if frac < 0.88:
        return 0.12, 0.12, 0.03, 0.04
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    return (
        0.12 * (1.0 - p) + 0.03 * p,
        0.12 * (1.0 - p) + 0.03 * p,
        0.03 * (1.0 - p),
        0.04 * (1.0 - p),
    )


def antimem_schedule(frac: float, enabled: bool) -> tuple[float, float, float, float]:
    """(hash_blank, topk_drop, conf_damp_eta, wd_pairs) para Vuelta 2 con recocido estricto a 0."""
    if not enabled:
        return 0.0, 0.0, 0.0, 0.03
    if frac < 0.58:
        return 0.0, 0.0, 0.0, 0.025
    if frac < 0.88:
        return 0.10, 0.12, 0.25, 0.045
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    return (
        0.10 * (1.0 - p),
        0.12 * (1.0 - p),
        0.25 * (1.0 - p),
        0.045 * (1.0 - p) + 0.03 * p,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Entrena Golfo-Titán v5 (Modal B200 / Spark GB10)")
    ap.add_argument("--preset", choices=("v5_b0_ctrl", "v5_b1_eff", "v5_b2_canon_router", "v5_b3_delta_asym", "v5_full", "v5_tiny"), default="v5_full")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("resultados/frontera/cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=829_952, help="Total filas (829952 = 12968x64 = 1.66 ep)")
    ap.add_argument("--wrap-rows", type=int, default=500_000, help="Tope filas distintas secuenciales (<= 500000)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--ns-iters", type=int, default=6)
    ap.add_argument("--expert-ns-iters", type=int, default=6)
    ap.add_argument("--expert-ortho-stride", type=int, default=2)
    ap.add_argument("--wrouter-wiki-boost", type=float, default=2.5)
    ap.add_argument("--byte-loss-norm", action="store_true")
    ap.add_argument("--antimem-v2", action="store_true")
    ap.add_argument("--tail-swa", action="store_true")
    ap.add_argument("--no-ademamix", action="store_true")
    ap.add_argument("--lr-matrix", type=float, default=0.0125)
    ap.add_argument("--lr-tokens", type=float, default=0.008)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0016)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--wd-matrix", type=float, default=0.025)
    ap.add_argument("--wd-pairs", type=float, default=0.03)
    ap.add_argument("--wd-head", type=float, default=0.015)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.0020)
    ap.add_argument("--router-gamma", type=float, default=0.005)
    ap.add_argument("--router-freeze-frac", type=float, default=0.90)
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--allow-over-cap", action="store_true", help="Solo para ablaciones cortas sin envío")
    return ap


def run_training(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.batch
    micro = min(args.micro, batch)
    while batch % micro != 0 and micro > 1:
        micro -= 1
    steps = args.max_rows // batch
    total_rows = steps * batch
    wrap_rows = int(args.wrap_rows)
    assert 0 < wrap_rows <= 500_000, f"wrap_rows debe estar en (0, 500000], recibido {wrap_rows}"
    distinct_rows = min(total_rows, wrap_rows)
    filas_repetidas = max(0, total_rows - distinct_rows)

    tok_path = ensure_tokenizer(args.cache_dir)
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    tok_tables = build_tokenizer_tables_v5(vocab)

    torch.manual_seed(args.seed)
    cfg = make_v5_config(
        args.preset,
        morph_vocab_size=int(tok_tables["morph_vocab_size"]),
        morph_nnz=int(tok_tables["morph_nnz"]),
        canon_vocab_size=int(tok_tables["canon_vocab_size"]),
    )
    net = GolfoTitanV5ForCausalLM(cfg).to(device).train()
    net.load_tokenizer_tables(tok_tables)

    opt = NorMuonV5Optim(
        net,
        batch=batch,
        lr_matrix=args.lr_matrix,
        lr_tokens=args.lr_tokens,
        lr_pairs=args.lr_pairs,
        lr_head=args.lr_head,
        lr_scalar=args.lr_scalar,
        wd_matrix=args.wd_matrix,
        wd_pairs=args.wd_pairs,
        wd_head=args.wd_head,
        ns_iters=args.ns_iters,
        expert_ns_iters=args.expert_ns_iters,
        expert_ortho_stride=args.expert_ortho_stride,
        use_polar_express=True,
        warmup=max(1, round(30 * (64.0 / batch))),
        ramp=max(1, round(600 * (64.0 / batch))),
        decay_frac=args.decay_frac,
        decay_shape="sqrt",
        floor=args.lr_floor,
        cautious_wd=True,
        use_ademamix=not args.no_ademamix,
    )

    ema_rate = float(args.ema_rate)
    use_ema = ema_rate > 0.0
    ema = {k: v.clone() for k, v in net.state_dict().items()} if use_ema else None
    tail_swa = {k: torch.zeros_like(v) for k, v in net.state_dict().items()} if args.tail_swa else None
    tail_cnt = 0

    seq_len = min(SEQ_LEN, cfg.max_position_embeddings)
    budget_run = audit_flops_v5(net, opt, batch, micro, steps, seq_len, device, use_ema=use_ema)
    print("BUDGET_V5_RUN:", json.dumps(budget_run), flush=True)
    if (not args.allow_over_cap) and (not budget_run["within_minigolfo_cap"]):
        raise ValueError(
            f"Preset {args.preset} excede 3e17 FLOPs: {budget_run['flops_reported']} > {MINIGOLFO_CAP}"
        )
    if args.audit_only:
        return budget_run

    tok_mm, lids, is_wiki, l_mm, w_mm = open_shard0_prefix(args.cache_dir, distinct_rows)

    rw_p1 = compute_row_weights(lids, is_wiki, lang_alpha=0.60, byte_lang_beta=0.50, wiki_boost=1.60)
    rw_p2 = compute_row_weights(lids, is_wiki, lang_alpha=0.90, byte_lang_beta=0.78, wiki_boost=4.50)
    rw_p3 = compute_row_weights(lids, is_wiki, lang_alpha=0.98, byte_lang_beta=0.90, wiki_boost=6.20)
    rbw_all = compute_row_weights(lids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.70, wiki_boost=args.wrouter_wiki_boost)

    start_step, elapsed_prev, shas = 0, 0.0, {}
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev, tail_cnt, shas = load_snapshot(resume_file, net, ema, tail_swa, opt, device)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}

    use_compile = (not args.no_compile) and device.startswith("cuda")
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective

    meta = {
        "preset": args.preset,
        "seed": args.seed,
        "batch": batch,
        "micro": micro,
        "steps": steps,
        "tokens": total_rows * seq_len,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": round(total_rows / float(distinct_rows), 4),
        "expert_ortho_stride": args.expert_ortho_stride,
        "wrouter_wiki_boost": args.wrouter_wiki_boost,
        "byte_loss_norm": args.byte_loss_norm,
        "antimem_v2": args.antimem_v2,
        "tail_swa": args.tail_swa,
        "budget_run": budget_run,
        "config": cfg.to_dict(),
    }
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys] if ema is not None else None
    tail_vals = [tail_swa[k] for k in float_keys] if tail_swa is not None else None
    t0 = time.monotonic()
    last_save = t0

    z_scale_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    lex_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    eng_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    res_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    rt_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    hblank_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    topkdrop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    cdamp_t = torch.tensor(0.0, device=device, dtype=torch.float32)

    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, steps):
            step = i + 1
            frac = step / max(1.0, float(steps))
            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            bal_loads_acc = torch.zeros((cfg.num_hidden_layers, cfg.moe_experts), device=device, dtype=torch.float32)
            unw_acc = 0.0

            s_idx, e_idx = i * batch, step * batch
            tok_np = slice_wrap_2d(tok_mm, s_idx, e_idx, wrap_rows=distinct_rows)
            lid_np = slice_wrap_1d(lids, s_idx, e_idx, wrap_rows=distinct_rows)
            rbw_np = slice_wrap_1d(rbw_all, s_idx, e_idx, wrap_rows=distinct_rows)

            if frac <= 0.60:
                p = frac / 0.60
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) + p * w1).astype(np.float32)
            elif frac <= 0.85:
                p = (frac - 0.60) / 0.25
                w1 = slice_wrap_1d(rw_p1, s_idx, e_idx, wrap_rows=distinct_rows)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w1 + p * w2).astype(np.float32)
            else:
                p = min(1.0, (frac - 0.85) / 0.15)
                w2 = slice_wrap_1d(rw_p2, s_idx, e_idx, wrap_rows=distinct_rows)
                w3 = slice_wrap_1d(rw_p3, s_idx, e_idx, wrap_rows=distinct_rows)
                rw_np = ((1.0 - p) * w2 + p * w3).astype(np.float32)

            z_scale = 1.0 - 0.5 * max(0.0, (frac - 0.60) / 0.40)
            ld, ed, rd, rtd = dropout_schedule(frac, enabled=not args.no_dropout)
            hb, tkd, ceta, wdp = antimem_schedule(frac, enabled=args.antimem_v2)
            if args.antimem_v2:
                opt.set_pairs_wd(wdp)

            z_scale_t.fill_(z_scale)
            lex_drop_t.fill_(ld)
            eng_drop_t.fill_(ed)
            res_drop_t.fill_(rd)
            rt_drop_t.fill_(rtd)
            hblank_t.fill_(hb)
            topkdrop_t.fill_(tkd)
            cdamp_t.fill_(ceta)

            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                b_rbw = torch.from_numpy(rbw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                    part, tok_nll, b_loads = obj_fn(
                        b_tok[:, :seq_len],
                        b_tok[:, 1 : seq_len + 1],
                        row_weights=b_rw,
                        global_rw_norm=True,
                        z_loss_scale=z_scale_t,
                        router_row_weights=b_rbw,
                        lex_drop=lex_drop_t,
                        engram_drop=eng_drop_t,
                        resid_drop=res_drop_t,
                        routed_drop=rt_drop_t,
                        hash_blank=hblank_t,
                        topk_drop=topkdrop_t,
                        conf_damp_eta=cdamp_t,
                        byte_loss_norm=args.byte_loss_norm,
                        use_grouped_mm=True,
                    )
                    scaled = part * (micro / batch)
                scaled.backward()
                loss_acc += scaled.detach()
                bal_loads_acc += b_loads
                rn = tok_nll.mean(dim=-1).cpu().numpy()
                unw_acc += float(rn.mean()) * (micro / batch)
                for lv, nv in zip(lid_np[m0:m1], rn):
                    lang_sum[int(lv)] += float(nv)
                    lang_cnt[int(lv)] += 1

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)

            f_end = args.router_freeze_frac
            f_start = max(0.0, f_end - 0.05)
            f_i = i / max(1, steps - 1)
            if f_i < f_start:
                gamma = args.router_gamma
            elif f_i < f_end:
                gamma = args.router_gamma * (f_end - f_i) / max(1e-6, f_end - f_start)
            else:
                gamma = 0.0
            net.apply_router_bias_update(bal_loads_acc, gamma)

            if ema_vals is not None:
                alpha = max(1.0 / step, ema_rate)
                torch._foreach_lerp_(ema_vals, params, alpha)

            if tail_vals is not None and frac >= 0.91:
                tail_cnt += 1
                torch._foreach_lerp_(tail_vals, params, 1.0 / float(tail_cnt))

            if step <= 3 or step % 100 == 0 or step in cuts or step == steps:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "tokens": step * batch * seq_len,
                    "loss": round(float(loss_acc), 5),
                    "unw_nll": round(unw_acc, 5),
                    "lang_nll": {l: round(lang_sum[k] / max(1, lang_cnt[k]), 5) for k, l in enumerate(("es", "ca", "gl", "eu"))},
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
                    "sec": round(elapsed, 2),
                    "tok_s": round((step * batch * seq_len) / max(1e-6, elapsed), 1),
                    "vram_gib": round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
                }
                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                line = json.dumps(rec)
                print(line, file=stream)
                print(line, flush=True)
                if step < steps and (time.monotonic() - last_save) >= 600.0:
                    save_snapshot(resume_file, step, elapsed, net, ema, tail_swa, tail_cnt, opt, shas)
                    last_save = time.monotonic()

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                export_sd = ema if ema is not None else net.state_dict()
                shas[ck_name] = save_hf_checkpoint_v5(net, export_sd, tok_path, args.out / ck_name)
                if cuts[step] == 100 and tail_swa is not None and tail_cnt > 0 and ema is not None:
                    # Mezcla 50/50 EMA + Tail-SWA (misma cuenca post-freeze router)
                    blend_sd = {}
                    for k, v in ema.items():
                        if v.is_floating_point():
                            blend_sd[k] = 0.5 * v + 0.5 * tail_swa[k]
                        else:
                            blend_sd[k] = v
                    shas["ck_100_tailswa"] = save_hf_checkpoint_v5(net, blend_sd, tok_path, args.out / "ck_100_tailswa")
                print(f"Saved HF checkpoint {ck_name} sha256={shas[ck_name]}", flush=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_sec = elapsed_prev + (time.monotonic() - t0)

    proxy_res = None
    if args.eval_proxy:
        tb_np = tok_tables["token_bytes"].numpy()
        main_sd = ema if ema is not None else net.state_dict()
        proxy_res = {"ema": eval_internal_proxy_v5(net, main_sd, tok_mm, l_mm, w_mm, tb_np, device)}
        if ema is not None:
            proxy_res["raw"] = eval_internal_proxy_v5(net, net.state_dict(), tok_mm, l_mm, w_mm, tb_np, device)
        if tail_swa is not None and tail_cnt > 0 and ema is not None:
            blend_sd = {k: (0.5 * v + 0.5 * tail_swa[k] if v.is_floating_point() else v) for k, v in ema.items()}
            proxy_res["tailswa_blend"] = eval_internal_proxy_v5(net, blend_sd, tok_mm, l_mm, w_mm, tb_np, device)
        print("PROXY_EVAL_V5:", json.dumps(proxy_res), flush=True)

    if resume_file.is_file():
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    resumen = {
        "preset": args.preset,
        "etapa": "minigolfo",
        "semilla": args.seed,
        "tokens": total_rows * seq_len,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": round(total_rows / float(distinct_rows), 4),
        "parametros": int(budget_run["parametros"]["totales"]),
        "parametros_activos": int(budget_run["parametros"]["activos"]),
        "flops_6nd": int(budget_run["flops_6nd_active"]),
        "flops": int(budget_run["flops_reported"]),
        "revision": DATA_REV,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "gpu": gpu_name,
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round((total_rows * seq_len) / max(1e-6, total_sec)),
        "vram_max_gb": round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 3),
        "sha256_safetensors": shas,
        "budget_run": budget_run,
        "proxy_eval": proxy_res,
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN_V5:", json.dumps(resumen), flush=True)
    gc.collect()
    return resumen


def main():
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
