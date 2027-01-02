"""Self-contained Picaro V5 trainer for Parametro Minigolfo strict <=500k rule.

Derived from `train_w7.py` (Iznardo, PR #193; Neorichi, PR #211/#212, Apache-2.0) with:
- Modular V5 architecture & optimizer switches (defaulting to exact moe128 baseline).
- `--stop` for fast IsoFLOP ablations using the full-run schedule.
- `--fast-ema-warmup` (`max(10/(step+10), ema_rate)`) eliminating early-cut init lag.
- Tail Snapshot Averaging (TSA) + blend50 + ema + raw selection at ck_100 on val_proxy.
- Graceful SIGTERM checkpointing & optional thermal guard.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import signal
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit_v6 import MINIGOLFO_CAP, audit_flops_v5
from modeling_picaro_v6 import PicaroV6JointForCausalLM, build_tokenizer_tables, make_v6_config
from optim_picaro_v6 import PicaroV5Optim
from tablas_feed_v6 import TablasV6, table_name_for_row

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SEQ_LEN = 1000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def check_thermal_guard(max_c: float = 95.0) -> None:
    try:
        temps = []
        for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                temps.append(int(p.read_text().strip()) / 1000.0)
            except Exception:
                pass
        if temps and max(temps) >= max_c:
            print(f"THERMAL_GUARD: max_c={max(temps):.1f}C >= {max_c}C, sleeping 15s", flush=True)
            time.sleep(15.0)
    except Exception:
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
        return tok_path
    tmp = tok_path.with_name(f"tokenizer.{os.getpid()}.tmp")
    urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    got = sha256_file(tmp)
    if got != TOKENIZER_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Tokenizer SHA256 mismatch: {got}")
    os.replace(tmp, tok_path)
    return tok_path


def ensure_shard_cache(cache_dir: Path, shard: int = 0) -> tuple[Path, Path, Path, int]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    fname = f"data/train-{shard:05d}-of-00004.parquet"
    p = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))
    if shard in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[shard]:
        raise ValueError(f"Shard {shard} SHA mismatch on {p}")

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
    r_tmp.write_text(json.dumps({"shard": shard, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_shard0_prefix(cache_dir: Path, distinct_rows: int):
    assert distinct_rows <= 500_000, f"Strict Minigolfo rule forbids distinct_rows={distinct_rows} > 500000!"
    tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=0)
    assert distinct_rows <= n
    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
    return tok_mm, np.array(l_mm[:distinct_rows], dtype=np.int8), np.array(w_mm[:distinct_rows], dtype=np.uint8)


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


def load_val_proxy_if_exists(cache_dir: Path) -> dict | None:
    vp = cache_dir / "val_proxy_v1.npz"
    if not vp.is_file():
        return None
    z = np.load(vp)
    return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


@torch.no_grad()
def eval_val_proxy_v5(net: PicaroV5ForCausalLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 16) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = (
        val_bundle["tokens"],
        val_bundle["lids"],
        val_bundle["is_wiki"],
        val_bundle["row_bytes"],
    )
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.no_grad():
            _, tok_nll, _ = net.objective(ids_in, y_tg, use_grouped_mm=True)
        nll_sums[pos:end] = (tok_nll * (y_tg > 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)
    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, float(row_bytes[m].sum()))), 6)
        out["exam_mix"][lang] = round(0.824 * out["wiki"][lang] + 0.176 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def save_hf_checkpoint_v6(net: PicaroV6JointForCausalLM, state_dict: dict, tok_path: Path, dst: Path):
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
    shutil.copyfile(SCRIPT_DIR / "modeling_picaro_v6.py", tmp / "modeling_picaro_v6.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_picaro_v6.PicaroV6JointConfig",
        "AutoModelForCausalLM": "modeling_picaro_v6.PicaroV6JointForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: PicaroV6JointForCausalLM, ema: dict | None, opt):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None),
        "opt": opt.state_dict(),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net: PicaroV6JointForCausalLM, ema: dict | None, opt, device: str):
    payload = torch.load(src_file, map_location="cpu", weights_only=False)
    net.load_state_dict({k: v.to(device) for k, v in payload["model"].items()}, strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(ema[k].device, dtype=ema[k].dtype))
    opt.load_state_dict(payload["opt"], device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0))


def dropout_schedule(frac: float, enabled: bool = True) -> tuple[float, float, float, float]:
    """Epoch-coupled dropout schedule: (lex_drop, engram_drop, resid_drop, routed_drop)."""
    if not enabled:
        return 0.0, 0.0, 0.0, 0.0
    if frac < 0.58:
        return 0.08, 0.08, 0.02, 0.02
    if frac < 0.88:
        return 0.12, 0.12, 0.03, 0.04
    p = min(1.0, max(0.0, (frac - 0.88) / 0.12))
    lex_d = 0.12 * (1.0 - p) + 0.03 * p
    eng_d = 0.12 * (1.0 - p) + 0.03 * p
    res_d = 0.03 * (1.0 - p)
    rt_d = 0.04 * (1.0 - p)
    return lex_d, eng_d, res_d, rt_d


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Picaro V5 Minigolfo contenders")
    ap.add_argument("--preset", choices=("picaro_v5_moe128", "alberti_v4_b_moe128g", "alberti_v4_b", "alberti_v4_a"), default="picaro_v5_moe128")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/pg_cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=761_600, help="Total training rows (761600 = 11900 steps @ B=64)")
    ap.add_argument("--wrap-rows", type=int, default=500_000, help="Distinct sequential rows cap (<= 500000)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--stop", type=int, default=None, help="Early stop step for fast controlled IsoFLOP ablations")
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    # Modular V5 architecture flags (default False / splinekan = exact moe128 baseline)
    ap.add_argument("--use-fp32-head-hygiene", action="store_true")
    ap.add_argument("--use-attn-sinks", action="store_true")
    ap.add_argument("--use-ssmax", action="store_true")
    ap.add_argument("--use-ple-to-v", action="store_true")
    ap.add_argument("--use-sgfb", action="store_true")
    ap.add_argument("--use-bov", action="store_true")
    ap.add_argument("--use-mem-mosaic", action="store_true")
    ap.add_argument("--use-clean-clb", action="store_true")
    ap.add_argument("--clb-streams", type=int, default=2)
    ap.add_argument("--ffn-act", choices=("splinekan", "parglu", "xielu"), default="splinekan")
    ap.add_argument("--moe-shared-dim", type=int, default=None)
    # Modular V5 optimizer flags
    ap.add_argument("--ademamix", action="store_true", help="Enable Safe Dense-Only AdEMAMix")
    ap.add_argument("--ademamix-alpha", type=float, default=3.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.995)
    ap.add_argument("--use-polar-trunk", action="store_true")
    ap.add_argument("--use-polar-experts", action="store_true")
    ap.add_argument("--polar-safety", type=float, default=1.04)
    ap.add_argument("--ns-iters", type=int, default=5)
    ap.add_argument("--expert-ns-iters", type=int, default=3)
    ap.add_argument("--normuon-mlp-only", action="store_true")
    ap.add_argument("--full-q-ortho", action="store_true")
    ap.add_argument("--lr-matrix", type=float, default=None)
    ap.add_argument("--lr-tokens", type=float, default=0.008)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0016)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--wd-matrix", type=float, default=0.025)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.03)
    ap.add_argument("--wd-head", type=float, default=0.015)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.0020)
    ap.add_argument("--fast-ema-warmup", action="store_true", help="Use alpha=max(10/(step+10), ema_rate) to eliminate ck_010 lag")
    ap.add_argument("--tsa-snaps", type=int, default=8)
    ap.add_argument("--tsa-alpha", type=float, default=0.55)
    ap.add_argument("--router-gamma", type=float, default=0.005)
    ap.add_argument("--router-freeze-frac", type=float, default=0.90)
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--proxy-modes", type=str, default="raw,ema,blend50,tsa")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--no-save-resume", action="store_true")
    ap.add_argument("--resume-every-min", type=float, default=15.0)
    ap.add_argument("--thermal-guard", action="store_true")
    ap.add_argument("--allow-over-cap", action="store_true")
    ap.add_argument("--ngram-dir", type=Path, required=True, help="Directory with S1..S8, L0..L4, R tables")
    ap.add_argument("--ngram-cmin", type=int, default=3)
    ap.add_argument("--ngram-cmax", type=int, default=7)
    ap.add_argument("--ngram-net-w", type=float, default=0.5)
    ap.add_argument("--ck100-mode", choices=("blend50", "ema", "raw", "tsa"), default="blend50")
    ap.add_argument("--ckpt-mode", choices=("none", "every2", "two_thirds", "all"), default="none")
    ap.add_argument("--cpu-ema", action="store_true", help="Keep FP32 EMA shadow in CPU RAM to save 2.7 GB VRAM")
    ap.add_argument("--ema-every", type=int, default=4, help="Update CPU EMA every N steps with exact compounded alpha")
    ap.add_argument("--tablas-max-gpu", type=int, default=1, help="Max n-gram table sets cached in GPU VRAM")
    ap.add_argument("--tablas-cpu", action="store_true", help="Keep n-gram tables in CPU RAM with async prefetch (0 GB VRAM)")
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
    stop_step = min(steps, int(args.stop)) if args.stop is not None else steps
    total_rows = steps * batch
    wrap_rows = int(args.wrap_rows)
    assert 0 < wrap_rows <= 500_000, f"wrap_rows must be in (0, 500000], got {wrap_rows}"
    distinct_rows = min(total_rows, wrap_rows)
    filas_repetidas = max(0, total_rows - distinct_rows)

    tok_path = ensure_tokenizer(args.cache_dir)
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    tok_tables = build_tokenizer_tables(vocab)

    tok_mm, lids, is_wiki = open_shard0_prefix(args.cache_dir, distinct_rows)
    tok_bin_path = args.cache_dir / "shard_0_tokens.uint16"

    rw_p1 = compute_row_weights(lids, is_wiki, lang_alpha=0.60, byte_lang_beta=0.50, wiki_boost=1.60)
    rw_p2 = compute_row_weights(lids, is_wiki, lang_alpha=0.90, byte_lang_beta=0.78, wiki_boost=4.50)
    rw_p3 = compute_row_weights(lids, is_wiki, lang_alpha=0.98, byte_lang_beta=0.90, wiki_boost=6.20)
    rbw_all = compute_row_weights(lids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.70, wiki_boost=1.0)

    val_bundle = load_val_proxy_if_exists(args.cache_dir) if args.eval_proxy else None

    torch.manual_seed(args.seed)
    cfg = make_v6_config(
        morph_vocab_size=int(tok_tables["morph_vocab_size"]),
        morph_nnz=int(tok_tables["morph_nnz"]),
        use_clean_clb=bool(args.use_clean_clb),
        clb_streams=int(args.clb_streams),
        ngram_cmin=int(args.ngram_cmin),
        ngram_cmax=int(args.ngram_cmax),
        ngram_net_w=float(args.ngram_net_w),
    )
    cfg.use_fp32_head_hygiene = bool(args.use_fp32_head_hygiene)
    cfg.use_attn_sinks = bool(args.use_attn_sinks)
    cfg.use_ssmax = bool(args.use_ssmax)
    cfg.use_ple_to_v = bool(args.use_ple_to_v)
    cfg.use_sgfb = bool(args.use_sgfb)
    cfg.use_bov = bool(args.use_bov)
    cfg.use_mem_mosaic = bool(args.use_mem_mosaic)
    cfg.ffn_act = str(args.ffn_act)
    if args.moe_shared_dim is not None:
        cfg.moe_shared_dim = int(args.moe_shared_dim)

    net = PicaroV6JointForCausalLM(cfg).to(device).train()
    net.load_tokenizer_tables(tok_tables)
    tablas_dev = "cpu" if args.tablas_cpu else device
    tablas = TablasV6(args.ngram_dir, list(range(cfg.ngram_cmin, cfg.ngram_cmax + 1)), device=tablas_dev, max_gpu=(2 if args.tablas_cpu else int(args.tablas_max_gpu)))

    def_lr_m = 0.0135 if batch >= 72 else 0.0125
    lr_m = args.lr_matrix if args.lr_matrix is not None else def_lr_m
    opt = PicaroV5Optim(
        net,
        batch=batch,
        lr_matrix=lr_m,
        lr_tokens=args.lr_tokens,
        lr_pairs=args.lr_pairs,
        lr_head=args.lr_head,
        lr_scalar=args.lr_scalar,
        wd_matrix=args.wd_matrix,
        wd_tokens=args.wd_tokens,
        wd_pairs=args.wd_pairs,
        wd_head=args.wd_head,
        ns_iters=args.ns_iters,
        expert_ns_iters=args.expert_ns_iters,
        use_polar_trunk=args.use_polar_trunk,
        use_polar_experts=args.use_polar_experts,
        polar_safety=args.polar_safety,
        normuon_mlp_only=args.normuon_mlp_only,
        full_q_ortho=args.full_q_ortho,
        warmup=max(1, round(30 * (64.0 / batch))),
        ramp=max(1, round(600 * (64.0 / batch))),
        decay_frac=args.decay_frac,
        decay_shape="sqrt",
        floor=args.lr_floor,
        cautious_wd=True,
        use_ademamix=args.ademamix,
        ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3,
    )

    ema_rate = float(args.ema_rate)
    use_ema = ema_rate > 0.0
    if use_ema:
        if args.cpu_ema:
            ema = {k: v.detach().to("cpu", dtype=(torch.float32 if v.is_floating_point() else v.dtype)).clone() for k, v in net.state_dict().items()}
        else:
            ema = {k: v.clone() for k, v in net.state_dict().items()}
    else:
        ema = None

    budget_run = audit_flops_v5(net, opt, batch, micro, steps, SEQ_LEN, device, use_ema=use_ema)
    if device.startswith("cuda"):
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print("BUDGET_V5_RUN:", json.dumps(budget_run), flush=True)
    if (not args.allow_over_cap) and (not budget_run["within_minigolfo_cap"]):
        raise ValueError(
            f"Picaro V5 exceeds Minigolfo 3e17 FLOPs cap: "
            f"{budget_run['flops_reported']} > {MINIGOLFO_CAP}"
        )

    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if (not args.no_save_resume) and resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED from step {start_step}/{stop_step}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}

    tsa_k = max(1, int(args.tsa_snaps))
    tsa_start = max(1, int(0.88 * steps))
    tsa_steps = set(np.linspace(tsa_start, steps, tsa_k).round().astype(int).tolist()) if stop_step == steps else set()
    tsa_acc: dict[str, torch.Tensor] | None = None
    tsa_count = 0

    use_compile = (not args.no_compile) and device.startswith("cuda")
    if args.ckpt_mode != "none":
        from torch.utils.checkpoint import checkpoint as _grad_ckpt
        torch._dynamo.config.cache_size_limit = 64
        for l_idx, blk in enumerate(net.layers):
            fn = torch.compile(blk.forward, dynamic=False) if use_compile else blk.forward
            do_ckpt = (
                (args.ckpt_mode == "all")
                or (args.ckpt_mode == "every2" and (l_idx % 2 == 0))
                or (args.ckpt_mode == "two_thirds" and (l_idx % 3 != 0))
            )
            if do_ckpt:
                def _make_ckpt(f):
                    def _w(*a, **kw):
                        return _grad_ckpt(f, *a, use_reentrant=False, **kw)
                    return _w
                blk.forward = _make_ckpt(fn)
            else:
                blk.forward = fn
        if use_compile:
            for eng in net.engrams:
                eng.forward = torch.compile(eng.forward, dynamic=False)
        obj_fn = net.objective
    else:
        obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective

    meta = {
        "preset": args.preset,
        "optimizer": "picaro_v5_optim",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": round(total_rows / float(distinct_rows), 4),
        "budget_run": budget_run,
        "config": cfg.to_dict(),
    }
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys] if ema is not None else None

    preempted = [False]
    def _on_sig(signum, _frame):
        preempted[0] = True
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    t0 = time.monotonic()
    last_save = t0

    z_scale_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    lex_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    eng_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    res_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)
    rt_drop_t = torch.tensor(0.0, device=device, dtype=torch.float32)

    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]

    from concurrent.futures import ThreadPoolExecutor
    prefetch_pool = ThreadPoolExecutor(max_workers=1) if args.tablas_cpu else None

    def _prefetch_step(step_i: int):
        si, ei = step_i * batch, (step_i + 1) * batch
        tnp = slice_wrap_2d(tok_mm, si, ei, wrap_rows=distinct_rows)
        t_cpu = torch.from_numpy(tnp)
        ng_all = tablas.feats(t_cpu[:, :-1], t_cpu[:, 1:], si)
        return tnp, ng_all

    def _submit_prefetch(step_i: int):
        if prefetch_pool is None or step_i >= stop_step:
            return None
        tablas.ensure_tables_for_range(step_i * batch, batch, tok_bin_path, build_dev=device)
        return prefetch_pool.submit(_prefetch_step, step_i)

    next_fut = _submit_prefetch(start_step)

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, stop_step):
            step = i + 1
            if args.thermal_guard and step % 25 == 0:
                check_thermal_guard(95.0)
            frac = step / max(1.0, float(steps))
            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            bal_loads_acc = torch.zeros((cfg.num_hidden_layers, cfg.moe_experts), device=device, dtype=torch.float32)
            unw_acc_t = torch.zeros((), device=device, dtype=torch.float32)
            net_acc_t = torch.zeros((), device=device, dtype=torch.float32)
            do_log = (step <= 3 or step % 50 == 0 or step in cuts or step == stop_step)

            s_idx, e_idx = i * batch, step * batch
            if next_fut is not None:
                tok_np, step_ng_cpu = next_fut.result()
                next_fut = _submit_prefetch(i + 1)
            else:
                tablas.ensure_tables_for_range(s_idx, batch, tok_bin_path, build_dev=device)
                tok_np = slice_wrap_2d(tok_mm, s_idx, e_idx, wrap_rows=distinct_rows)
                step_ng_cpu = None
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
            z_scale_t.fill_(z_scale)
            lex_drop_t.fill_(ld)
            eng_drop_t.fill_(ed)
            res_drop_t.fill_(rd)
            rt_drop_t.fill_(rtd)

            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                b_rbw = torch.from_numpy(rbw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                if step_ng_cpu is not None:
                    ng_f, ng_B, ng_S, ng_M, ng_A = (t[m0:m1].to(device, non_blocking=True) for t in step_ng_cpu)
                else:
                    ng_f, ng_B, ng_S, ng_M, ng_A = tablas.feats(b_tok[:, :-1], b_tok[:, 1:], s_idx + m0)
                with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                    part, tok_nll, b_loads = obj_fn(
                        b_tok[:, :-1],
                        b_tok[:, 1:],
                        row_weights=b_rw,
                        global_rw_norm=True,
                        z_loss_scale=z_scale_t,
                        router_row_weights=b_rbw,
                        lex_drop=lex_drop_t,
                        engram_drop=eng_drop_t,
                        resid_drop=res_drop_t,
                        routed_drop=rt_drop_t,
                        use_grouped_mm=True,
                        ng_f=ng_f,
                        ng_B=ng_B,
                        ng_S=ng_S,
                        ng_M=ng_M,
                        ng_A=ng_A,
                    )
                    scaled = part * (micro / batch)
                scaled.backward()
                loss_acc += scaled.detach()
                bal_loads_acc += b_loads
                unw_acc_t += tok_nll[0].detach().mean() * (micro / batch)
                net_acc_t += tok_nll[1].detach().mean() * (micro / batch)
                if do_log:
                    rn = tok_nll[0].detach().mean(dim=-1).cpu().numpy()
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
                alpha = max(10.0 / (step + 10.0), ema_rate) if args.fast_ema_warmup else max(1.0 / step, ema_rate)
                if args.cpu_ema:
                    ee = max(1, int(args.ema_every))
                    if step % ee == 0 or step in cuts or step == stop_step:
                        alpha_eff = 1.0 - (1.0 - alpha) ** ee if step % ee == 0 else alpha
                        for ev, pv in zip(ema_vals, params):
                            ev.lerp_(pv.detach().to("cpu", dtype=torch.float32), alpha_eff)
                else:
                    torch._foreach_lerp_(ema_vals, params, alpha)

            if step in tsa_steps:
                sd_cur_cpu = {k: v.detach().cpu().float() for k, v in net.state_dict().items() if v.is_floating_point()}
                if tsa_acc is None:
                    tsa_acc = sd_cur_cpu
                else:
                    for k in tsa_acc:
                        tsa_acc[k].add_(sd_cur_cpu[k])
                tsa_count += 1

            if do_log:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "tokens": step * batch * SEQ_LEN,
                    "loss": round(float(loss_acc), 5),
                    "unw_nll": round(float(unw_acc_t), 5),
                    "net_nll": round(float(net_acc_t), 5),
                    "tabla": table_name_for_row(s_idx),
                    "lang_nll": {
                        l: round(lang_sum[k] / max(1, lang_cnt[k]), 5)
                        for k, l in enumerate(("es", "ca", "gl", "eu"))
                    },
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
                    "drops": [round(ld, 3), round(ed, 3), round(rd, 3), round(rtd, 3)],
                    "sec": round(elapsed, 2),
                    "vram_gib": round(
                        (torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0,
                        2,
                    ),
                }
                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                line = json.dumps(rec)
                print(line, file=stream)
                print(line, flush=True)

            if step in cuts and cuts[step] < 100:
                ck_name = f"ck_{cuts[step]:03d}"
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                sd_cur = net.state_dict()
                if ema is not None:
                    for k, v in sd_cur.items():
                        if not v.is_floating_point() or k.endswith("router_bias"):
                            ema[k].copy_(v.detach().to(ema[k].device))
                    export_sd = ema
                else:
                    export_sd = sd_cur
                save_hf_checkpoint_v6(net, export_sd, tok_path, args.out / ck_name)
                print(f"Saved HF checkpoint {ck_name}", flush=True)
                if not args.no_save_resume:
                    time.sleep(0.5)
                    elapsed_s = elapsed_prev + (time.monotonic() - t0)
                    save_snapshot(resume_file, step, elapsed_s, net, ema, opt)
                    last_save = time.monotonic()

            if (not args.no_save_resume) and step < stop_step:
                now_m = time.monotonic()
                if preempted[0] or (args.resume_every_min > 0 and (now_m - last_save) >= args.resume_every_min * 60.0):
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed_s = elapsed_prev + (now_m - t0)
                    save_snapshot(resume_file, step, elapsed_s, net, ema, opt)
                    last_save = now_m
                    if preempted[0]:
                        print(f"GRACEFUL PREEMPT SAVE at step {step}/{stop_step}", flush=True)
                        return {"status": "paused", "step": step, "steps": steps}

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_sec = elapsed_prev + (time.monotonic() - t0)

    sd_cur = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if ema is not None:
        ema_cpu = {k: v.detach().cpu() for k, v in ema.items()}
        for k, v in sd_cur.items():
            if not v.is_floating_point() or k.endswith("router_bias"):
                ema_cpu[k].copy_(v)
    else:
        ema_cpu = None

    candidates: dict[str, dict[str, torch.Tensor]] = {"raw": sd_cur}
    if ema_cpu is not None:
        candidates["ema"] = ema_cpu
        candidates["blend50"] = {
            k: (0.5 * v.float() + 0.5 * ema_cpu[k].float() if (v.is_floating_point() and not k.endswith("router_bias")) else v.clone())
            for k, v in sd_cur.items()
        }
    if tsa_acc is not None and tsa_count > 0:
        alpha = float(args.tsa_alpha)
        candidates["tsa"] = {
            k: (
                (1.0 - alpha) * v.float() + alpha * (tsa_acc[k] / float(tsa_count))
                if (v.is_floating_point() and not k.endswith("router_bias"))
                else v.clone()
            )
            for k, v in sd_cur.items()
        }

    proxy_all = {}
    best_name = args.ck100_mode if args.ck100_mode in candidates else ("ema" if ema is not None else "raw")
    best_bpb = 1e9
    allowed_modes = {m.strip() for m in args.proxy_modes.split(",") if m.strip()}
    if val_bundle is not None:
        for cname, csd in candidates.items():
            if cname not in allowed_modes:
                continue
            pr = eval_val_proxy_v5(net, csd, val_bundle, device, batch_size=min(16, micro))
            proxy_all[cname] = pr
            print(f"PROXY_V6[{cname}]: {pr['proxy_bpb_exam']:.6f} | {json.dumps(pr)}", flush=True)
            if pr["proxy_bpb_exam"] < best_bpb:
                best_bpb = pr["proxy_bpb_exam"]
                best_name = cname
        (args.out / "proxy_eval.json").write_text(
            json.dumps({"best": best_name, "candidates": proxy_all}, indent=2) + "\n", encoding="utf-8"
        )

    if resume_file.is_file() and stop_step == steps:
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    if stop_step == steps and (steps in cuts and cuts[steps] == 100):
        save_hf_checkpoint_v6(net, candidates[best_name], tok_path, args.out / "ck_100")
        print(f"Saved HF checkpoint ck_100 (mode={best_name})", flush=True)
        if args.save_raw_ck100:
            save_hf_checkpoint_v6(net, sd_cur, tok_path, args.out / "ck_100_raw")
            if ema is not None:
                save_hf_checkpoint_v6(net, ema, tok_path, args.out / "ck_100_ema")
    elif stop_step < steps:
        save_hf_checkpoint_v6(net, candidates[best_name], tok_path, args.out / f"ck_step{stop_step}")
        print(f"Saved ablation checkpoint ck_step{stop_step} (mode={best_name})", flush=True)

    resumen = {
        "preset": args.preset,
        "stop_step": stop_step,
        "steps": steps,
        "tokens": total_rows * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "epochs": meta["epochs"],
        "horas_gpu": round(total_sec / 3600.0, 4),
        "tokens_por_s": round((stop_step * batch * SEQ_LEN) / max(1e-6, total_sec), 1),
        "vram_max_gb": round((torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else 0.0, 2),
        "best_avg_mode": best_name,
        "budget_run": budget_run,
        "proxy_eval": proxy_all.get(best_name),
        "proxy_all": {k: v["proxy_bpb_exam"] for k, v in proxy_all.items()},
    }
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print("RESUMEN_V5:", json.dumps(resumen), flush=True)
    gc.collect()
    return resumen


if __name__ == "__main__":
    run_training(build_parser().parse_args())
