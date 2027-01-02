"""Official Minigolfo dataset loader, SHA-256 verification, Picaro progressive weights, and shard-3 val proxy."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

DATASET_REPO = "rubenfb23/parametro-golfo-train"
DATASET_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD0_SHA256 = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOK_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
T = 1000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}
LANG_MAP = {"es": 0, "ca": 1, "gl": 2, "eu": 3}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_shard(shard_idx: int, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    fname = f"data/train-{shard_idx:05d}-of-00004.parquet"
    direct = local_dir / f"train-{shard_idx:05d}-of-00004.parquet"
    if direct.is_file():
        p = direct
    else:
        p = Path(
            hf_hub_download(
                DATASET_REPO,
                fname,
                repo_type="dataset",
                revision=DATASET_REV,
                local_dir=str(local_dir),
            )
        )
    if shard_idx == 0:
        got = sha256_file(p)
        if got != SHARD0_SHA256:
            raise ValueError(f"Shard 0 SHA-256 mismatch: {got} != {SHARD0_SHA256}")
    return p


def load_minigolfo_shard0(local_dir: Path = Path("datos")) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load all 500,000 strictly sequential Minigolfo rows with lang and wiki flags."""
    p = ensure_shard(0, local_dir)
    tbl = pq.read_table(p, columns=["tokens", "lang", "source"])
    col = tbl.column("tokens").combine_chunks()
    assert len(col) == 500_000 and np.all(col.value_lengths().to_numpy() == T + 1)
    toks = col.flatten().to_numpy().reshape(500_000, T + 1).astype(np.uint16, copy=False)
    langs_raw = tbl.column("lang").combine_chunks().to_pylist()
    sources_raw = tbl.column("source").combine_chunks().to_pylist()
    lids = np.fromiter((LANG_MAP.get(str(l).lower(), 0) for l in langs_raw), dtype=np.int8, count=500_000)
    is_wiki = np.fromiter((1 if "wiki" in str(s).lower() else 0 for s in sources_raw), dtype=np.bool_, count=500_000)
    return toks, lids, is_wiki


def compute_row_weights(
    lids: np.ndarray,
    is_wiki: np.ndarray,
    lang_alpha: float = 0.45,
    byte_lang_beta: float = 0.35,
    wiki_boost: float = 1.30,
) -> np.ndarray:
    """Compute Picaro (PR #82) target per-row weights normalized to mean 1.0."""
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_wiki, np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


def load_shard3_val_proxy(
    tok_path: Path = Path("tokenizer/spanislm-16k-baseline/tokenizer.json"),
    local_dir: Path = Path("datos"),
    per_lang_wiki: int = 200,
    per_lang_web: int = 50,
) -> dict:
    """Zero-contamination stratified val proxy from LAST 100k rows of shard 3 (disjoint from Minigolfo & exam)."""
    cache = local_dir / f"val_proxy_s3_{per_lang_wiki}_{per_lang_web}.npz"
    if not cache.is_file():
        p = ensure_shard(3, local_dir)
        tbl = pq.read_table(p, columns=["tokens", "lang", "source"])
        n = tbl.num_rows
        start = max(0, n - 100_000)
        langs_raw = tbl.column("lang").combine_chunks().to_pylist()[start:]
        sources_raw = tbl.column("source").combine_chunks().to_pylist()[start:]
        counts = {(li, wi): 0 for li in range(4) for wi in (0, 1)}
        limits = {1: per_lang_wiki, 0: per_lang_web}
        picked = []
        for off, (l, s) in enumerate(zip(langs_raw, sources_raw)):
            li = LANG_MAP.get(str(l).lower(), 0)
            wi = 1 if "wiki" in str(s).lower() else 0
            if counts[(li, wi)] < limits[wi]:
                counts[(li, wi)] += 1
                picked.append(start + off)
                if all(counts[(a, b)] >= limits[b] for a in range(4) for b in (0, 1)):
                    break
        col = tbl.column("tokens").combine_chunks()
        toks_all = col.flatten().to_numpy().reshape(n, T + 1)
        sel = np.array(picked, dtype=np.int64)
        val_toks = np.array(toks_all[sel], dtype=np.int32)
        val_lids = np.array([LANG_MAP.get(str(langs_raw[idx - start]).lower(), 0) for idx in picked], dtype=np.int8)
        val_is_w = np.array(
            [1 if "wiki" in str(sources_raw[idx - start]).lower() else 0 for idx in picked], dtype=np.int8
        )
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = raw["model"]["vocab"]
        blen = np.zeros(len(vocab), dtype=np.float32)
        for tok_str, tid in vocab.items():
            blen[tid] = 0.0 if tid <= 1 else float(len(tok_str))
        row_bytes = blen[val_toks[:, 1:]].sum(axis=1).astype(np.float64)
        tmp = cache.with_name(cache.name + ".tmp.npz")
        np.savez(tmp, tokens=val_toks, lids=val_lids, is_wiki=val_is_w, row_bytes=row_bytes)
        os.replace(tmp, cache)
    z = np.load(cache)
    return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


@torch.no_grad()
def eval_val_proxy(net, state_dict: dict, val_bundle: dict, device: str = "cuda", batch_size: int = 32) -> dict:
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
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
            _, tok_nll = net.objective(ids_in, y_tg)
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
