"""Unified trainer for the Generacion del 27 Minigolfo contenders (lorca, cernuda, salinas).

Features:
- Strict sequential data consumption from rubenfb23/parametro-golfo-train
  @ afaac338583a34e7437504a26f2bfb12f7424285 (zero shuffling, zero repetition)
- Cross-platform (Windows local RTX 3070 + Linux Modal H100/H200)
- Strict dual FLOPs audit (6ND + exact causal FlopCounterMode + optimizer + Canon + EMA)
- Cooldown branching at 75% (--save-branch-pct 75 / --branch-from ...)
- Official self-contained HF checkpoint export (ck_010..ck_100) compatible with
  lm-eval 0.4.13 (prefix_token_id=1, max_position_embeddings=1000, trust_remote_code=True)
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
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit import MINIGOLFO_CAP, audit_flops
from modeling_gen27 import Gen27Config, Gen27ForCausalLM, make_preset_config
from optim_gen27 import GroupedSoapOptim, NorMuonV4Optim, is_sparse_pair_name

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    1: "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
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
    t_tmp = cache_dir / f"shard_{shard}_tokens.{pid}.tmp"
    l_tmp = cache_dir / f"shard_{shard}_lang.{pid}.tmp"
    w_tmp = cache_dir / f"shard_{shard}_wiki.{pid}.tmp"
    toks.tofile(t_tmp)
    lids.tofile(l_tmp)
    is_w.tofile(w_tmp)
    os.replace(t_tmp, tok_f)
    os.replace(l_tmp, lang_f)
    os.replace(w_tmp, wiki_f)
    r_tmp = cache_dir / f"shard_{shard}.{pid}.json.tmp"
    r_tmp.write_text(json.dumps({"shard": shard, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_prefix_shards(cache_dir: Path, max_rows: int):
    """Open strict sequential prefix across shards 0..k as read-only memmaps."""
    n_shards = (max_rows + 499_999) // 500_000
    segs = []
    l_parts, w_parts = [], []
    rem = max_rows
    g_off = 0
    for s in range(n_shards):
        tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=s)
        take = min(n, rem)
        tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
        l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
        w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
        segs.append((tok_mm, g_off, take))
        l_parts.append(np.array(l_mm[:take], dtype=np.int8))
        w_parts.append(np.array(w_mm[:take], dtype=np.uint8))
        g_off += take
        rem -= take
    return segs, np.concatenate(l_parts), np.concatenate(w_parts)


def slice_prefix_rows(segs, start: int, end: int, wrap_rows: int = 0) -> np.ndarray:
    if wrap_rows > 0:
        # Strict sequential wrap-around over rows[0..wrap_rows-1] (0 shuffling, never touches rows >= wrap_rows!)
        s0 = start % wrap_rows
        e0 = s0 + (end - start)
        if e0 <= wrap_rows:
            return slice_prefix_rows(segs, s0, e0, wrap_rows=0)
        parts = [slice_prefix_rows(segs, s0, wrap_rows, wrap_rows=0)]
        rem = e0 - wrap_rows
        while rem > 0:
            take = min(wrap_rows, rem)
            parts.append(slice_prefix_rows(segs, 0, take, wrap_rows=0))
            rem -= take
        return np.concatenate(parts, axis=0)
    if len(segs) == 1:
        return np.asarray(segs[0][0][start:end], dtype=np.int64)
    out = []
    for mm, g0, length in segs:
        g1 = g0 + length
        a, b = max(start, g0), min(end, g1)
        if a < b:
            out.append(np.asarray(mm[a - g0 : b - g0], dtype=np.int64))
    return out[0] if len(out) == 1 else np.concatenate(out, axis=0)


def slice_1d_wrap(arr: np.ndarray, start: int, end: int, wrap_rows: int = 0) -> np.ndarray:
    if wrap_rows <= 0:
        return arr[start:end]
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


def ensure_val_proxy(cache_dir: Path, tok_path: Path, per_lang_wiki: int = 400, per_lang_web: int = 100) -> dict:
    """Zero-contamination stratified validation proxy from the tail of shard 3."""
    vp = cache_dir / "val_proxy_v1.npz"
    if not vp.is_file():
        tok_f, lang_f, wiki_f, n = ensure_shard_cache(cache_dir, shard=3)
        tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
        l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
        w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
        start = max(0, n - 100_000)
        counts = {(li, wi): 0 for li in range(4) for wi in (0, 1)}
        limits = {1: per_lang_wiki, 0: per_lang_web}
        picked = []
        for idx in range(start, n):
            li, wi = int(l_mm[idx]), int(w_mm[idx])
            if counts[(li, wi)] < limits[wi]:
                counts[(li, wi)] += 1
                picked.append(idx)
                if all(counts[(a, b)] >= limits[b] for a in range(4) for b in (0, 1)):
                    break
        sel = np.array(picked, dtype=np.int64)
        val_toks = np.array(tok_mm[sel], dtype=np.int32)
        val_lids = np.array(l_mm[sel], dtype=np.int8)
        val_is_w = np.array(w_mm[sel], dtype=np.int8)
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = raw["model"]["vocab"]
        blen = np.zeros(len(vocab), dtype=np.float32)
        for tok_str, tid in vocab.items():
            blen[tid] = 0.0 if tid <= 1 else float(len(tok_str))
        row_bytes = blen[val_toks[:, 1:]].sum(axis=1).astype(np.float64)
        tmp = cache_dir / f"val_proxy_v1.{os.getpid()}.tmp.npz"
        np.savez(tmp, tokens=val_toks, lids=val_lids, is_wiki=val_is_w, row_bytes=row_bytes)
        os.replace(tmp, vp)
    z = np.load(vp)
    return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def compute_lex_v4_tables(
    tok_path: Path, bytelevel_utf8: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic canonical, 3-char suffix, 3-char prefix, and 4-char suffix ID tables from tokenizer.json.

    When bytelevel_utf8=True (Wave 5/6), decodes GPT-2 ByteLevel BPE bytes to strict UTF-8
    before NFKC + leading-space strip + casefold, recovering accented Iberian pairs (á/Á, ó/Ó, í/Í, ñ/Ñ)
    while keeping incomplete UTF-8 byte fragments distinct.
    """
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes() if bytelevel_utf8 else None
    canon_map: dict[str, int] = {}
    suf_map: dict[str, int] = {}
    pref_map: dict[str, int] = {}
    suf4_map: dict[str, int] = {}
    nxt_c, nxt_s, nxt_p, nxt_s4 = 2, 2, 2, 2
    c_tbl = [0] * len(vocab)
    s_tbl = [0] * len(vocab)
    p_tbl = [0] * len(vocab)
    s4_tbl = [0] * len(vocab)
    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            c_tbl[tid] = tid
            s_tbl[tid] = tid
            p_tbl[tid] = tid
            s4_tbl[tid] = tid
            continue
        if bytelevel_utf8 and u2b is not None:
            try:
                raw_b = bytes(u2b[ch] for ch in tok_s)
                decoded = raw_b.decode("utf-8", errors="strict")
                c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
                if not c:
                    c = decoded.casefold()
                sf = c[-3:] if len(c) >= 3 else c
                pf = c[:3] if len(c) >= 3 else c
                sf4 = c[-4:] if len(c) >= 4 else c
            except (KeyError, UnicodeDecodeError):
                # Incomplete UTF-8 fragment: keep unique identity to avoid false collisions
                c = f"__raw_frag_{tid}"
                sf = c
                pf = c
                sf4 = c
        else:
            c = unicodedata.normalize("NFKC", tok_s).replace("\u0120", "").replace("\u2581", "").lower().strip()
            if not c:
                c = tok_s
            sf = c[-3:] if len(c) >= 3 else c
            pf = c[:3] if len(c) >= 3 else c
            sf4 = c[-4:] if len(c) >= 4 else c
        if c not in canon_map:
            canon_map[c] = nxt_c
            nxt_c += 1
        if sf not in suf_map:
            suf_map[sf] = nxt_s
            nxt_s += 1
        if pf not in pref_map:
            pref_map[pf] = nxt_p
            nxt_p += 1
        if sf4 not in suf4_map:
            suf4_map[sf4] = nxt_s4
            nxt_s4 += 1
        c_tbl[tid] = canon_map[c]
        s_tbl[tid] = suf_map[sf]
        p_tbl[tid] = pref_map[pf]
        s4_tbl[tid] = suf4_map[sf4]
    return (
        torch.tensor(c_tbl, dtype=torch.long),
        torch.tensor(s_tbl, dtype=torch.long),
        torch.tensor(p_tbl, dtype=torch.long),
        torch.tensor(s4_tbl, dtype=torch.long),
    )


def compute_row_weights(
    lids: np.ndarray,
    is_w: np.ndarray,
    lang_alpha: float,
    byte_lang_beta: float,
    wiki_boost: float,
) -> np.ndarray:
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
def eval_val_proxy(net: Gen27ForCausalLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 16) -> dict:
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


def save_hf_checkpoint(net: Gen27ForCausalLM, state_dict: dict, tok_path: Path, dst: Path):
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
    shutil.copyfile(SCRIPT_DIR / "modeling_gen27.py", tmp / "modeling_gen27.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_gen27.Gen27Config",
        "AutoModelForCausalLM": "modeling_gen27.Gen27ForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: Gen27ForCausalLM, ema: dict | None, opt):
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


def load_snapshot(src_file: Path, net: Gen27ForCausalLM, ema: dict | None, opt, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(device))
    opt.load_state_dict(payload["opt"], device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0))


def build_optimizer_for_preset(preset: str, net: Gen27ForCausalLM, args: argparse.Namespace):
    opt_kind = args.optimizer
    if opt_kind == "auto":
        opt_kind = (
            "normuon_v4"
            if preset in ("lorca", "alberti", "alberti_v2", "alberti_v3", "aleixandre", "guillen", "diego", "machado", "machado_v2", "machado_eco", "prados")
            else "soap"
        )

    if opt_kind == "normuon_v4":
        is_w6 = preset in ("alberti_v3", "machado_v2", "machado_eco")
        is_w5 = preset in ("machado", "prados") or is_w6
        is_w4 = preset in ("guillen", "diego") or is_w5
        is_eco = preset == "machado_eco"
        default_lr_m = 0.012 if preset == "alberti_v3" else (0.015 if is_eco else (0.016 if is_w4 else (0.012 if preset == "aleixandre" else 0.010)))
        default_wd_m = 0.030 if is_eco else (0.020 if is_w4 else 0.025)
        default_decay_frac = 0.40 if is_w4 else (0.38 if preset == "alberti_v2" else 0.25)
        default_floor = 0.005 if is_w5 else 0.03
        lr_tok = args.lr_tokens if args.lr_tokens is not None else (0.008 if preset == "alberti_v3" else (0.009 if is_w4 else 0.0075))
        lr_pr = args.lr_pairs if args.lr_pairs is not None else (0.008 if is_w4 else 0.006)
        lr_hd = args.lr_head if args.lr_head is not None else (0.0016 if preset == "alberti_v3" else (0.0018 if is_w4 else 0.0015))
        wd_tok = args.wd_tokens if args.wd_tokens != 0.0 else (0.005 if is_eco else 0.0)
        wd_pr = args.wd_pairs if args.wd_pairs != 0.0 else (0.005 if is_eco else 0.0)
        wd_hd = 0.025 if (is_eco and args.wd_head == 0.02) else args.wd_head
        use_ademamix = bool(args.ademamix or is_w6)
        return NorMuonV4Optim(
            net,
            batch=args.batch,
            lr_matrix=args.lr_matrix if args.lr_matrix is not None else default_lr_m,
            lr_tokens=lr_tok,
            lr_pairs=lr_pr,
            lr_head=lr_hd,
            lr_scalar=args.lr_scalar,
            wd_matrix=args.wd_matrix if args.wd_matrix is not None else default_wd_m,
            wd_tokens=wd_tok,
            wd_pairs=wd_pr,
            wd_head=wd_hd,
            ns_iters=5,
            expert_ns_iters=3,
            warmup=max(1, round(30 * (25.0 / args.batch))),
            ramp=max(1, round(1000 * (25.0 / args.batch))),
            decay_frac=args.decay_frac if args.decay_frac is not None else default_decay_frac,
            decay_shape=args.decay_shape,
            floor=args.lr_floor if args.lr_floor is not None else default_floor,
            cautious_wd=True,
            use_ademamix=use_ademamix,
            ademamix_alpha=args.ademamix_alpha,
            ademamix_beta3=args.ademamix_beta3,
        ), ("normuon_v4+ademamix" if use_ademamix else "normuon_v4")

    if opt_kind == "soap":
        freq = args.soap_freq if args.soap_freq is not None else (25 if preset == "salinas" else 20)
        return GroupedSoapOptim(
            net,
            batch=args.batch,
            lr_matrix=args.lr_matrix if args.lr_matrix is not None else 0.0024,
            lr_tokens=args.lr_tokens if args.lr_tokens is not None else 0.0075,
            lr_pairs=args.lr_pairs if args.lr_pairs is not None else 0.006,
            lr_head=args.lr_head if args.lr_head is not None else 0.0015,
            lr_scalar=args.lr_scalar,
            wd_matrix=args.wd_matrix if args.wd_matrix is not None else 0.05,
            wd_tokens=args.wd_tokens,
            wd_pairs=args.wd_pairs,
            wd_head=args.wd_head,
            precondition_frequency=freq,
            max_precond_dim=args.soap_max_dim,
            warmup=max(1, round(50 * (25.0 / args.batch))),
            decay_frac=args.decay_frac if args.decay_frac is not None else 0.30,
            decay_shape=args.decay_shape,
            floor=args.lr_floor if args.lr_floor is not None else 0.0,
            cautious_wd=True,
        ), "soap"

    raise ValueError(f"Unknown optimizer: {opt_kind}")


def pairs_param_groups(net: torch.nn.Module, opt) -> list[dict]:
    """AdamW groups holding the --wd-pairs tables (2D sparse pairs), and nothing else."""
    ids = {id(p) for n, p in net.named_parameters() if p.requires_grad and p.ndim == 2 and is_sparse_pair_name(n)}
    groups = [g for g in opt.adam.param_groups if any(id(p) in ids for p in g["params"])]
    assert groups and {id(p) for g in groups for p in g["params"]} == ids, (
        "pairs tables share an AdamW group with other params; late wd/lr would leak"
    )
    return groups


def set_pairs_late(groups: list[dict], wd: float | None, lr_mult: float) -> None:
    # base_peak travels in the optimizer state_dict, so re-applying after a resume does not compound
    for g in groups:
        g.setdefault("base_peak", g["peak"])
        g["peak"] = g["base_peak"] * lr_mult
        if wd is not None:
            g["weight_decay"] = wd


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Generacion del 27 Minigolfo models")
    ap.add_argument("--preset", choices=("lorca", "cernuda", "salinas", "alberti", "alberti_v2", "alberti_v3", "aleixandre", "guillen", "diego", "machado", "machado_v2", "machado_eco", "prados"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/vol/cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=500_000, help="Total training rows (e.g. 500000 or 1500000 for 3x wrap)")
    ap.add_argument("--wrap-rows", type=int, default=0, help="If >0 (e.g. 500000), strictly wrap rows[0..wrap_rows-1] in order (0 shuffling)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--optimizer", choices=("auto", "normuon_v4", "soap"), default="auto")
    ap.add_argument("--ademamix", action="store_true", help="Enable AdEMAMix on dense non-Muon params")
    ap.add_argument("--ademamix-alpha", type=float, default=4.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.999)
    ap.add_argument("--lr-matrix", type=float, default=None)
    ap.add_argument("--lr-tokens", type=float, default=None)
    ap.add_argument("--lr-pairs", type=float, default=None)
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--wd-matrix", type=float, default=None)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.0)
    ap.add_argument("--wd-head", type=float, default=0.02)
    ap.add_argument("--reg-start-frac", type=float, default=0.0, help="lex_drop/resid_drop are 0 before this fraction of steps")
    ap.add_argument("--wd-pairs-late", type=float, default=None, help="wd of the --wd-pairs groups from --reg-start-frac on")
    ap.add_argument("--lr-pairs-late-mult", type=float, default=1.0, help="LR multiplier of those groups from --reg-start-frac on")
    ap.add_argument("--reg-end-frac", type=float, default=None, help="from this fraction to the end, anneal lex_drop/resid_drop linearly")
    ap.add_argument("--reg-end-scale", type=float, default=1.0, help="dropout multiplier reached at the last step")
    ap.add_argument("--soap-freq", type=int, default=None)
    ap.add_argument("--soap-max-dim", type=int, default=1024)
    ap.add_argument("--decay-frac", type=float, default=None)
    ap.add_argument("--decay-shape", choices=("sqrt", "linear", "cosine"), default="sqrt")
    ap.add_argument("--lr-floor", type=float, default=None)
    ap.add_argument("--ema-rate", type=float, default=None, help="Default 0.0025 for Wave 4, 0.005 for floor>0, 0 for floor==0")
    ap.add_argument("--router-gamma", type=float, default=None, help="Aux-loss-free router bias update step")
    ap.add_argument("--router-freeze-frac", type=float, default=None, help="Fraction of training after which router bias is frozen")
    # Optional smooth loss ramp (PR #82 Picaro style, strict sequential order)
    ap.add_argument("--smooth-ramp", action="store_true", help="Enable smooth progressive lang/wiki ramp")
    ap.add_argument("--global-rw-norm", action="store_true", help="Unbiased global row-weight normalization (no microbatch renorm)")
    ap.add_argument("--lang-alpha", type=float, default=None)
    ap.add_argument("--byte-lang-beta", type=float, default=None)
    ap.add_argument("--wiki-boost", type=float, default=None)
    ap.add_argument("--cool-lang-alpha", type=float, default=0.85)
    ap.add_argument("--cool-byte-beta", type=float, default=0.70)
    ap.add_argument("--cool-wiki-boost", type=float, default=2.80)
    ap.add_argument("--mix3-start-frac", type=float, default=None, help="3rd data-mix phase: cool mix is reached here, then moves to --mix3-*")
    ap.add_argument("--mix3-lang-alpha", type=float, default=None, help="default: --cool-lang-alpha")
    ap.add_argument("--mix3-byte-beta", type=float, default=None, help="default: --cool-byte-beta")
    ap.add_argument("--mix3-wiki-boost", type=float, default=None, help="default: --cool-wiki-boost")
    ap.add_argument("--lang-ramp-frac", type=float, default=0.55)
    # Cooldown branching & runtime
    ap.add_argument("--save-branch-pct", type=int, default=0)
    ap.add_argument("--branch-from", type=Path, default=None)
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--cfg-override", type=str, default=None, help="JSON dict of Gen27Config overrides")
    ap.add_argument("--audit-rows", type=int, default=0, help="also audit FLOPs at this many rows")
    ap.add_argument("--audit-only", action="store_true")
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

    tok_path = ensure_tokenizer(args.cache_dir)
    wrap_rows = int(args.wrap_rows)
    distinct_rows = min(steps * batch, wrap_rows) if wrap_rows > 0 else (steps * batch)
    filas_repetidas = max(0, (steps * batch) - distinct_rows)
    segs, lids, is_wiki = open_prefix_shards(args.cache_dir, distinct_rows)

    is_w6 = args.preset in ("alberti_v3", "machado_v2", "machado_eco")
    is_w5 = args.preset in ("machado", "prados") or is_w6
    is_w4 = args.preset in ("guillen", "diego") or is_w5
    eff_lang_alpha = args.lang_alpha if args.lang_alpha is not None else (0.60 if is_w5 else (0.55 if is_w4 else 0.45))
    eff_byte_beta = args.byte_lang_beta if args.byte_lang_beta is not None else (0.50 if is_w5 else (0.45 if is_w4 else 0.35))
    eff_wiki_boost = args.wiki_boost if args.wiki_boost is not None else (1.60 if is_w5 else (1.45 if is_w4 else 1.30))
    eff_global_rw = args.global_rw_norm or is_w4

    if args.smooth_ramp:
        row_weights = compute_row_weights(lids, is_wiki, eff_lang_alpha, eff_byte_beta, eff_wiki_boost)
        row_weights_cool = (
            compute_row_weights(lids, is_wiki, args.cool_lang_alpha, args.cool_byte_beta, args.cool_wiki_boost)
            if is_w5
            else None
        )
    else:
        row_weights = np.ones((distinct_rows,), dtype=np.float32)
        row_weights_cool = None

    mix3_start = args.mix3_start_frac
    mix3 = (args.mix3_lang_alpha, args.mix3_byte_beta, args.mix3_wiki_boost)
    row_weights_mix3 = None
    if mix3_start is not None:
        assert row_weights_cool is not None, "--mix3-start-frac needs --smooth-ramp and a preset with a cooldown mix"
        assert 0.60 < mix3_start < 1.0, "--mix3-start-frac must be in (0.60, 1)"
        cool = (args.cool_lang_alpha, args.cool_byte_beta, args.cool_wiki_boost)
        row_weights_mix3 = compute_row_weights(lids, is_wiki, *(c if v is None else v for v, c in zip(mix3, cool)))
    else:
        assert mix3 == (None, None, None), "--mix3-* weights need --mix3-start-frac"
    if args.reg_end_frac is not None:
        assert 0.0 <= args.reg_end_frac < 1.0 and args.reg_end_scale >= 0.0, "bad --reg-end-frac/--reg-end-scale"
    else:
        assert args.reg_end_scale == 1.0, "--reg-end-scale needs --reg-end-frac"
    cool_end = 1.0 if mix3_start is None else mix3_start  # fraction at which the cool mix is fully reached

    # Wave 6: Metric-aligned MoE router balance weights (40/20/20/20 * byte-density^0.35, NO wiki distortion) from step 0!
    router_bal_weights = (
        compute_row_weights(lids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.35, wiki_boost=1.0)
        if is_w6
        else None
    )

    val_bundle = ensure_val_proxy(args.cache_dir, tok_path) if args.eval_proxy else None

    torch.manual_seed(args.seed)
    cfg = make_preset_config(args.preset)
    if args.cfg_override:
        for k, v in json.loads(args.cfg_override).items():
            assert hasattr(cfg, k), f"unknown config key {k}"
            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
        print("CFG_OVERRIDE:", args.cfg_override, flush=True)
    net = Gen27ForCausalLM(cfg).to(device).train()
    if cfg.lex_v4_tables > 0:
        c_tbl, s_tbl, p_tbl, s4_tbl = compute_lex_v4_tables(tok_path, bytelevel_utf8=is_w5)
        net.canon_table.copy_(c_tbl.to(device))
        net.suffix_table.copy_(s_tbl.to(device))
        if hasattr(net, "prefix_table"):
            net.prefix_table.copy_(p_tbl.to(device))
        if hasattr(net, "suffix4_table"):
            net.suffix4_table.copy_(s4_tbl.to(device))
    opt, opt_kind = build_optimizer_for_preset(args.preset, net, args)

    eff_floor = opt.floor
    default_ema = (0.0020 if is_w5 else (0.0025 if is_w4 else 0.005)) if eff_floor > 0.0 else 0.0
    ema_rate = args.ema_rate if args.ema_rate is not None else default_ema
    use_ema = ema_rate > 0.0
    ema = {k: v.clone() for k, v in net.state_dict().items()} if use_ema else None

    # Audit exact FLOPs for this run (strictly <= 3e17!)
    budget_run = audit_flops(net, opt, batch, steps, SEQ_LEN, device, use_ema=use_ema)
    budget_full = budget_run
    print("BUDGET_RUN:", json.dumps(budget_run), flush=True)
    if args.audit_rows > 0:
        b_full = audit_flops(net, opt, batch, args.audit_rows // batch, SEQ_LEN, device, use_ema=use_ema)
        print("BUDGET_FULL:", json.dumps(b_full), flush=True)
        if args.audit_only:
            raise SystemExit(0 if b_full["within_minigolfo_cap"] else 3)
    if not budget_run["within_minigolfo_cap"]:
        raise ValueError(
            f"Preset {args.preset} exceeds Minigolfo 3e17 FLOPs cap: "
            f"{budget_run['flops_reported']} > {MINIGOLFO_CAP}"
        )

    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)
    elif args.branch_from is not None and args.branch_from.is_file():
        start_step, elapsed_prev = load_snapshot(args.branch_from, net, ema, opt, device)
        print(f"BRANCHED from {args.branch_from} at step {start_step}/{steps} (elapsed_prev={elapsed_prev:.1f}s)", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    branch_step = max(1, steps * args.save_branch_pct // 100) if args.save_branch_pct > 0 else -1

    # _moe_dispatch_eager is isolated via @torch.compiler.disable, so compile works on dense AND MoE!
    use_compile = (not args.no_compile) and device.startswith("cuda")
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective
    if use_compile and args.reg_end_frac is not None:
        # the reg switches add graph variants; hitting the default limit (8) would silently drop blocks to eager
        torch._dynamo.config.recompile_limit = max(32, torch._dynamo.config.recompile_limit)

    meta = {
        "preset": args.preset,
        "optimizer": opt_kind,
        "use_ema": use_ema,
        "ema_rate": ema_rate,
        "smooth_ramp": args.smooth_ramp,
        "seed": args.seed,
        "batch": batch,
        "steps": steps,
        "tokens": steps * batch * SEQ_LEN,
        "distinct_rows": distinct_rows,
        "filas_repetidas": filas_repetidas,
        "wrap_rows": wrap_rows,
        "budget_run": budget_run,
        "budget_full_500m": budget_full,
        "config": cfg.to_dict(),
    }
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys] if ema is not None else None
    t0 = time.monotonic()
    last_save = t0

    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]

    # Late regularization: everything here is inert with the default options.
    reg_on = (
        args.reg_start_frac > 0.0
        or args.wd_pairs_late is not None
        or args.lr_pairs_late_mult != 1.0
        or args.reg_end_frac is not None
    )
    reg_ending = False
    lex_p = torch.zeros((), device=device)
    resid_p = torch.zeros((), device=device)
    reg_start = int(args.reg_start_frac * steps)  # first 0-based step of the late phase
    cfg_lex_drop = cfg.lex_drop
    blocks = [m for m in net.modules() if hasattr(m, "_resid_drop")]
    late_pairs = args.wd_pairs_late is not None or args.lr_pairs_late_mult != 1.0
    pairs_groups = pairs_param_groups(net, opt) if late_pairs else []
    reg_late = False

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, steps):
            step = i + 1
            net.zero_grad(set_to_none=True)
            if reg_on:
                drop_on = i >= reg_start
                for b in blocks:
                    b._resid_drop = float(cfg.resid_drop) if drop_on else 0.0
                # config.lex_drop is zeroed only for the forward; restored below so checkpoints keep it
                cfg.lex_drop = cfg_lex_drop if drop_on else 0.0
                p_end = 0.0
                if args.reg_end_frac is not None:
                    p_end = min(1.0, (step / steps - args.reg_end_frac) / (1.0 - args.reg_end_frac))
                if drop_on and p_end > 0.0:
                    mult = 1.0 - (1.0 - args.reg_end_scale) * p_end
                    lex_p.fill_(cfg_lex_drop * mult)
                    resid_p.fill_(float(cfg.resid_drop) * mult)
                    if not reg_ending:
                        reg_ending = True
                        net._lex_anneal_p = lex_p
                        for b in blocks:
                            b._anneal_p = resid_p
                        print(
                            f"REG_END step={step} from_frac={args.reg_end_frac} scale={args.reg_end_scale} "
                            f"lex_drop={cfg_lex_drop}->{cfg_lex_drop * args.reg_end_scale:g} "
                            f"resid_drop={cfg.resid_drop}->{cfg.resid_drop * args.reg_end_scale:g}",
                            flush=True,
                        )
                if drop_on and not reg_late:
                    reg_late = True
                    set_pairs_late(pairs_groups, args.wd_pairs_late, args.lr_pairs_late_mult)
                    wd_now = ",".join(map(str, sorted({g["weight_decay"] for g in pairs_groups}))) or "unchanged"
                    print(
                        f"REG_PHASE step={step} lex_drop={cfg.lex_drop} resid_drop={blocks[0]._resid_drop} "
                        f"wd_pairs={wd_now} lr_pairs_mult={args.lr_pairs_late_mult}",
                        flush=True,
                    )
            loss_acc = torch.zeros((), device=device)
            unw_acc = 0.0

            s_idx, e_idx = i * batch, step * batch
            tok_np = slice_prefix_rows(segs, s_idx, e_idx, wrap_rows=wrap_rows)
            rw_np = slice_1d_wrap(row_weights, s_idx, e_idx, wrap_rows=wrap_rows)
            frac_step = step / max(1.0, float(steps))
            if args.smooth_ramp and row_weights_cool is not None:
                # Wave 5/6 2-phase Domain Annealing:
                # 0->60%: smooth ramp 1.0 -> (0.60, 0.50, 1.60); 60%->100%: smooth ramp -> (0.85, 0.70, 2.80)
                # With --mix3-start-frac G: cool mix reached at G, then G->100% ramps cool -> mix3.
                # Every vector has global mean 1, so their blends do too (--global-rw-norm stays unbiased).
                if frac_step <= 0.60:
                    p1 = frac_step / 0.60
                    rw_np = ((1.0 - p1) + p1 * rw_np).astype(np.float32)
                elif frac_step <= cool_end:
                    p2 = min(1.0, (frac_step - 0.60) / (0.40 if mix3_start is None else cool_end - 0.60))
                    rw_c = slice_1d_wrap(row_weights_cool, s_idx, e_idx, wrap_rows=wrap_rows)
                    rw_np = ((1.0 - p2) * rw_np + p2 * rw_c).astype(np.float32)
                else:
                    p3 = min(1.0, (frac_step - cool_end) / (1.0 - cool_end))
                    rw_c = slice_1d_wrap(row_weights_cool, s_idx, e_idx, wrap_rows=wrap_rows)
                    rw_3 = slice_1d_wrap(row_weights_mix3, s_idx, e_idx, wrap_rows=wrap_rows)
                    rw_np = ((1.0 - p3) * rw_c + p3 * rw_3).astype(np.float32)
            elif args.smooth_ramp and args.lang_ramp_frac > 0.0:
                ramp_p = min(1.0, step / max(1.0, steps * args.lang_ramp_frac))
                rw_np = ((1.0 - ramp_p) + ramp_p * rw_np).astype(np.float32)
                if not eff_global_rw:
                    rw_np = (rw_np / max(1e-6, float(rw_np.mean()))).astype(np.float32)
            z_scale = (1.0 - 0.5 * max(0.0, (frac_step - 0.60) / 0.40)) if is_w5 else 1.0
            z_scale_t = torch.tensor(z_scale, device=device, dtype=torch.float32)
            rbw_np = slice_1d_wrap(router_bal_weights, s_idx, e_idx, wrap_rows=wrap_rows) if router_bal_weights is not None else None
            lid_np = slice_1d_wrap(lids, s_idx, e_idx, wrap_rows=wrap_rows)

            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                b_rbw = (
                    torch.from_numpy(rbw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                    if rbw_np is not None
                    else None
                )
                with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                    part, tok_nll = obj_fn(
                        b_tok[:, :-1],
                        b_tok[:, 1:],
                        row_weights=b_rw,
                        global_rw_norm=eff_global_rw,
                        z_loss_scale=z_scale_t,
                        router_row_weights=b_rbw,
                    )
                    scaled = part * (micro / batch)
                scaled.backward()
                loss_acc += scaled.detach()
                rn = tok_nll.mean(dim=-1).cpu().numpy()
                unw_acc += float(rn.mean()) * (micro / batch)
                for lv, nv in zip(lid_np[m0:m1], rn):
                    lang_sum[int(lv)] += float(nv)
                    lang_cnt[int(lv)] += 1

            cfg.lex_drop = cfg_lex_drop
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            if cfg.moe_layers:
                # Aux-loss-free bias update:
                # Wave 4 (guillen/diego): gamma=0.005 (decay 85%->90%) + aux=0.005
                # alberti_v2: gamma=0.01 (decay 85%->90%) + aux=0.01
                # earlier presets: gamma=0.001 (decay 70%->80%)
                def_g = 0.005 if is_w4 else (0.01 if args.preset == "alberti_v2" else 0.001)
                def_f = 0.90 if (is_w4 or args.preset == "alberti_v2") else 0.80
                g_max = args.router_gamma if args.router_gamma is not None else def_g
                f_end = args.router_freeze_frac if args.router_freeze_frac is not None else def_f
                f_start = max(0.0, f_end - (0.05 if f_end >= 0.85 else 0.10))
                frac = i / max(1, steps - 1)
                if frac < f_start:
                    gamma = g_max
                elif frac < f_end:
                    gamma = g_max * (f_end - frac) / max(1e-6, f_end - f_start)
                else:
                    gamma = 0.0
                net.update_router_biases(gamma)

            if ema_vals is not None:
                alpha = max(1.0 / step, ema_rate)
                torch._foreach_lerp_(ema_vals, params, alpha)

            if step == branch_step:
                b_path = args.out / f"branch_{args.save_branch_pct}" / "state.pt"
                save_snapshot(b_path, step, elapsed_prev + (time.monotonic() - t0), net, ema, opt)
                print(f"Saved cooldown branch snapshot at step {step}/{steps} -> {b_path}", flush=True)

            if step <= 3 or step % 100 == 0 or step in cuts or step == steps:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "tokens": step * batch * SEQ_LEN,
                    "loss": round(float(loss_acc), 5),
                    "unw_nll": round(unw_acc, 5),
                    "lang_nll": {
                        l: round(lang_sum[k] / max(1, lang_cnt[k]), 5)
                        for k, l in enumerate(("es", "ca", "gl", "eu"))
                    },
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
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
                if step < steps and (time.monotonic() - last_save) >= 600.0 and not os.environ.get("GF_NO_RESUME"):
                    save_snapshot(resume_file, step, elapsed, net, ema, opt)
                    last_save = time.monotonic()

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                export_sd = ema if ema is not None else net.state_dict()
                save_hf_checkpoint(net, export_sd, tok_path, args.out / ck_name)
                if args.save_raw_ck100 and cuts[step] == 100 and ema is not None:
                    save_hf_checkpoint(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                print(f"Saved HF checkpoint {ck_name}", flush=True)

    elapsed = elapsed_prev + (time.monotonic() - t0)
    proxy_res = None
    if val_bundle is not None:
        t_ev = time.monotonic()
        eval_sd = ema if ema is not None else net.state_dict()
        proxy_main = eval_val_proxy(net, eval_sd, val_bundle, device)
        proxy_res = {"main": proxy_main, "eval_s": round(time.monotonic() - t_ev, 2)}
        if args.save_raw_ck100 and ema is not None:
            proxy_res["raw"] = eval_val_proxy(net, net.state_dict(), val_bundle, device)
        (args.out / "proxy_eval.json").write_text(json.dumps(proxy_res, indent=2) + "\n", encoding="utf-8")
        print("PROXY_EVAL:", json.dumps(proxy_main), flush=True)

    if resume_file.parent.exists():
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    vram_max = round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2)
    summary = {
        **meta,
        "gpu": gpu_name,
        "horas_gpu": round(elapsed / 3600.0, 4),
        "tokens_por_s": round(((steps - start_step) * batch * SEQ_LEN) / max(1e-6, time.monotonic() - t0), 1),
        "vram_max_gb": vram_max,
        "elapsed_s": round(elapsed, 2),
        "proxy_eval": proxy_res,
    }
    (args.out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    del net, ema, opt
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    run_training(build_parser().parse_args())
