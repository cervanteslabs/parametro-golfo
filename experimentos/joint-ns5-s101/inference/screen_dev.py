#!/usr/bin/env python3
"""Cheap dev-only screening of P (Baciyelmo v2 phrases) and C (prefix_calibrate) without touching the exam.

Runs on pinned #268 ck_050 (or a local plain packed ck_050) over strictly unseen shard-0 rows [382464, 384512),
split once at 383488 into half 1 and half 2. Single neural forward pass per batch.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from export_candidate import (  # noqa: E402
    PHRASE_REVISION,
    PHRASE_SHA,
    PHRASES_REPO,
    TOKENIZER_SHA256,
    fetch_phrase_shard,
    read_phrase_meta,
    verify_sha,
)
from modeling_joint_ns5 import (  # noqa: E402
    Gen27W7NGJPlusConfig,
    Gen27W7NGJPlusForCausalLM,
    _NG_LOW,
    _gpt2_unicode_to_bytes,
    ng_feats,
    phrase_matches,
    phrase_probs,
    prefix_calibrate,
    w7_dist_full,
)

DEV_REPO = "Pablosc528/minigolfo-moe128-memoria-conjunta-s101"
DEV_REV = "b5e20944bd8478e69000e213cde74d63394693f4"
DEV_START = 382_464
DEV_SPLIT = 383_488
DEV_END = 384_512
LANGS = ("es", "ca", "gl", "eu")
WEIGHTS = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}


def build_token_byte_lengths(tokenizer_json: Path) -> np.ndarray:
    verify_sha(tokenizer_json, TOKENIZER_SHA256)
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes()
    lengths = np.zeros(len(vocab), dtype=np.int32)
    for piece, tid in vocab.items():
        if tid <= 1:
            lengths[tid] = 0
        else:
            lengths[tid] = len(bytes(u2b[c] for c in piece))
    return lengths


@torch.no_grad()
def calibrate_with_diagnostics(logits: torch.Tensor, ids: torch.Tensor, *, eos: int = 1, mode: str = "full", chunk: int = 64):
    """Same exact math as prefix_calibrate, also returning late-window posterior weights and repeat mass stats."""
    settings = [(1.0, 0.0)]
    if mode in ("full", "temp"):
        settings += [(0.94, 0.0), (1.06, 0.0)]
    if mode in ("full", "repeat"):
        settings += [(1.0, -0.40), (1.0, 0.40)]
    prior = logits.new_tensor(
        [0.5] + [0.5 / (len(settings) - 1)] * (len(settings) - 1), dtype=torch.float64
    ).log()
    b, t, v = logits.shape
    last = torch.zeros((b, v), device=ids.device, dtype=torch.int32)
    pos = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32).expand(b, -1)
    reset = ids.eq(eos)
    boundary = torch.where(reset, pos, 0).cummax(1).values
    acc = prior.new_zeros((b, len(settings)))
    out = torch.empty_like(logits, dtype=torch.float32)
    late_weights_sum = torch.zeros(len(settings), device=ids.device, dtype=torch.float64)
    late_count = 0
    pred_rep_mass_sum = 0.0
    actual_rep_sum = 0.0
    rep_pos_count = 0
    for lo in range(0, t, chunk):
        hi = min(t, lo + chunk)
        x = ids[:, lo:hi].long()
        visits = last[:, None, :].expand(-1, hi - lo, -1).clone()
        visits.scatter_(2, x[..., None], pos[:, lo:hi, None])
        visits = visits.cummax(1).values
        last = visits[:, -1].clone()
        seen = (visits > boundary[:, lo:hi, None]).float()
        lp = logits[:, lo:hi].float().log_softmax(-1)
        experts = [(lp * beta + shift * seen).log_softmax(-1) for beta, shift in settings]
        nxt = ids[:, lo + 1 : min(hi + 1, t)].long()
        scores = torch.stack(
            [e[:, : nxt.size(1)].gather(-1, nxt[..., None]).squeeze(-1) for e in experts], -1
        ).double()
        sums = torch.cat([acc[:, None], scores], 1).cumsum(1)
        here = sums[:, : hi - lo]
        idx = torch.where(reset[:, lo:hi], pos[:, lo:hi] - lo, 0).cummax(1).values.long()
        base = torch.cat([acc.new_zeros((b, 1, len(settings))), here], 1)
        history = here - base.gather(1, idx[..., None].expand(-1, -1, len(settings)))
        weights = (history + prior).softmax(-1).float()
        if hi < t:
            acc = history[:, -1] + scores[:, -1]
        mixture = torch.zeros_like(lp)
        for k, e in enumerate(experts):
            mixture.addcmul_(weights[..., k : k + 1], e.exp())
        out[:, lo:hi] = mixture.clamp_min(1e-30).log().log_softmax(-1)

        if mode == "full":
            # Late-window posterior weights (positions >= 500)
            if hi > 500:
                s0 = max(0, 500 - lo)
                w_late = weights[:, s0:]
                late_weights_sum += w_late.double().sum(dim=(0, 1))
                late_count += int(w_late.shape[0] * w_late.shape[1])
            # Predicted repeat mass (under parent lp) vs actual repeat rate on non-special targets
            if nxt.size(1) > 0:
                valid_t = nxt > 1
                p_parent = lp[:, : nxt.size(1)].exp()
                seen_cur = seen[:, : nxt.size(1)]
                pred_rep = (p_parent * seen_cur).sum(dim=-1)
                act_rep = seen_cur.gather(-1, nxt[..., None]).squeeze(-1)
                pred_rep_mass_sum += float(pred_rep[valid_t].double().sum().item())
                actual_rep_sum += float(act_rep[valid_t].double().sum().item())
                rep_pos_count += int(valid_t.sum().item())

    diag = {
        "late_weights_sum": late_weights_sum.cpu().tolist(),
        "late_count": late_count,
        "pred_rep_mass_sum": pred_rep_mass_sum,
        "actual_rep_sum": actual_rep_sum,
        "rep_pos_count": rep_pos_count,
    }
    return out, diag


def load_dev_model(ck_dir: Path | None, cache_dir: Path, device: str):
    """Load #268 ck_050 (or local ck_050) safely via local reviewed Gen27W7NGJPlusForCausalLM."""
    if ck_dir is not None:
        cfg_path = ck_dir / "config.json"
        w_path = ck_dir / "model.safetensors"
        source_desc = str(ck_dir)
    else:
        cfg_path = Path(hf_hub_download(DEV_REPO, "ck_050/config.json", revision=DEV_REV, cache_dir=str(cache_dir)))
        w_path = Path(hf_hub_download(DEV_REPO, "ck_050/model.safetensors", revision=DEV_REV, cache_dir=str(cache_dir)))
        source_desc = f"{DEV_REPO}@{DEV_REV}/ck_050"

    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    unused = {"_name_or_path", "model_type", "auto_map", "architectures", "transformers_version"}
    fields = {k: v for k, v in cfg_raw.items() if k not in unused}
    fields["use_phrase_memory"] = False
    fields["use_prefix_calibration"] = False
    fields["br_records"] = 0
    fields["br_edges"] = 0
    cfg = Gen27W7NGJPlusConfig(**fields)
    with torch.device("meta"):
        model = Gen27W7NGJPlusForCausalLM(cfg)
    sd = load_file(str(w_path), device="cpu")
    model.load_state_dict(sd, strict=True, assign=True)
    # Reinitialize non-persistent buffers (cos/sin/tri/dist_buckets/router_bias_init)
    max_len = cfg.max_position_embeddings
    pos = torch.arange(max_len, dtype=torch.float32)
    half = cfg.head_dim // 2
    phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
    model.register_buffer("cos", phase.cos()[None, None], persistent=False)
    model.register_buffer("sin", phase.sin()[None, None], persistent=False)
    model.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
    from modeling_joint_ns5 import _build_log_dist_buckets
    model.register_buffer("dist_buckets", _build_log_dist_buckets(max_len, cfg.pointer_dist_buckets), persistent=False)
    init_b = [0.0, -2.0, -2.0, -2.0, -2.0, -3.2, -2.6, -2.2, -1.8, -1.6, -2.4]
    model.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
    model = model.eval().to(device)
    return model, source_desc


def summarize_metrics(nll_ns: np.ndarray, nll_all: np.ndarray, bytes_ns: np.ndarray,
                      toks_ns: np.ndarray, lids: np.ndarray, wiki: np.ndarray) -> dict:
    ln2 = math.log(2.0)
    by_lang = {}
    for li, lang in enumerate(LANGS):
        m = lids == li
        b = float(bytes_ns[m].sum())
        tn = float(toks_ns[m].sum())
        by_lang[lang] = {
            "rows": int(m.sum()),
            "bpb_non_special": float(nll_ns[m].sum()) / (ln2 * max(1.0, b)),
            "bpb_all_targets_over_content_bytes": float(nll_all[m].sum()) / (ln2 * max(1.0, b)),
            "nats_per_tok_non_special": float(nll_ns[m].sum()) / max(1.0, tn),
            "nats_per_tok_all": float(nll_all[m].sum()) / max(1.0, 1000.0 * int(m.sum())),
        }
    weighted_bpb = sum(WEIGHTS[l] * by_lang[l]["bpb_non_special"] for l in LANGS)
    weighted_bpb_all = sum(WEIGHTS[l] * by_lang[l]["bpb_all_targets_over_content_bytes"] for l in LANGS)
    by_source = {}
    for sname, sval in (("web", 0), ("wiki", 1)):
        ms = wiki == sval
        b = float(bytes_ns[ms].sum())
        by_source[sname] = {
            "rows": int(ms.sum()),
            "bpb_non_special": float(nll_ns[ms].sum()) / (ln2 * max(1.0, b)),
        }
    return {
        "weighted_bpb": weighted_bpb,
        "weighted_bpb_all": weighted_bpb_all,
        "by_lang": by_lang,
        "by_source": by_source,
    }


def paired_block_bootstrap(nll_a: np.ndarray, nll_b: np.ndarray, bytes_ns: np.ndarray,
                           lids: np.ndarray, block_size: int = 32, reps: int = 2000, seed: int = 20261231) -> dict:
    """Block-paired resampling over contiguous row blocks. Positive delta = a - b (b is better)."""
    n = len(nll_a)
    n_blocks = n // block_size
    rng = np.random.default_rng(seed)
    ln2 = math.log(2.0)
    # Precompute per-block, per-lang sums
    ba = np.zeros((n_blocks, 4), dtype=np.float64)
    bb = np.zeros((n_blocks, 4), dtype=np.float64)
    by = np.zeros((n_blocks, 4), dtype=np.float64)
    for k in range(n_blocks):
        sl = slice(k * block_size, (k + 1) * block_size)
        for li in range(4):
            m = lids[sl] == li
            ba[k, li] = nll_a[sl][m].sum()
            bb[k, li] = nll_b[sl][m].sum()
            by[k, li] = bytes_ns[sl][m].sum()
    w = np.array([0.4, 0.2, 0.2, 0.2], dtype=np.float64)
    deltas = np.empty(reps, dtype=np.float64)
    for r in range(reps):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        sa = ba[idx].sum(axis=0)
        sb = bb[idx].sum(axis=0)
        sy = np.maximum(1.0, by[idx].sum(axis=0))
        deltas[r] = ((sa - sb) / (ln2 * sy) @ w) * 1000.0  # mBPB
    return {
        "block_size": block_size,
        "n_blocks": n_blocks,
        "mean_mbpb": float(deltas.mean()),
        "ci95_mbpb": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "p_improved": float((deltas > 0).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", type=Path, default=Path("resultados/joint-ns5-s101/datos"))
    ap.add_argument("--cache", type=Path, default=Path("resultados/joint-ns5-s101/screen_cache"))
    ap.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional local plain packed ck_050")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t_start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    tok_bytes = build_token_byte_lengths(args.datos / "tokenizer.json")
    tok_mm = np.memmap(args.datos / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(500_000, 1001))
    lang_mm = np.memmap(args.datos / "shard_0_lang.int8", dtype=np.int8, mode="r", shape=(500_000,))
    wiki_mm = np.memmap(args.datos / "shard_0_wiki.uint8", dtype=np.uint8, mode="r", shape=(500_000,))

    rows_np = np.asarray(tok_mm[DEV_START:DEV_END], dtype=np.int64)
    lids_np = np.asarray(lang_mm[DEV_START:DEV_END], dtype=np.int8)
    wiki_np = np.asarray(wiki_mm[DEV_START:DEV_END], dtype=np.uint8)
    n_rows = len(rows_np)
    assert n_rows == 2048

    print("Loading dev model and verified ck_050 phrase shard...", flush=True)
    model, source_desc = load_dev_model(args.checkpoint_dir, args.cache, args.device)
    phrase_path = fetch_phrase_shard(args.cache, "ck_050")
    _, _, pivot = read_phrase_meta(phrase_path)
    pmem = load_file(str(phrase_path), device="cpu")
    br_index = pmem["br_index"].to(args.device)
    br_edges = pmem["br_edges"].to(args.device)
    br_flags = pmem["br_flags"].to(args.device)
    br_bpe = pmem["br_bpe"].to(args.device)
    del pmem

    variants = ("plain", "P", "P+C", "P+C_temp", "P+C_repeat", "plain+C")
    row_nll_ns = {v: np.zeros(n_rows, dtype=np.float64) for v in variants}
    row_nll_all = {v: np.zeros(n_rows, dtype=np.float64) for v in variants}
    row_bytes_ns = np.zeros(n_rows, dtype=np.int64)
    row_toks_ns = np.zeros(n_rows, dtype=np.int64)
    row_special_cnt = np.zeros(n_rows, dtype=np.int64)

    # Stratified P gain by pre-target indicators (non-special targets)
    strata_names = ("no_ng_support", "has_ng_support", "has_phrase_match")
    strata_plain_nll = {s: 0.0 for s in strata_names}
    strata_p_nll = {s: 0.0 for s in strata_names}
    strata_bytes = {s: 0.0 for s in strata_names}
    strata_toks = {s: 0 for s in strata_names}

    c_diag_acc = {
        "late_weights_sum": np.zeros(5, dtype=np.float64),
        "late_count": 0,
        "pred_rep_mass_sum": 0.0,
        "actual_rep_sum": 0.0,
        "rep_pos_count": 0,
    }
    timing = {"backbone_and_ng_s": 0.0, "phrase_s": 0.0, "calibrate_s": 0.0}

    tok_bytes_t = torch.from_numpy(tok_bytes).to(args.device)
    tabs = model._ng_tabs()

    with torch.no_grad():
        for i0 in range(0, n_rows, args.batch_size):
            i1 = min(n_rows, i0 + args.batch_size)
            batch = torch.from_numpy(rows_np[i0:i1]).to(args.device, dtype=torch.long)
            ids = batch[:, :-1].contiguous()
            y = batch[:, 1:].contiguous()
            non_special = y > 1
            y_bytes = tok_bytes_t[y].float() * non_special.float()
            row_bytes_ns[i0:i1] = y_bytes.sum(dim=-1).long().cpu().numpy()
            row_toks_ns[i0:i1] = non_special.sum(dim=-1).long().cpu().numpy()
            row_special_cnt[i0:i1] = (~non_special).sum(dim=-1).long().cpu().numpy()

            # 1) Single forward pass for W7 + joint count memory
            t0 = time.monotonic()
            lp_base, x_final, mix = w7_dist_full(model, ids)
            lp_base = lp_base.float()
            (f, B, S, _), hs = ng_feats(tabs, model.ng_orders, ids)
            has_ng_support = f.any(dim=-1)
            w = model.ng_gate(f, B, S, x_final, mix)
            bsz, tlen, V = lp_base.shape
            coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(-1)
            out = lp_base.exp() * coef[..., None]
            flat = out.view(bsz * tlen, V)
            for oi, o in enumerate(model.ng_orders):
                pk, pa = tabs[f"ng_pk{o}"], tabs[f"ng_pa{o}"]
                h, fi = hs[oi], f[..., oi]
                lo = torch.searchsorted(pk, h)
                hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
                n = torch.where(fi, hi - lo, 0).flatten()
                tot = int(n.sum())
                if tot == 0:
                    continue
                r_idx = torch.repeat_interleave(torch.arange(bsz * tlen, device=ids.device), n)
                start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                idx = lo.flatten()[r_idx] + (torch.arange(tot, device=ids.device) - start)
                tok = pk[idx] & _NG_LOW
                val = pa[idx].float() * (w[..., 1 + oi] / B[..., oi]).flatten()[r_idx]
                flat.index_put_((r_idx, tok), val, accumulate=True)
            lp_plain = out.clamp_min(1e-30).log()
            lp_plain = lp_plain - lp_plain.logsumexp(dim=-1, keepdim=True)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            timing["backbone_and_ng_s"] += time.monotonic() - t0

            # 2) Phrase retrieval P (plus pre-target phrase match indicator)
            t1 = time.monotonic()
            depth, _, _, _, _ = phrase_matches(ids, br_index, pivot)
            has_phrase = depth > 0
            p_after = phrase_probs(lp_plain.exp(), ids, br_index, pivot, br_edges, br_flags, br_bpe)
            lp_p = p_after.clamp_min(1e-30).log()
            lp_p = lp_p - lp_p.logsumexp(dim=-1, keepdim=True)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            timing["phrase_s"] += time.monotonic() - t1

            # 3) Prefix calibration C (full + temp + repeat on P, plus full on plain)
            t2 = time.monotonic()
            lp_pc, diag = calibrate_with_diagnostics(lp_p, ids, eos=1, mode="full")
            lp_pc_temp = prefix_calibrate(lp_p, ids, eos=1, mode="temp")
            lp_pc_rep = prefix_calibrate(lp_p, ids, eos=1, mode="repeat")
            lp_plain_c = prefix_calibrate(lp_plain, ids, eos=1, mode="full")
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            timing["calibrate_s"] += time.monotonic() - t2

            c_diag_acc["late_weights_sum"] += np.array(diag["late_weights_sum"], dtype=np.float64)
            c_diag_acc["late_count"] += diag["late_count"]
            c_diag_acc["pred_rep_mass_sum"] += diag["pred_rep_mass_sum"]
            c_diag_acc["actual_rep_sum"] += diag["actual_rep_sum"]
            c_diag_acc["rep_pos_count"] += diag["rep_pos_count"]

            # Collect row-level NLLs
            for vname, lp in (
                ("plain", lp_plain),
                ("P", lp_p),
                ("P+C", lp_pc),
                ("P+C_temp", lp_pc_temp),
                ("P+C_repeat", lp_pc_rep),
                ("plain+C", lp_plain_c),
            ):
                tok_nll = -lp.gather(-1, y[..., None]).squeeze(-1).double()
                row_nll_all[vname][i0:i1] = tok_nll.sum(dim=-1).cpu().numpy()
                row_nll_ns[vname][i0:i1] = (tok_nll * non_special.double()).sum(dim=-1).cpu().numpy()

            # Pre-target strata for P vs plain
            nll_pl = -lp_plain.gather(-1, y[..., None]).squeeze(-1).double()
            nll_ph = -lp_p.gather(-1, y[..., None]).squeeze(-1).double()
            for sname, mask in (
                ("no_ng_support", (~has_ng_support) & non_special),
                ("has_ng_support", has_ng_support & non_special),
                ("has_phrase_match", has_phrase & non_special),
            ):
                strata_plain_nll[sname] += float(nll_pl[mask].sum().item())
                strata_p_nll[sname] += float(nll_ph[mask].sum().item())
                strata_bytes[sname] += float(y_bytes[mask].double().sum().item())
                strata_toks[sname] += int(mask.sum().item())

            if i1 % 256 == 0 or i1 == n_rows:
                print(f"Screened {i1}/{n_rows} rows ({time.monotonic() - t_start:.1f}s)", flush=True)

    # Summarize half 1, half 2, and pooled
    half_slices = {
        "half1": slice(0, DEV_SPLIT - DEV_START),
        "half2": slice(DEV_SPLIT - DEV_START, n_rows),
        "pooled": slice(0, n_rows),
    }
    summaries = {}
    for hname, sl in half_slices.items():
        summaries[hname] = {
            v: summarize_metrics(
                row_nll_ns[v][sl], row_nll_all[v][sl], row_bytes_ns[sl], row_toks_ns[sl], lids_np[sl], wiki_np[sl]
            )
            for v in variants
        }

    # Precommitted gates
    p_h1_gain = (summaries["half1"]["plain"]["weighted_bpb"] - summaries["half1"]["P"]["weighted_bpb"]) * 1000.0
    p_h2_gain = (summaries["half2"]["plain"]["weighted_bpb"] - summaries["half2"]["P"]["weighted_bpb"]) * 1000.0
    p_pooled_gain = (summaries["pooled"]["plain"]["weighted_bpb"] - summaries["pooled"]["P"]["weighted_bpb"]) * 1000.0
    p_passed = (p_h1_gain > 0.0) and (p_h2_gain > 0.0)

    parent = "P" if p_passed else "plain"
    c_var = "P+C" if p_passed else "plain+C"
    c_h1_gain = (summaries["half1"][parent]["weighted_bpb"] - summaries["half1"][c_var]["weighted_bpb"]) * 1000.0
    c_h2_gain = (summaries["half2"][parent]["weighted_bpb"] - summaries["half2"][c_var]["weighted_bpb"]) * 1000.0
    c_pooled_gain = (summaries["pooled"][parent]["weighted_bpb"] - summaries["pooled"][c_var]["weighted_bpb"]) * 1000.0
    c_lang_deltas = {
        l: (
            summaries["pooled"][parent]["by_lang"][l]["bpb_non_special"]
            - summaries["pooled"][c_var]["by_lang"][l]["bpb_non_special"]
        ) * 1000.0
        for l in LANGS
    }
    c_no_lang_loss = all(d >= -0.50 for d in c_lang_deltas.values())
    c_passed = (c_h1_gain > 0.0) and (c_h2_gain > 0.0) and (c_pooled_gain >= 0.20) and c_no_lang_loss

    # Paired block bootstrap within each half and pooled
    boot = {}
    for label, a_var, b_var in (("P_vs_plain", "plain", "P"), ("C_vs_parent", parent, c_var)):
        boot[label] = {}
        for hname, sl in half_slices.items():
            boot[label][hname] = paired_block_bootstrap(
                row_nll_ns[a_var][sl], row_nll_ns[b_var][sl], row_bytes_ns[sl], lids_np[sl]
            )

    # Check single-row / outlier concentration
    ln2 = math.log(2.0)
    row_delta_p = (row_nll_ns["plain"] - row_nll_ns["P"]) / (ln2 * np.maximum(1, row_bytes_ns)) * 1000.0
    row_delta_c = (row_nll_ns[parent] - row_nll_ns[c_var]) / (ln2 * np.maximum(1, row_bytes_ns)) * 1000.0

    strata_report = {}
    for sname in strata_names:
        b = max(1.0, strata_bytes[sname])
        bpb_pl = strata_plain_nll[sname] / (ln2 * b)
        bpb_ph = strata_p_nll[sname] / (ln2 * b)
        strata_report[sname] = {
            "tokens": strata_toks[sname],
            "bytes": strata_bytes[sname],
            "plain_bpb": bpb_pl,
            "P_bpb": bpb_ph,
            "gain_mbpb": (bpb_pl - bpb_ph) * 1000.0,
        }

    report = {
        "source_model": source_desc,
        "phrase_source": f"{PHRASES_REPO}@{PHRASE_REVISION}/ck_050",
        "phrase_sha256": PHRASE_SHA["ck_050"],
        "rows": [DEV_START, DEV_END],
        "split": DEV_SPLIT,
        "total_non_special_tokens": int(row_toks_ns.sum()),
        "total_special_tokens": int(row_special_cnt.sum()),
        "total_non_special_bytes": int(row_bytes_ns.sum()),
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "timing_s": {k: round(v, 2) for k, v in timing.items()},
        "summaries": summaries,
        "diagnostics": {
            "P_strata": strata_report,
            "C_temp_vs_P_pooled_mbpb": (summaries["pooled"]["P"]["weighted_bpb"] - summaries["pooled"]["P+C_temp"]["weighted_bpb"]) * 1000.0,
            "C_repeat_vs_P_pooled_mbpb": (summaries["pooled"]["P"]["weighted_bpb"] - summaries["pooled"]["P+C_repeat"]["weighted_bpb"]) * 1000.0,
            "C_late_posterior_weights": (c_diag_acc["late_weights_sum"] / max(1, c_diag_acc["late_count"])).tolist(),
            "C_pred_repeat_mass": c_diag_acc["pred_rep_mass_sum"] / max(1, c_diag_acc["rep_pos_count"]),
            "C_actual_repeat_rate": c_diag_acc["actual_rep_sum"] / max(1, c_diag_acc["rep_pos_count"]),
            "top5_row_gain_P_mbpb": sorted(row_delta_p.tolist(), reverse=True)[:5],
            "bottom5_row_gain_P_mbpb": sorted(row_delta_p.tolist())[:5],
            "top5_row_gain_C_mbpb": sorted(row_delta_c.tolist(), reverse=True)[:5],
            "bottom5_row_gain_C_mbpb": sorted(row_delta_c.tolist())[:5],
        },
        "block_bootstrap": boot,
        "gates": {
            "P_half1_gain_mbpb": p_h1_gain,
            "P_half2_gain_mbpb": p_h2_gain,
            "P_pooled_gain_mbpb": p_pooled_gain,
            "P_passed": p_passed,
            "C_parent": parent,
            "C_half1_gain_mbpb": c_h1_gain,
            "C_half2_gain_mbpb": c_h2_gain,
            "C_pooled_gain_mbpb": c_pooled_gain,
            "C_lang_deltas_mbpb": c_lang_deltas,
            "C_no_lang_loss_gt_0_50": c_no_lang_loss,
            "C_passed": c_passed,
            "selected_recipe": {
                "use_interp": True,
                "use_phrase": p_passed,
                "use_calibration": c_passed,
            },
        },
    }
    (args.out / "screen_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.out / "row_losses.npz",
        lids=lids_np,
        wiki=wiki_np,
        bytes_ns=row_bytes_ns,
        toks_ns=row_toks_ns,
        **{f"nll_ns_{v}": row_nll_ns[v] for v in variants},
        **{f"nll_all_{v}": row_nll_all[v] for v in variants},
    )
    print("SCREEN_GATES:", json.dumps(report["gates"], indent=2), flush=True)
    print("SCREEN_DIAG:", json.dumps(report["diagnostics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
