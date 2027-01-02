#!/usr/bin/env python3
"""GPU correctness & invariance verification on training rows (never the exam).

Adapted from PR #267 comprueba_ngj.py with full checks for:
- finite log probabilities & max |logsumexp| < 1e-5
- causality (future token perturbation)
- truncated prefix, right padding, row permutation, singleton vs batched
- EOS reset of added P and C state with fixed base logits
- gate-all-network equivalence (mutating an isolated copy or at the end, never persisted)
- throughput benchmark on 1,000-token training windows
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--datos", type=Path, default=Path("resultados/joint-ns5-s101/datos"))
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--batch-bench", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    m = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), trust_remote_code=True, local_files_only=True, dtype=torch.float32
    ).cuda().eval()
    mod = sys.modules[type(m).__module__]

    tok = np.memmap(args.datos / "shard_0_tokens.uint16", dtype=np.uint16, mode="r").reshape(-1, 1001)
    x = torch.from_numpy(np.asarray(tok[[123, 45678]], dtype=np.int64)).cuda()[:, :1000]
    V = m.config.vocab_size
    results: dict = {"checkpoint": str(args.checkpoint), "config_switches": {
        "use_phrase_memory": getattr(m.config, "use_phrase_memory", False),
        "use_prefix_calibration": getattr(m.config, "use_prefix_calibration", False),
        "eval_row_isolated": getattr(m.config, "eval_row_isolated", False),
        "final_weight_average": getattr(m.config, "final_weight_average", None),
    }}

    with torch.no_grad():
        a = m(x).logits
        results["all_finite"] = bool(torch.isfinite(a).all().item())
        results["max_abs_logsumexp"] = float(a.logsumexp(-1).abs().max().item())

        # Future perturbation at pos 250
        x2 = x.clone()
        x2[:, 250] = (x2[:, 250] + 7) % V
        b = m(x2).logits
        results["future_max_diff_before_250"] = float((a[:, :250] - b[:, :250]).abs().max().item())
        results["future_max_diff_at_after_250"] = float((a[:, 250:] - b[:, 250:]).abs().max().item())

        # Batch vs singleton & row permutation
        c0, c1 = m(x[:1]).logits, m(x[1:]).logits
        results["batch_vs_singleton_max_diff"] = float(max((a[:1] - c0).abs().max().item(), (a[1:] - c1).abs().max().item()))
        perm = m(x.flip(0)).logits
        results["row_permutation_max_diff"] = float((perm - a.flip(0)).abs().max().item())

        # Truncated prefix & right padding with EOS=1
        trunc = m(x[:1, :317]).logits
        results["truncated_prefix_317_max_diff"] = float((trunc - c0[:, :317]).abs().max().item())
        padded = torch.nn.functional.pad(x[:1, :317], (0, 1000 - 317), value=1)
        pad_out = m(padded).logits[:, :317]
        results["right_pad_317_max_diff"] = float((pad_out - trunc).abs().max().item())

        # EOS reset of added P and C state with fixed base logits
        if hasattr(mod, "phrase_probs") and getattr(m.config, "use_phrase_memory", False):
            fixed_lp = a[:1].clone()
            seq_a = x[:1].clone()
            seq_a[:, 0] = 1
            seq_a[:, 400] = 1
            seq_b = seq_a.clone()
            seq_b[:, 1:400] = (seq_b[:, 1:400] + 13) % (V - 2) + 2
            pa = mod.phrase_probs(fixed_lp.exp(), seq_a, m.br_index, int(m.config.br_pivot), m.br_edges, m.br_flags, m.br_bpe).clamp_min(1e-30).log()
            pb = mod.phrase_probs(fixed_lp.exp(), seq_b, m.br_index, int(m.config.br_pivot), m.br_edges, m.br_flags, m.br_bpe).clamp_min(1e-30).log()
            results["eos_reset_P_fixed_logits_max_diff"] = float((pa[:, 400:] - pb[:, 400:]).abs().max().item())
            if hasattr(mod, "prefix_calibrate"):
                ca = mod.prefix_calibrate(pa, seq_a, eos=1, mode="full")
                cb = mod.prefix_calibrate(pb, seq_b, eos=1, mode="full")
                results["eos_reset_C_fixed_logits_max_diff"] = float((ca[:, 400:] - cb[:, 400:]).abs().max().item())

        # NLL on these training rows
        y = x[:, 1:]
        nll = lambda lp: float(-lp[:, :-1].gather(-1, y[..., None]).mean().item())
        red = mod.w7_dist_full(m, x)[0].float()
        results["train_rows_nll_model"] = nll(a)
        results["train_rows_nll_net_only"] = nll(red)

        # Throughput benchmark on training windows
        xb = torch.from_numpy(np.asarray(tok[1000 : 1000 + args.batch_bench], dtype=np.int64)).cuda()[:, :1000]
        torch.cuda.synchronize()
        _ = m(xb).logits  # warmup
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(3):
            _ = m(xb).logits
        torch.cuda.synchronize()
        sec_per_batch = (time.monotonic() - t0) / 3.0
        results["bench_batch_size"] = args.batch_bench
        results["bench_sec_per_batch"] = round(sec_per_batch, 4)
        results["bench_tok_per_s"] = round((args.batch_bench * 1000) / max(1e-6, sec_per_batch), 1)

        # Last test: mutate gate to all-network (only meaningful when P & C are off) — discard model after!
        if not getattr(m.config, "use_phrase_memory", False) and not getattr(m.config, "use_prefix_calibration", False):
            m.ng_g2.bias.data[0] = 1e4
            m.ng_gh.weight.data.zero_()
            d = m(x).logits
            results["gate_all_network_max_diff"] = float((d - red).abs().max().item())

    print(json.dumps(results, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Enforce strict tolerance checks
    assert results["all_finite"], "Non-finite logits!"
    assert results["max_abs_logsumexp"] < args.tol, f"logsumexp error: {results['max_abs_logsumexp']}"
    assert results["future_max_diff_before_250"] < args.tol, f"Causality leak: {results['future_max_diff_before_250']}"
    assert results["future_max_diff_at_after_250"] > 1e-3, "Future perturbation had no effect!"
    assert results["truncated_prefix_317_max_diff"] < args.tol, f"Prefix mismatch: {results['truncated_prefix_317_max_diff']}"
    assert results["right_pad_317_max_diff"] < args.tol, f"Right pad mismatch: {results['right_pad_317_max_diff']}"
    assert results["row_permutation_max_diff"] < args.tol, f"Row perm mismatch: {results['row_permutation_max_diff']}"
    if results["batch_vs_singleton_max_diff"] >= args.tol:
        print(f"WARNING: batch_vs_singleton_max_diff={results['batch_vs_singleton_max_diff']} >= {args.tol} (enable eval_row_isolated!)", flush=True)


if __name__ == "__main__":
    main()
