"""Zero-contamination GPU parity check + iso-FLOP pilot comparing fusion candidates on H200.

Evaluates strictly on prefix training NLL and disjoint shard-3 stratified validation proxy (never loads evals/bpb_heldout).
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .audit import T, audit_config
from .data_utils import compute_row_weights, eval_val_proxy, load_minigolfo_shard0, load_shard3_val_proxy
from .kernels_dpc_kan_picaro import torch_trigram_read, trigram_read
from .modeling_dpc_kan_picaro import DPCKanPicaroConfig, DPCKanPicaroForCausalLM, DPCNetV3Mixer
from .optim_dpc_kan_picaro import FusedOptim
from .recipes import PILOT_RECIPES, get_recipe
from .train import collect_diagnostics

OUT = Path("resultados/dpc_kan_picaro/pilot")


def verify_gpu_triton_parity():
    """Verify Triton kernels at d=640 match exact PyTorch references in forward & backward."""
    print("Running GPU Triton vs Torch parity checks at d=640...", flush=True)
    torch.manual_seed(7)
    device = "cuda"
    # 1) Intra-doc ROSA TrigramLookupFn parity (forward + backward)
    b, t, d = 2, 128, 640
    vocab_vecs = torch.randn(16, d, device=device, dtype=torch.bfloat16)
    tok_ids = torch.randint(0, 8, (b, t), device=device)
    tok_ids[:, 40] = 1  # <eos> boundary
    tok_ids[:, 85] = 1  # <eos> boundary
    # Force repeated trigrams across and within docs
    tok_ids[:, 10:14] = torch.tensor([2, 3, 4, 5], device=device)
    tok_ids[:, 25:28] = torch.tensor([2, 3, 4], device=device)  # same doc hit!
    tok_ids[:, 50:53] = torch.tensor([2, 3, 4], device=device)  # cross doc -> MUST NOT hit!
    doc = (tok_ids == 1).cumsum(-1)

    x1 = vocab_vecs[tok_ids].detach().clone().requires_grad_(True)
    g1 = (torch.randn(b, t, device=device) * 0.3).requires_grad_(True)
    y_triton = trigram_read(x1, g1, doc, window=1000, use_triton=True)
    grad_out = torch.randn_like(y_triton)
    y_triton.backward(grad_out)

    x2 = vocab_vecs[tok_ids].detach().clone().requires_grad_(True)
    g2 = g1.detach().clone().requires_grad_(True)
    y_torch = torch_trigram_read(x2, g2, doc, window=1000)
    y_torch.backward(grad_out)

    fwd_err = (y_triton - y_torch).abs().max().item()
    dx_err = (x1.grad.float() - x2.grad.float()).abs().max().item()
    dg_err = (g1.grad.float() - g2.grad.float()).abs().max().item()
    print(f"  ROSA Trigram parity: fwd={fwd_err:.2e}, dx={dx_err:.2e}, dg={dg_err:.2e}", flush=True)
    assert fwd_err < 1e-4 and dx_err < 2e-2 and dg_err < 1e-3, f"ROSA parity failed: {fwd_err}, {dx_err}, {dg_err}"
    # Verify cross-doc position 52 produced exact zero!
    assert y_triton[:, 52].abs().max().item() == 0.0, "Cross-doc ROSA leakage!"
    assert y_triton[:, 27].abs().max().item() > 0.0, "Within-doc ROSA miss!"

    # 2) DPCNetV3Mixer at d=640 forward+backward finite & right-padding invariance
    cfg = DPCKanPicaroConfig(
        vocab_size=256,
        hidden_size=640,
        num_hidden_layers=2,
        intermediate_size=1280,
        head_dim=64,
        num_kv_heads=5,
        dpc_layers=(0,),
        trigram_layers=(0,),
        dual_pair_p1=251,
        dual_pair_p2=241,
        max_position_embeddings=256,
    )
    net = DPCKanPicaroForCausalLM(cfg).to(device).eval()
    ids_short = torch.randint(2, 256, (2, 95), device=device)
    ids_short[:, 30] = 1
    with torch.no_grad():
        # Unpadded (bypass pad by passing T=128 slice vs T=95 padded)
        ids_128 = torch.cat([ids_short, torch.ones((2, 33), device=device, dtype=torch.long)], dim=1)
        out_95 = net(ids_short).logits
        out_128 = net(ids_128).logits[:, :95]
        pad_err = (out_95 - out_128).abs().max().item()
        print(f"  Right-padding eval invariance (T=95 vs T=128): max_diff={pad_err:.2e}", flush=True)
        assert pad_err < 1e-4, f"Padding invariance failed: {pad_err}"

    # Verify full fwd+bwd in bf16
    net.train()
    ids_bf = torch.randint(0, 256, (2, 128), device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = net.objective(ids_bf[:, :-1], ids_bf[:, 1:])
    loss.backward()
    assert torch.isfinite(loss).item()
    for n, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all().item(), f"Non-finite grad in {n}"
    del net
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU Triton parity & bf16 smoke PASSED!", flush=True)


def run_candidate(
    name: str,
    toks: np.ndarray,
    lids: np.ndarray,
    is_wiki: np.ndarray,
    val_bundle: dict,
    pilot_steps: int,
    log_f,
) -> dict:
    cfg, hp = get_recipe(name)
    batch = hp["batch"]
    micro = hp["micro"]
    torch.manual_seed(hp["seed"])
    torch.cuda.manual_seed_all(hp["seed"])

    net = DPCKanPicaroForCausalLM(cfg).cuda().train()
    warmup = max(1, round(30 * (25.0 / batch)))
    ramp = max(1, round(1000 * (25.0 / batch)))
    opt = FusedOptim(
        net,
        batch=batch,
        lr_muon=hp["lr_muon"],
        lr_tokens=hp["lr_tokens"],
        lr_pairs=hp["lr_pairs"],
        lr_head=hp["lr_head"],
        lr_spline=hp["lr_spline"],
        lr_dpc_aux=hp["lr_dpc_aux"],
        lr_scalar=hp["lr_scalar"],
        wd_muon=hp["wd_muon"],
        wd_tokens=hp["wd_tokens"],
        wd_pairs=hp["wd_pairs"],
        wd_head=hp["wd_head"],
        ns_iters=hp["ns_iters"],
        normuon_power=hp["normuon_power"],
        warmup=warmup,
        ramp=ramp,
        decay_frac=hp["decay_frac"],
        decay_shape=hp["decay_shape"],
        floor=hp["floor"],
        cautious_wd=hp["cautious_wd"],
    )
    report = audit_config(cfg, batch=batch, ns_iters=hp["ns_iters"], net=net, opt=opt)
    assert report["under_limit"], f"{name} exceeds FLOP cap: {report['flops_reported']}"
    total_steps = report["steps"]

    row_weights = compute_row_weights(
        lids, is_wiki, lang_alpha=hp["lang_alpha"], byte_lang_beta=hp["byte_lang_beta"], wiki_boost=hp["wiki_boost"]
    )
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    params = list(net.state_dict().values())
    ema_vals = list(ema.values())
    net.compile_submodules()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = mark = time.monotonic()
    last = 0
    win_loss = 0.0
    win_unw = 0.0
    tail_unw = []
    tail_w = []

    for i in range(pilot_steps):
        step = i + 1
        s_idx, e_idx = i * batch, step * batch
        tok_np = np.asarray(toks[s_idx:e_idx], dtype=np.int64)
        rw_np = row_weights[s_idx:e_idx]
        if hp["lang_ramp_frac"] > 0.0:
            ramp_p = min(1.0, step / max(1.0, total_steps * hp["lang_ramp_frac"]))
            rw_np = (1.0 - ramp_p) + ramp_p * rw_np
            rw_np = (rw_np / max(1e-6, float(rw_np.mean()))).astype(np.float32)

        net.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_unw = 0.0
        for m0 in range(0, batch, micro):
            m1 = m0 + micro
            b_tok = torch.from_numpy(tok_np[m0:m1]).cuda(non_blocking=True)
            b_rw = torch.from_numpy(rw_np[m0:m1]).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, tok_nll = net.objective(b_tok[:, :-1], b_tok[:, 1:], row_weights=b_rw)
                scaled = loss * (micro / batch)
            scaled.backward()
            step_loss += float(scaled.detach().item())
            step_unw += float(tok_nll.mean().item()) * (micro / batch)

        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        lr = opt.step(i, total_steps)
        alpha = max(1.0 / step, hp["ema_rate"])
        torch._foreach_lerp_(ema_vals, params, alpha)

        win_loss += step_loss
        win_unw += step_unw
        if step > pilot_steps - 200:
            tail_w.append(step_loss)
            tail_unw.append(step_unw)

        if step in (1, 10, 50) or step % 200 == 0 or step == pilot_steps:
            torch.cuda.synchronize()
            now = time.monotonic()
            n_w = step - last
            rec = {
                "recipe": name,
                "step": step,
                "tokens": step * batch * T,
                "loss": round(win_loss / n_w, 5),
                "unw_nll": round(win_unw / n_w, 5),
                "grad": round(float(grad), 4),
                "lr": round(lr, 7),
                "tok_s": round(n_w * batch * T / max(1e-6, now - mark)),
                "sec": round(now - t0, 1),
                "peak_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 2),
            }
            print(json.dumps(rec), file=log_f, flush=True)
            print(rec, flush=True)
            win_loss = 0.0
            win_unw = 0.0
            mark, last = now, step

    elapsed = time.monotonic() - t0
    val_ema = eval_val_proxy(net, ema, val_bundle, device="cuda", batch_size=32)
    val_raw = eval_val_proxy(net, net.state_dict(), val_bundle, device="cuda", batch_size=32)
    diag = collect_diagnostics(net, torch.from_numpy(np.asarray(toks[:16, :-1], dtype=np.int64)))

    result = {
        "recipe": name,
        "params_total": report["params_total"],
        "flops_reported_full500m": report["flops_reported"],
        "full_steps": report["steps"],
        "full_tokens": report["tokens"],
        "pilot_steps": pilot_steps,
        "tail200_loss": round(float(np.mean(tail_w)), 5),
        "tail200_unw_nll": round(float(np.mean(tail_unw)), 5),
        "val_proxy_ema": val_ema,
        "val_proxy_raw": val_raw,
        "diagnostics": diag,
        "elapsed_s": round(elapsed, 2),
        "est_full_min": round(elapsed * (report["steps"] / pilot_steps) / 60.0, 1),
        "peak_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 2),
    }
    del net, opt, ema, params, ema_vals
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    verify_gpu_triton_parity()

    pilot_steps = int(os.environ.get("PILOT_STEPS", "1000"))
    recipes_env = os.environ.get("PILOT_RECIPES", "")
    recipes = tuple(r.strip() for r in recipes_env.split(",") if r.strip()) if recipes_env else PILOT_RECIPES

    toks, lids, is_wiki = load_minigolfo_shard0(Path("datos"))
    val_bundle = load_shard3_val_proxy(local_dir=Path("datos"))

    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with (OUT / "log.jsonl").open("w", encoding="utf-8", buffering=1) as log_f:
        for name in recipes:
            print(f"\n=== PILOT CANDIDATE: {name} ({pilot_steps} steps) ===", flush=True)
            res = run_candidate(name, toks, lids, is_wiki, val_bundle, pilot_steps, log_f)
            results.append(res)
            print("CANDIDATE RESULT:", json.dumps(res["val_proxy_ema"]), "tail_unw:", res["tail200_unw_nll"], "est_min:", res["est_full_min"], flush=True)
            (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Rank fused candidates (excluding pure anchor) by shard-3 proxy_bpb_exam
    print("\n=== PILOT SUMMARY ===", flush=True)
    for r in sorted(results, key=lambda x: x["val_proxy_ema"]["proxy_bpb_exam"]):
        print(
            f"{r['recipe']:20s} | val_ema={r['val_proxy_ema']['proxy_bpb_exam']:.5f} "
            f"| val_raw={r['val_proxy_raw']['proxy_bpb_exam']:.5f} "
            f"| tail_unw={r['tail200_unw_nll']:.5f} "
            f"| est_full={r['est_full_min']:.1f}m | vram={r['peak_gib']:.1f}G",
            flush=True,
        )


if __name__ == "__main__":
    main()
