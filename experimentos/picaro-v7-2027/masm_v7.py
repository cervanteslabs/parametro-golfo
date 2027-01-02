"""Manifold-Aware Subsystem Merging (`MASM`, Discovery #08) over frozen Picaro V6 trajectory
snapshots `{ck_100_ema, ck_100_raw, ck_075, ck_050}` with zero extra inference parameters/FLOPs.

Strictly compliant with sequential Epoch-2 continuation `[258400, 258912)` (512 once-seen rows inside
Chunk 4, evaluated with leave-chunk-out table `L4.pt` so zero self-hits occur):
  - Search slice:     [258400, 258656) (256 rows, metric-aligned 40/20/20/20 weighted BPB)
  - Disjoint gate:    [258656, 258912) (256 rows, strictly held out from search)
  - Forward budget:   <= 14 search evals + 2 gate evals = 4,096 fwd rows (~0.53 PF)

Also exports exact token frequency counts `n_v` over `[0, 500000)` for offline `MTS` tail shrinkage.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

V6_DIR = Path(__file__).resolve().parent
FRONTIER_DIR = Path(__file__).resolve().parent
for p in (V6_DIR, FRONTIER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from modeling_picaro_v6 import PicaroV6JointConfig, PicaroV6JointForCausalLM, _gpt2_unicode_to_bytes

SEQ_LEN = 1000
EOS_ID = 1
LANG_NAMES = ("es", "ca", "gl", "eu")
LANG_W = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}


def token_byte_lengths(tok_path: Path) -> np.ndarray:
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes()
    out = np.zeros(len(vocab), dtype=np.float32)
    for tok_s, tid in vocab.items():
        if tid <= 1:
            out[tid] = 0.0
        else:
            out[tid] = float(len(bytes(u2b[ch] for ch in tok_s)))
    return out


def classify_v6_key(k: str) -> str:
    if "lex_embs" in k or "engrams" in k:
        return "sparse_hash"
    if "clb_" in k or "unet_scales" in k or "readout_scales" in k or "backout_scale" in k:
        return "clb_resid"
    if ".w_up" in k or ".w_down" in k or "shared_ffn" in k or "shared_gate" in k or "router" in k or "spline_coeff" in k:
        return "moe_ffn"
    if "ng_g1" in k or "ng_g2" in k or "ng_gh" in k:
        return "ngram_gate"
    if (
        "head" in k
        or "mos_" in k
        or "morph_" in k
        or "ptr_" in k
        or "pointer" in k
        or "suf" in k
        or k.startswith("mix.")
        or "calib_" in k
        or "delta_readout" in k
    ):
        return "head_copy"
    return "attn_emb"


def manifold_merge_state_dicts(
    sds: list[dict[str, torch.Tensor]],
    group_weights: dict[str, list[float]],
    group_norm_restore: dict[str, float],
    base_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Per-subsystem norm-preserving merge over M snapshots (preserves router_bias & buffers from base_sd)."""
    out: dict[str, torch.Tensor] = {}
    for k, v0 in base_sd.items():
        if (not v0.is_floating_point()) or k.endswith("router_bias") or any(k not in sd for sd in sds):
            out[k] = v0.clone()
            continue
        grp = classify_v6_key(k)
        ws = group_weights[grp]
        rho = float(group_norm_restore.get(grp, 0.0))
        acc = None
        for w, sd in zip(ws, sds):
            if w > 0.0:
                term = float(w) * sd[k].float()
                acc = term if acc is None else (acc + term)
        assert acc is not None
        if rho > 0.0 and v0.ndim >= 2:
            if v0.ndim == 3:
                tgt = None
                for w, sd in zip(ws, sds):
                    if w > 0.0:
                        t = float(w) * sd[k].float().flatten(1).norm(dim=1, keepdim=True)
                        tgt = t if tgt is None else (tgt + t)
                cur = acc.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
                acc = acc * ((tgt / cur) ** rho).view(-1, 1, 1)
            else:
                tgt = sum(float(w) * sd[k].float().norm() for w, sd in zip(ws, sds) if w > 0.0)
                cur = acc.norm().clamp_min(1e-8)
                acc = acc * ((tgt / cur) ** rho)
        out[k] = acc.to(v0.dtype)
    return out


@torch.no_grad()
def eval_slice_bpb(
    net: PicaroV6JointForCausalLM,
    tok_rows: np.ndarray,
    lang_ids: np.ndarray,
    tok_bytes: torch.Tensor,
    batch_size: int = 16,
    device: str = "cuda",
) -> dict:
    """Exact metric-aligned FP32 weighted BPB on a slice with L4 table loaded in `net`."""
    net.eval()
    nll_sum = [0.0, 0.0, 0.0, 0.0]
    byte_sum = [0.0, 0.0, 0.0, 0.0]
    n = tok_rows.shape[0]
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        blk = torch.from_numpy(tok_rows[i0:i1].astype(np.int64)).to(device)
        ids, y = blk[:, :-1], blk[:, 1:]
        lp = net(ids).logits.float()
        tok_nll = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # [B, T]
        valid = y != EOS_ID
        yb = tok_bytes[y] * valid.float()
        row_nll = (tok_nll * valid.float()).sum(dim=-1).cpu().numpy()
        row_b = yb.sum(dim=-1).cpu().numpy()
        for k, lid in enumerate(lang_ids[i0:i1]):
            li = int(lid)
            nll_sum[li] += float(row_nll[k])
            byte_sum[li] += float(row_b[k])

    per_lang = {}
    for li, ln in enumerate(LANG_NAMES):
        per_lang[ln] = nll_sum[li] / (math.log(2.0) * max(1.0, byte_sum[li]))
    weighted = sum(LANG_W[ln] * per_lang[ln] for ln in LANG_NAMES)
    return {"weighted_bpb": weighted, **per_lang}


def build_candidate_configs() -> list[tuple[str, dict[str, list[float]], dict[str, float]]]:
    """Principled low-DoF candidates over [ck_100_ema, ck_100_raw, ck_075, ck_050]."""
    def uniform(w, rho=0.0):
        gw = {g: list(w) for g in ("sparse_hash", "clb_resid", "moe_ffn", "ngram_gate", "head_copy", "attn_emb")}
        gr = {"moe_ffn": rho, "attn_emb": rho, "head_copy": 0.5 * rho}
        return gw, gr

    cands = []
    # 0) Exact Picaro V6 baseline: 0.8 * blend50(ema,raw) + 0.2 * ck_075, Euclidean
    cands.append(("base_80_20_euclid", *uniform([0.40, 0.40, 0.20, 0.00], rho=0.0)))
    # 1) Exact 80/20 with Frobenius norm restoration rho=1.0
    cands.append(("base_80_20_norm10", *uniform([0.40, 0.40, 0.20, 0.00], rho=1.0)))
    # 2) Exact 80/20 with partial norm restoration rho=0.5
    cands.append(("base_80_20_norm05", *uniform([0.40, 0.40, 0.20, 0.00], rho=0.5)))
    # 3) Pure EMA + ck_075 (0.80/0.20) + norm
    cands.append(("ema80_075_20_norm", *uniform([0.80, 0.00, 0.20, 0.00], rho=1.0)))
    # 4) EMA-heavy 0.60/0.20/0.20 + norm
    cands.append(("ema60_raw20_075_20_norm", *uniform([0.60, 0.20, 0.20, 0.00], rho=1.0)))
    # 5) Stronger ck_075 + ck_050 globally (0.35/0.30/0.28/0.07) + norm
    cands.append(("global_deeper_traj_norm", *uniform([0.35, 0.30, 0.28, 0.07], rho=1.0)))
    # 6) Subsystem split A: damp sparse_hash heavily toward ck_075/050, keep attn/moe/head/ng sharp
    cands.append((
        "subsys_hash_damp_A",
        {
            "sparse_hash": [0.30, 0.15, 0.40, 0.15],
            "clb_resid":   [0.45, 0.35, 0.20, 0.00],
            "moe_ffn":     [0.45, 0.35, 0.20, 0.00],
            "ngram_gate":  [0.50, 0.35, 0.15, 0.00],
            "head_copy":   [0.45, 0.35, 0.20, 0.00],
            "attn_emb":    [0.45, 0.35, 0.20, 0.00],
        },
        {"moe_ffn": 1.0, "attn_emb": 1.0, "head_copy": 0.5},
    ))
    # 7) Subsystem split B: damp sparse_hash & head_copy, keep moe/attn/clb late + norm
    cands.append((
        "subsys_hash_head_damp_B",
        {
            "sparse_hash": [0.25, 0.10, 0.45, 0.20],
            "clb_resid":   [0.55, 0.30, 0.15, 0.00],
            "moe_ffn":     [0.50, 0.30, 0.20, 0.00],
            "ngram_gate":  [0.55, 0.30, 0.15, 0.00],
            "head_copy":   [0.40, 0.25, 0.30, 0.05],
            "attn_emb":    [0.50, 0.30, 0.20, 0.00],
        },
        {"moe_ffn": 1.0, "attn_emb": 1.0, "head_copy": 0.5},
    ))
    # 8) Subsystem split C: EMA-heavy late backbone + heavy hash damping + norm
    cands.append((
        "subsys_ema_heavy_hash_damp_C",
        {
            "sparse_hash": [0.35, 0.05, 0.45, 0.15],
            "clb_resid":   [0.65, 0.20, 0.15, 0.00],
            "moe_ffn":     [0.65, 0.15, 0.20, 0.00],
            "ngram_gate":  [0.70, 0.15, 0.15, 0.00],
            "head_copy":   [0.60, 0.15, 0.25, 0.00],
            "attn_emb":    [0.65, 0.15, 0.20, 0.00],
        },
        {"moe_ffn": 1.0, "attn_emb": 1.0, "head_copy": 0.5},
    ))
    # 9) Subsystem split D: softer ck_075 (0.28) on MoE/Attn + heavy hash damping + norm
    cands.append((
        "subsys_soft_moe_hash_damp_D",
        {
            "sparse_hash": [0.25, 0.15, 0.42, 0.18],
            "clb_resid":   [0.50, 0.25, 0.25, 0.00],
            "moe_ffn":     [0.42, 0.25, 0.28, 0.05],
            "ngram_gate":  [0.50, 0.35, 0.15, 0.00],
            "head_copy":   [0.45, 0.25, 0.25, 0.05],
            "attn_emb":    [0.45, 0.25, 0.25, 0.05],
        },
        {"moe_ffn": 1.0, "attn_emb": 1.0, "head_copy": 0.5},
    ))
    # 10) Pure raw + ck_075 check (diagnostic)
    cands.append(("raw75_075_25_norm", *uniform([0.00, 0.75, 0.25, 0.00], rho=1.0)))
    return cands


def run_masm_search(
    v6_run_dir: Path,
    tables_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    device: str = "cuda",
) -> dict:
    from utf8_dfa import build_utf8_dfa_tables

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    tok_bytes = torch.from_numpy(token_byte_lengths(tok_path)).to(device)

    n_rows = (cache_dir / "shard_0_tokens.uint16").stat().st_size // (2 * (SEQ_LEN + 1))
    tok_mm = np.memmap(cache_dir / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(n_rows, SEQ_LEN + 1))
    lang_mm = np.memmap(cache_dir / "shard_0_lang.int8", dtype=np.int8, mode="r", shape=(n_rows,))

    # Strictly sequential Epoch-2 continuation inside Chunk 4 (zero self-hits in L4!)
    search_rows = np.asarray(tok_mm[258_400:258_656])
    search_langs = np.asarray(lang_mm[258_400:258_656])
    gate_rows = np.asarray(tok_mm[258_656:258_912])
    gate_langs = np.asarray(lang_mm[258_656:258_912])

    # Also compute exact corpus token counts n_v over [0, 500,000) for offline MTS (0 FLOPs)
    cnt_path = out_dir / "token_counts_500k.npy"
    if not cnt_path.is_file():
        counts = np.zeros(16384, dtype=np.int64)
        for r0 in range(0, 500_000, 50_000):
            blk = np.asarray(tok_mm[r0 : min(500_000, r0 + 50_000)], dtype=np.int64)
            counts += np.bincount(blk[:, 1:].ravel(), minlength=16384)
        np.save(cnt_path, counts)
        print(f"[masm] saved exact 500k token counts (total={int(counts.sum()):,})", flush=True)

    # Load 4 trajectory snapshots on CPU
    snap_names = ["ck_100_ema", "ck_100_raw", "ck_075", "ck_050"]
    for sn in snap_names:
        assert (v6_run_dir / sn / "model.safetensors").is_file(), f"Missing {v6_run_dir / sn}"
    sds = [load_file(str(v6_run_dir / sn / "model.safetensors")) for sn in snap_names]
    base_sd = load_file(str(v6_run_dir / "ck_100" / "model.safetensors"))

    # Log subsystem parameter counts
    grp_counts: dict[str, int] = {}
    for k, v in base_sd.items():
        if v.is_floating_point() and not k.endswith("router_bias"):
            g = classify_v6_key(k)
            grp_counts[g] = grp_counts.get(g, 0) + v.numel()
    print(f"[masm] subsystem param counts: {json.dumps(grp_counts)}", flush=True)

    # Prepare one model instance with L4 + UTF-8 DFA attached for exact joint eval
    l4_tabs = torch.load(tables_dir / "L4.pt", map_location="cpu", weights_only=True)
    l4_info = json.loads((tables_dir / "L4.json").read_text(encoding="utf-8"))
    dfa_info = build_utf8_dfa_tables(tok_path)

    cfg_dict = json.loads((v6_run_dir / "ck_100" / "config.json").read_text(encoding="utf-8"))
    cfg_dict["ngram_sizes"] = l4_info["sizes"]
    cfg_dict["use_utf8_dfa"] = True
    cfg_dict["dfa_num_states"] = int(dfa_info["next_state"].shape[0])
    cfg_dict["dfa_unknown_idx"] = int(dfa_info["unknown_idx"])
    cfg = PicaroV6JointConfig(**{k: v for k, v in cfg_dict.items() if k not in ("auto_map", "architectures", "transformers_version")})
    net = PicaroV6JointForCausalLM(cfg).to(device).eval()
    for k, v in l4_tabs.items():
        net.get_buffer(k).copy_(v.to(device))
    net.get_buffer("dfa_next").copy_(torch.from_numpy(dfa_info["next_state"]).to(device=device, dtype=torch.int16))
    net.get_buffer("dfa_allowed").copy_(torch.from_numpy(dfa_info["allowed"]).to(device=device, dtype=torch.bool))

    cands = build_candidate_configs()
    results = []
    best_name, best_gw, best_gr, best_bpb = None, None, None, 1e9
    fwd_rows_used = 0

    for name, gw, gr in cands:
        msd = manifold_merge_state_dicts(sds, gw, gr, base_sd)
        net.load_state_dict(msd, strict=False)
        res = eval_slice_bpb(net, search_rows, search_langs, tok_bytes, batch_size=16, device=device)
        fwd_rows_used += int(search_rows.shape[0])
        rec = {"name": name, "search": res, "gw": gw, "gr": gr}
        results.append(rec)
        print(
            f"[masm:search] {name:30s} -> wBPB={res['weighted_bpb']:.6f} "
            f"(ES={res['es']:.5f} CA={res['ca']:.5f} GL={res['gl']:.5f} EU={res['eu']:.5f})",
            flush=True,
        )
        if res["weighted_bpb"] < best_bpb:
            best_bpb = res["weighted_bpb"]
            best_name, best_gw, best_gr = name, gw, gr

    # 3 targeted local coordinate refinements around best_gw / best_gr
    refine_cands = []
    # Ref A: toggle norm_restore strength (0.0 vs 0.5 vs 1.0)
    cur_rho = best_gr.get("moe_ffn", 0.0)
    alt_rho = 0.5 if cur_rho >= 0.9 else 1.0
    refine_cands.append((
        f"ref_rho_{alt_rho:.1f}",
        {k: list(v) for k, v in best_gw.items()},
        {"moe_ffn": alt_rho, "attn_emb": alt_rho, "head_copy": 0.5 * alt_rho},
    ))
    # Ref B: slightly stronger sparse_hash damping (+0.10 to ck_075/050)
    gw_b = {k: list(v) for k, v in best_gw.items()}
    sh = gw_b["sparse_hash"]
    take = min(0.10, sh[0] + sh[1])
    if sh[0] + sh[1] > 1e-6:
        r0 = sh[0] / (sh[0] + sh[1])
        gw_b["sparse_hash"] = [max(0.0, sh[0] - take * r0), max(0.0, sh[1] - take * (1 - r0)), sh[2] + 0.7 * take, sh[3] + 0.3 * take]
    refine_cands.append(("ref_more_hash_damp", gw_b, dict(best_gr)))
    # Ref C: pure EMA on clb/ngram/attn with best sparse_hash
    gw_c = {k: list(v) for k, v in best_gw.items()}
    for g in ("clb_resid", "ngram_gate", "attn_emb", "moe_ffn"):
        w = gw_c[g]
        gw_c[g] = [w[0] + 0.5 * w[1], 0.5 * w[1], w[2], w[3]]
    refine_cands.append(("ref_more_ema", gw_c, dict(best_gr)))

    for name, gw, gr in refine_cands:
        msd = manifold_merge_state_dicts(sds, gw, gr, base_sd)
        net.load_state_dict(msd, strict=False)
        res = eval_slice_bpb(net, search_rows, search_langs, tok_bytes, batch_size=16, device=device)
        fwd_rows_used += int(search_rows.shape[0])
        results.append({"name": name, "search": res, "gw": gw, "gr": gr})
        print(
            f"[masm:refine] {name:30s} -> wBPB={res['weighted_bpb']:.6f} "
            f"(ES={res['es']:.5f} CA={res['ca']:.5f} GL={res['gl']:.5f} EU={res['eu']:.5f})",
            flush=True,
        )
        if res["weighted_bpb"] < best_bpb:
            best_bpb = res["weighted_bpb"]
            best_name, best_gw, best_gr = name, gw, gr

    # Disjoint held-out gate on [258656, 258912): baseline vs winner
    base_rec = results[0]
    msd_base = manifold_merge_state_dicts(sds, base_rec["gw"], base_rec["gr"], base_sd)
    net.load_state_dict(msd_base, strict=False)
    gate_base = eval_slice_bpb(net, gate_rows, gate_langs, tok_bytes, batch_size=16, device=device)
    fwd_rows_used += int(gate_rows.shape[0])

    if best_name != base_rec["name"]:
        msd_best = manifold_merge_state_dicts(sds, best_gw, best_gr, base_sd)
        net.load_state_dict(msd_best, strict=False)
        gate_best = eval_slice_bpb(net, gate_rows, gate_langs, tok_bytes, batch_size=16, device=device)
        fwd_rows_used += int(gate_rows.shape[0])
    else:
        msd_best = msd_base
        gate_best = gate_base

    langs_improved = sum(1 for ln in LANG_NAMES if gate_best[ln] < gate_base[ln])
    delta_gate_mbpb = (gate_best["weighted_bpb"] - gate_base["weighted_bpb"]) * 1000.0
    accepted = (gate_best["weighted_bpb"] < gate_base["weighted_bpb"] - 0.00005) and (langs_improved >= 3)
    chosen_name = best_name if accepted else base_rec["name"]
    chosen_sd = msd_best if accepted else msd_base
    chosen_gw = best_gw if accepted else base_rec["gw"]
    chosen_gr = best_gr if accepted else base_rec["gr"]

    print(
        f"[masm:GATE] base={gate_base['weighted_bpb']:.6f} vs best({best_name})={gate_best['weighted_bpb']:.6f} "
        f"(delta={delta_gate_mbpb:+.3f} mBPB, langs_improved={langs_improved}/4) -> ACCEPTED={accepted} -> chosen={chosen_name}",
        flush=True,
    )

    # Export clean merged ck_100_masm (without L4/DFA buffers so tables can be swapped cleanly)
    ck_out = out_dir / "ck_100_masm"
    if ck_out.exists():
        shutil.rmtree(ck_out)
    ck_out.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "modeling_picaro_v6.py", "tokenizer.json", "tokenizer_config.json"):
        src_f = v6_run_dir / "ck_100" / fn
        if src_f.is_file():
            shutil.copyfile(src_f, ck_out / fn)
    save_file(chosen_sd, str(ck_out / "model.safetensors"), metadata={"format": "pt"})

    # Exact FLOP estimate for forward-only MASM search: 2 * N_act * fwd_rows * 1000
    n_act = 65_316_758
    masm_flops = int(2 * n_act * fwd_rows_used * SEQ_LEN)

    report = {
        "chosen_name": chosen_name,
        "accepted_over_base8020": accepted,
        "best_search_name": best_name,
        "gate_base": gate_base,
        "gate_best": gate_best,
        "delta_gate_mbpb": round(delta_gate_mbpb, 4),
        "langs_improved": langs_improved,
        "chosen_gw": chosen_gw,
        "chosen_gr": chosen_gr,
        "fwd_rows_used": fwd_rows_used,
        "masm_flops": masm_flops,
        "masm_pf": round(masm_flops / 1e15, 4),
        "sec": round(time.monotonic() - t0, 1),
        "all_search": [{k: v for k, v in r.items() if k in ("name", "search")} for r in results],
    }
    (out_dir / "masm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("MASM_DONE:", json.dumps({k: v for k, v in report.items() if k != "all_search"}), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-run", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run_masm_search(args.v6_run, args.tables, args.cache, args.out)


if __name__ == "__main__":
    main()
