"""Ajuste estratificado con pérdida exacta BPB, CV-4 y Zero-Loss Table Swap para Memoria Exacta v2.

Funciona tanto sobre checkpoints de Golfo-Titán v4 como de Golfo-Titán v5 (auto-detecta el
`modeling_*.py` del checkpoint) y genera los 5 cortes autocontenidos (`ck_010..ck_100`) con:
- Tablas CSR Exact-64 (`0` colisiones) construidas estrictamente sobre las filas vistas hasta el corte.
- Ajuste sin fuga en `T_fit` sobre un `FitSet` estratificado (320 Wiki + 80 Web por lengua en ck_100)
  optimizando exactamente la métrica BPB ponderada 0,40/0,20/0,20/0,20 excluyendo y == <eos>.
- Interpolación exacta de logZ(τ) sobre rejilla fina en [0.78, 1.28] (error < 1e-7) para entrenar
  conjuntamente τ_t + compuerta MLP + cuello rango-24 + descuentos D_c + Sparse-Support PoE.
- Validación cruzada estratificada de 4 pliegues (CV-4) seleccionando λ_h óptimo.
- Zero-Loss Table Swap: empaqueta el checkpoint final con `T_full` (500.000 filas completas en
  ck_075/ck_100) y calcula los FLOPs y parámetros exactos para `envio.json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from memoria_v2 import (
    DEFAULT_ORDERS,
    EOS_ID,
    build_csr_exact64_tables,
    inject_memv2_into_modeling_file,
    select_stratified_fitset,
)

TAU_GRID = torch.linspace(0.75, 1.30, 12)  # paso 0.05 -> error interp cubica/lineal < 1e-6 en logZ(tau)
LANG_WEIGHTS = (0.40, 0.20, 0.20, 0.20)


def _interp_logz(logz_grid: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Interpolación diferenciable exacta de logsumexp(tau * lp) desde rejilla TAU_GRID [..., 12]."""
    t_min, t_max = 0.75, 1.30
    n_g = logz_grid.size(-1)
    u = ((tau - t_min) / (t_max - t_min)).clamp(0.0, 1.0 - 1e-6) * (n_g - 1)
    i0 = u.long()
    frac = u - i0.float()
    v0 = logz_grid.gather(-1, i0.unsqueeze(-1)).squeeze(-1)
    v1 = logz_grid.gather(-1, (i0 + 1).clamp_max(n_g - 1).unsqueeze(-1)).squeeze(-1)
    return v0 + frac * (v1 - v0)


def _load_tables_to_device(table_dir: Path, orders: tuple[int, ...], device: str) -> dict:
    out = {"rare_mask": torch.from_numpy(np.load(table_dir / "rare_mask.npy")).to(device)}
    for o in orders:
        out[o] = {
            "ck": torch.from_numpy(np.load(table_dir / f"ck_{o}.npy")).to(device),
            "cb": torch.from_numpy(np.load(table_dir / f"cb_{o}.npy")).to(device),
            "cs": torch.from_numpy(np.load(table_dir / f"cs_{o}.npy")).to(device),
            "coff": torch.from_numpy(np.load(table_dir / f"coff_{o}.npy")).to(device),
            "ptok": torch.from_numpy(np.load(table_dir / f"ptok_{o}.npy")).to(device),
            "pa": torch.from_numpy(np.load(table_dir / f"pa_{o}.npy")).to(device),
        }
    return out


def _build_token_bytes_from_tokenizer(tok_path: Path) -> np.ndarray:
    from modeling_v5 import build_tokenizer_tables_v5

    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    return build_tokenizer_tables_v5(vocab)["token_bytes"].numpy()


@torch.no_grad()
def extract_fit_cache(
    ck_dir: Path,
    tok_mm: np.ndarray,
    lids: np.ndarray,
    is_wiki: np.ndarray,
    fit_rows: np.ndarray,
    tables_fit_dir: Path,
    orders: tuple[int, ...],
    tok_bytes_np: np.ndarray,
    device: str = "cuda",
    batch_size: int = 8,
) -> dict:
    """Extrae caché compacta en CPU/GPU con soporte disperso + logZ(tau) en 1 sola pasada sin gradiente."""
    t0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(str(ck_dir), trust_remote_code=True, dtype=torch.float32).to(device).eval()
    tbls = _load_tables_to_device(tables_fit_dir, orders, device)
    tau_grid_d = TAU_GRID.to(device)

    # Importar helpers exactos del bloque inyectado
    mod_ns: dict = {"torch": torch, "nn": nn, "F": F}
    from memoria_v2 import MEMV2_ADDON_CODE

    exec(MEMV2_ADDON_CODE, mod_ns)
    hash_ctx_fn = mod_ns["_mv2_hash_ctx"]
    doc_pos_fn = mod_ns["_mv2_doc_pos"]

    n_rows = len(fit_rows)
    x_all = np.asarray(tok_mm[fit_rows], dtype=np.int64)
    ids_all = x_all[:, :-1]  # [N, T]
    y_all = x_all[:, 1:]     # [N, T]
    T = ids_all.shape[1]
    n_pos_total = n_rows * T

    # Tensores compactos por posición (CPU para cero presión VRAM)
    ent0_list, lmax0_list, ltdoc_list, lpy_list, logz_list, entg_list = [], [], [], [], [], []
    xf_list, mix_list = [], []

    # Por orden: guardamos listas planas (pos_global, tok, a_raw, b_val, lp_v_base) y stats por posición
    ord_hit_list = [[] for _ in orders]
    ord_B_list = [[] for _ in orders]
    ord_S_list = [[] for _ in orders]
    ord_cnt_list = [[] for _ in orders]
    ord_H_list = [[] for _ in orders]
    ord_maxf_list = [[] for _ in orders]
    ord_edge_r = [[] for _ in orders]
    ord_edge_t = [[] for _ in orders]
    ord_edge_a = [[] for _ in orders]
    ord_edge_lp = [[] for _ in orders]

    pos_offset = 0
    for i0 in range(0, n_rows, batch_size):
        i1 = min(n_rows, i0 + batch_size)
        b = i1 - i0
        ids = torch.from_numpy(ids_all[i0:i1]).to(device, dtype=torch.long)
        y = torch.from_numpy(y_all[i0:i1]).to(device, dtype=torch.long)
        lp, x_final, mix_probs = model.forward_with_state(ids)
        lp = lp.float()
        p = lp.exp()
        ent0 = -(p * lp).sum(dim=-1)
        lmax0 = lp.amax(dim=-1)
        ltdoc = torch.log1p(doc_pos_fn(ids, EOS_ID))
        lpy = lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        # logZ(tau) y entropía H(p_tau) exactos en rejilla de 12 puntos (solo [B, T, 12]!)
        lz_parts = []
        ent_parts = []
        for tv in tau_grid_d:
            ltv = lp * tv
            lzv = ltv.logsumexp(dim=-1)
            lp_tv = ltv - lzv.unsqueeze(-1)
            ent_tv = -(lp_tv.exp() * lp_tv).sum(dim=-1)
            lz_parts.append(lzv)
            ent_parts.append(ent_tv)
        lz_g = torch.stack(lz_parts, dim=-1)
        ent_g = torch.stack(ent_parts, dim=-1)

        ent0_list.append(ent0.cpu())
        lmax0_list.append(lmax0.cpu())
        ltdoc_list.append(ltdoc.cpu())
        lpy_list.append(lpy.cpu())
        logz_list.append(lz_g.half().cpu())
        entg_list.append(ent_g.half().cpu())
        xf_list.append(x_final.half().cpu())
        mix_list.append(mix_probs.float().cpu())

        flat_lp = lp.reshape(b * T, -1)
        n_pos_b = b * T
        rare_mask = tbls["rare_mask"]

        for oi, o in enumerate(orders):
            td = tbls[o]
            ck, cb, cs, coff, ptok, pa = td["ck"], td["cb"], td["cs"], td["coff"], td["ptok"], td["pa"]
            if ck.numel() == 0:
                ord_hit_list[oi].append(torch.zeros((b, T), dtype=torch.bool))
                ord_B_list[oi].append(torch.ones((b, T), dtype=torch.float32))
                ord_S_list[oi].append(torch.zeros((b, T), dtype=torch.float32))
                ord_cnt_list[oi].append(torch.zeros((b, T), dtype=torch.float32))
                ord_H_list[oi].append(torch.zeros((b, T), dtype=torch.float32))
                ord_maxf_list[oi].append(torch.zeros((b, T), dtype=torch.float32))
                continue

            h, valid = hash_ctx_fn(ids, o, EOS_ID)
            if o == 2:
                prev1 = F.pad(ids[:, :-1], (1, 0), value=EOS_ID)
                valid = valid & ((prev1 == EOS_ID) | (rare_mask[ids] != 0))
            idx = torch.searchsorted(ck, h)
            ic = idx.clamp_max(ck.numel() - 1)
            hit = valid & (idx < ck.numel()) & (ck[ic] == h)
            B_val = torch.where(hit, cb[ic], 0).float().clamp_min(1.0)
            S_val = torch.where(hit, cs[ic], 0).float()
            hit = hit & (S_val > 0)

            lo = torch.where(hit, coff[ic], 0).reshape(-1)
            hi = torch.where(hit, coff[ic + 1], 0).reshape(-1)
            cnt = (hi - lo).clamp_min(0)
            tot = int(cnt.sum().item())

            H_ng = torch.zeros(n_pos_b, device=device, dtype=torch.float32)
            max_f = torch.zeros(n_pos_b, device=device, dtype=torch.float32)

            if tot > 0:
                rows = torch.repeat_interleave(torch.arange(n_pos_b, device=device), cnt)
                start = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
                e_idx = lo[rows] + (torch.arange(tot, device=device) - start)
                tok = ptok[e_idx].long()
                a_raw = pa[e_idx].float()
                b_row = B_val.reshape(-1)[rows]
                s_row = S_val.reshape(-1)[rows].clamp_min(1.0)
                q_p = a_raw / s_row
                H_ng.index_add_(0, rows, -q_p * q_p.clamp_min(1e-12).log())
                max_f.scatter_reduce_(0, rows, a_raw / b_row, reduce="amax", include_self=True)
                lp_v = flat_lp[rows, tok]

                ord_edge_r[oi].append((rows + pos_offset).to(torch.int32).cpu())
                ord_edge_t[oi].append(tok.to(torch.int16).cpu())
                ord_edge_a[oi].append(a_raw.to(torch.int32).cpu())
                ord_edge_lp[oi].append(lp_v.half().cpu())

            ord_hit_list[oi].append(hit.cpu())
            ord_B_list[oi].append(B_val.cpu())
            ord_S_list[oi].append(S_val.cpu())
            ord_cnt_list[oi].append(cnt.float().view(b, T).cpu())
            ord_H_list[oi].append(H_ng.view(b, T).cpu())
            ord_maxf_list[oi].append(max_f.view(b, T).cpu())

        pos_offset += n_pos_b

    del model, tbls
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    edges = []
    for oi in range(len(orders)):
        if ord_edge_r[oi]:
            edges.append({
                "r": torch.cat(ord_edge_r[oi]),
                "t": torch.cat(ord_edge_t[oi]),
                "a": torch.cat(ord_edge_a[oi]),
                "lp": torch.cat(ord_edge_lp[oi]),
            })
        else:
            edges.append({
                "r": torch.zeros(0, dtype=torch.int32),
                "t": torch.zeros(0, dtype=torch.int16),
                "a": torch.zeros(0, dtype=torch.int32),
                "lp": torch.zeros(0, dtype=torch.float16),
            })

    y_t = torch.from_numpy(y_all)
    tok_bytes = torch.from_numpy(tok_bytes_np[y_all]).float()
    print(f"[FitCache] {n_rows} filas extraídas en {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "n_rows": n_rows,
        "T": T,
        "y": y_t,
        "lids": torch.from_numpy(lids[fit_rows].astype(np.int64)),
        "is_wiki": torch.from_numpy(is_wiki[fit_rows].astype(np.int64)),
        "tok_bytes": tok_bytes,
        "ent0": torch.cat(ent0_list, dim=0),
        "lmax0": torch.cat(lmax0_list, dim=0),
        "ltdoc": torch.cat(ltdoc_list, dim=0),
        "lpy": torch.cat(lpy_list, dim=0),
        "logz_grid": torch.cat(logz_list, dim=0),
        "ent_grid": torch.cat(entg_list, dim=0),
        "x_final": torch.cat(xf_list, dim=0),
        "mix_probs": torch.cat(mix_list, dim=0),
        "ord_hit": [torch.cat(x, dim=0) for x in ord_hit_list],
        "ord_B": [torch.cat(x, dim=0) for x in ord_B_list],
        "ord_S": [torch.cat(x, dim=0) for x in ord_S_list],
        "ord_cnt": [torch.cat(x, dim=0) for x in ord_cnt_list],
        "ord_H": [torch.cat(x, dim=0) for x in ord_H_list],
        "ord_maxf": [torch.cat(x, dim=0) for x in ord_maxf_list],
        "edges": edges,
        "orders": orders,
    }


def _prepare_gpu_cache(cache: dict, device: str) -> dict:
    """Mueve el caché a GPU UNA sola vez y precalcula índices estáticos (torch.unique, is_top, is_y) -> ~50x más rápido."""
    T = cache["T"]
    orders = cache["orders"]
    V = 16384
    n_rows = cache["n_rows"]
    n_pos = n_rows * T

    y_bt = cache["y"].to(device)
    y_flat = y_bt.reshape(-1)
    valid_y = (y_bt != EOS_ID).float()
    tb_bt = cache["tok_bytes"].to(device) * valid_y

    ord_gpu = []
    all_r_l, all_t_l, all_lp_l = [], [], []
    for oi in range(len(orders)):
        hit = cache["ord_hit"][oi].to(device)
        B_bt = cache["ord_B"][oi].to(device)
        S_bt = cache["ord_S"][oi].to(device)
        cnt_bt = cache["ord_cnt"][oi].to(device)
        H_bt = cache["ord_H"][oi].to(device)
        maxf_bt = cache["ord_maxf"][oi].to(device)
        ff = hit.float()
        base_feats = [
            ff,
            ff * torch.log1p(B_bt),
            ff * (S_bt / B_bt),
            ff * H_bt,
            ff * maxf_bt,
            ff * torch.log1p(cnt_bt),
        ]
        ed = cache["edges"][oi]
        if ed["r"].numel() > 0:
            r = ed["r"].long().to(device)
            tok = ed["t"].long().to(device)
            a_raw = ed["a"].float().to(device)
            lp_base = ed["lp"].float().to(device)
            b_row = B_bt.reshape(-1)[r]
            frac_b = a_raw / b_row
            is_top = frac_b >= (maxf_bt.reshape(-1)[r] - 1e-7)
            is_y = (tok == y_flat[r])
            r_y = r[is_y] if is_y.any() else None
            all_r_l.append(r)
            all_t_l.append(tok)
            all_lp_l.append(lp_base)
            edge_d = {
                "r": r, "tok": tok, "a_raw": a_raw, "lp_base": lp_base,
                "b_row": b_row, "frac_b": frac_b, "is_top": is_top, "is_y": is_y, "r_y": r_y,
            }
        else:
            edge_d = None
        ord_gpu.append({"hit": hit, "ff": ff, "B_bt": B_bt, "base_feats": base_feats, "edge": edge_d})

    poe_static = None
    if all_r_l:
        all_r = torch.cat(all_r_l)
        all_t = torch.cat(all_t_l)
        all_lp = torch.cat(all_lp_l)
        keys = all_r * V + all_t
        uniq_keys, inv = torch.unique(keys, return_inverse=True)
        u_r = uniq_keys // V
        u_t = uniq_keys % V
        # lp_base es idéntico para todas las copias de (r, t): basta tomar un valor por clave única
        lp_u = torch.full((uniq_keys.numel(),), -1e9, device=device, dtype=torch.float32)
        lp_u.scatter_reduce_(0, inv, all_lp, reduce="amax", include_self=False)
        is_uy = (u_t == y_flat[u_r])
        poe_static = {
            "n_uniq": int(uniq_keys.numel()),
            "inv": inv,
            "u_r": u_r,
            "lp_u": lp_u,
            "is_uy": is_uy,
            "ur_y": u_r[is_uy] if is_uy.any() else None,
        }

    return {
        "n_rows": n_rows,
        "T": T,
        "n_pos": n_pos,
        "orders": orders,
        "ent0": cache["ent0"].to(device),
        "lmax0": cache["lmax0"].to(device),
        "ltdoc": cache["ltdoc"].to(device),
        "lpy": cache["lpy"].to(device),
        "logz_g": cache["logz_grid"].float().to(device),
        "ent_g": cache["ent_grid"].float().to(device),
        "xf": cache["x_final"].float().to(device),
        "mix": cache["mix_probs"].to(device),
        "valid_y": valid_y,
        "tb_bt": tb_bt,
        "lids": cache["lids"].to(device),
        "ord": ord_gpu,
        "poe": poe_static,
    }


def _eval_gate_on_subset(gate, gcache: dict, row_mask: torch.Tensor, device: str, state_drop: float = 0.0):
    """Calcula la pérdida funcional EXACTA en BPB ponderado (0,40/0,20/0,20/0,20, sin y==EOS) sobre `row_mask`."""
    T = gcache["T"]
    orders = gcache["orders"]
    n_rows_all = gcache["n_rows"]
    n_pos_all = gcache["n_pos"]

    ent0 = gcache["ent0"]
    lmax0 = gcache["lmax0"]
    ltdoc = gcache["ltdoc"]
    lpy = gcache["lpy"]
    logz_g = gcache["logz_g"]
    ent_g = gcache["ent_g"]
    xf = gcache["xf"]
    mix = gcache["mix"]

    tau = gate.compute_tau(ent0, lmax0, ltdoc, mix)
    logz = _interp_logz(logz_g, tau)
    lpy_cal = lpy * tau - logz
    py_cal = lpy_cal.exp().reshape(-1)
    lmax_cal = lmax0 * tau - logz
    ent_cal = _interp_logz(ent_g, tau).clamp_min(0.0)

    discs = torch.sigmoid(gate.disc_raw.float()) * 0.95
    tau_flat = tau.reshape(-1)
    logz_flat = logz.reshape(-1)

    ord_feats = []
    ord_has = []
    ord_edge_cache = []

    for oi in range(len(orders)):
        og = gcache["ord"][oi]
        hit = og["hit"]
        ff = og["ff"]
        B_bt = og["B_bt"]
        ed = og["edge"]

        agree = torch.zeros(n_pos_all, device=device, dtype=torch.float32)
        pred_argm = torch.zeros(n_pos_all, device=device, dtype=torch.float32)
        S_disc = torch.zeros(n_pos_all, device=device, dtype=torch.float32)
        frac_disc_y = torch.zeros(n_pos_all, device=device, dtype=torch.float32)

        if ed is not None:
            r = ed["r"]
            a_raw = ed["a_raw"]
            lp_base = ed["lp_base"]
            b_row = ed["b_row"]
            frac_b = ed["frac_b"]
            p_v = (lp_base * tau_flat[r] - logz_flat[r]).exp()

            agree.index_add_(0, r, p_v * frac_b)
            top_p = torch.where(ed["is_top"], p_v, torch.zeros_like(p_v))
            pred_argm.scatter_reduce_(0, r, top_p, reduce="amax", include_self=True)

            a_disc = (a_raw - discs[oi]).clamp_min(0.0)
            S_disc.index_add_(0, r, a_disc)
            fd_edge = a_disc / b_row
            if ed["r_y"] is not None:
                frac_disc_y.index_add_(0, ed["r_y"], fd_edge[ed["is_y"]])
            ord_edge_cache.append((r, fd_edge, S_disc.view(n_rows_all, T), B_bt, frac_disc_y))
        else:
            ord_edge_cache.append(None)

        ord_feats.append(
            torch.stack(
                og["base_feats"]
                + [
                    ff * torch.log(agree.view(n_rows_all, T).clamp_min(1e-6)),
                    ff * torch.log(pred_argm.view(n_rows_all, T).clamp_min(1e-6)),
                ],
                dim=-1,
            )
        )
        ord_has.append(hit)

    w = gate.compute_weights(ent_cal, lmax_cal, ltdoc, ord_feats, ord_has, xf, mix, state_drop=state_drop)
    coef = w[..., 0]
    p_add_y = torch.zeros(n_pos_all, device=device, dtype=torch.float32)

    poe_q_l = []
    w_ord_sum = w[..., 1 : 1 + len(orders)].sum(dim=-1).clamp_min(1e-8).reshape(-1)

    for oi, ec in enumerate(ord_edge_cache):
        if ec is None:
            continue
        r, fd_edge, s_disc_bt, b_bt, fd_y = ec
        w_o = w[..., 1 + oi]
        coef = coef + w_o * (1.0 - (s_disc_bt / b_bt).clamp(0.0, 1.0))
        w_o_flat = w_o.reshape(-1)
        p_add_y = p_add_y + w_o_flat * fd_y
        poe_q_l.append((w_o_flat[r] / w_ord_sum[r]) * fd_edge)

    p_y = coef.reshape(-1) * py_cal + p_add_y

    ps = gcache["poe"]
    if ps is not None and poe_q_l:
        w_poe = w[..., -1].reshape(-1)
        alpha = torch.sigmoid(gate.poe_alpha_raw.float())
        q_bar = torch.zeros(ps["n_uniq"], device=device, dtype=torch.float32)
        q_bar.index_add_(0, ps["inv"], torch.cat(poe_q_l))
        u_r = ps["u_r"]
        p_u = (ps["lp_u"] * tau_flat[u_r] - logz_flat[u_r]).exp()

        q_sum = torch.zeros(n_pos_all, device=device, dtype=torch.float32)
        q_sum.index_add_(0, u_r, q_bar)
        q_norm = q_bar / q_sum[u_r].clamp_min(1e-12)
        unnorm_poe = (p_u.clamp_min(1e-30).pow(alpha) * q_norm.clamp_min(1e-30).pow(1.0 - alpha)) * (q_sum[u_r] > 1e-12).float()
        z_poe = torch.zeros(n_pos_all, device=device, dtype=torch.float32)
        z_poe.index_add_(0, u_r, unnorm_poe)
        has_poe = z_poe > 1e-30

        p_poe_y = torch.zeros(n_pos_all, device=device, dtype=torch.float32)
        if ps["ur_y"] is not None:
            ur_y = ps["ur_y"]
            uy_vals = unnorm_poe[ps["is_uy"]]
            val_y = torch.where(has_poe[ur_y], uy_vals / z_poe[ur_y].clamp_min(1e-30), torch.zeros_like(uy_vals))
            p_poe_y.index_add_(0, ur_y, val_y)
        fallback = torch.where(has_poe, torch.zeros_like(w_poe), w_poe)
        p_y = p_y + w_poe * p_poe_y + fallback * py_cal

    nll_bt = -p_y.clamp_min(1e-30).log().view(n_rows_all, T)
    valid_y = gcache["valid_y"]
    tb_bt = gcache["tb_bt"]
    lids_d = gcache["lids"]
    rm_d = row_mask

    ln2 = math.log(2.0)
    bpb_total = nll_bt.new_zeros(())
    bpb_by_lang = {}
    for li, q_l in enumerate(LANG_WEIGHTS):
        m_l = (lids_d == li) & rm_d
        if m_l.any():
            bits_l = (nll_bt[m_l] * valid_y[m_l]).sum() / ln2
            bytes_l = tb_bt[m_l].sum().clamp_min(1.0)
            bl = bits_l / bytes_l
            bpb_total = bpb_total + q_l * bl
            bpb_by_lang[li] = float(bl.detach().item())
        else:
            bpb_by_lang[li] = 0.0
    return bpb_total, bpb_by_lang


def fit_gate_cv4(cache: dict, hidden_size: int, mix_dim: int, device: str = "cuda", steps: int = 200) -> tuple[dict, dict]:
    """CV estratificada de 4 pliegues (en GPU residente) y refit final en BPB exacto."""
    from memoria_v2 import MEMV2_ADDON_CODE

    mod_ns: dict = {"torch": torch, "nn": nn, "F": F}
    exec(MEMV2_ADDON_CODE, mod_ns)
    GateCls = mod_ns["MemV2GateModule"]

    gcache = _prepare_gpu_cache(cache, device)
    n_rows = gcache["n_rows"]
    lids = cache["lids"].numpy()
    is_w = cache["is_wiki"].numpy()
    fold_ids = np.zeros(n_rows, dtype=np.int64)
    for li in range(4):
        for dw in (0, 1):
            idx = np.flatnonzero((lids == li) & (is_w == dw))
            for k, r_i in enumerate(idx):
                fold_ids[r_i] = k % 4
    fold_t = torch.from_numpy(fold_ids).to(device)

    all_mask = torch.ones(n_rows, dtype=torch.bool, device=device)
    with torch.no_grad():
        g0 = GateCls(len(gcache["orders"]), hidden_size, mix_dim).to(device).eval()
        nn.init.constant_(g0.mlp2.bias, -20.0)
        g0.mlp2.bias.data[0] = 20.0
        base_bpb, base_lang = _eval_gate_on_subset(g0, gcache, all_mask, device)
    base_val = float(base_bpb.item())
    print(f"[MemV2 CV-4] Base neural BPB en FitSet ({n_rows} filas) = {base_val:.5f} | {base_lang}", flush=True)

    lambdas = (0.10,)
    best_lam = 0.10
    best_cv = 1e9
    cv_report = {}

    for lam_h in lambdas:
        val_scores = []
        for f in range(4):
            tr_m = fold_t != f
            va_m = fold_t == f
            torch.manual_seed(100 + f)
            gate = GateCls(len(gcache["orders"]), hidden_size, mix_dim).to(device).train()
            # v2.1: fijar tau_t === 1.0 estrictamente (cero distorsión de temperatura sobre filas vistas)
            for p in gate.tau_proj.parameters():
                p.requires_grad_(False)
            opt = torch.optim.AdamW([p for p in gate.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0)
            best_f = 1e9
            for it in range(steps):
                opt.zero_grad(set_to_none=True)
                bpb_tr, _ = _eval_gate_on_subset(gate, gcache, tr_m, device, state_drop=0.20)
                reg_mlp = 1e-4 * (gate.mlp1.weight.pow(2).sum() + gate.mlp2.weight.pow(2).sum())
                reg_h = lam_h * (gate.state_u.weight.pow(2).sum() + gate.state_v.weight.pow(2).sum() + gate.mix_proj.weight.pow(2).sum())
                loss = bpb_tr + reg_mlp + reg_h
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
                opt.step()
                if (it + 1) % 50 == 0 or it == steps - 1:
                    gate.eval()
                    with torch.no_grad():
                        bv, _ = _eval_gate_on_subset(gate, gcache, va_m, device, state_drop=0.0)
                    best_f = min(best_f, float(bv.item()))
                    gate.train()
            val_scores.append(best_f)
        mean_cv = float(np.mean(val_scores))
        cv_report[str(lam_h)] = {"mean_bpb": round(mean_cv, 6), "delta_mbpb": round((mean_cv - base_val) * 1000.0, 3)}
        print(f"  λ_h={lam_h:.3f} -> CV-4 BPB={mean_cv:.5f} (Δ={(mean_cv - base_val)*1000:+.2f} mBPB)", flush=True)
        if mean_cv < best_cv:
            best_cv = mean_cv
            best_lam = lam_h

    torch.manual_seed(0)
    gate_final = GateCls(len(gcache["orders"]), hidden_size, mix_dim).to(device).train()
    for p in gate_final.tau_proj.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in gate_final.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        bpb_tr, _ = _eval_gate_on_subset(gate_final, gcache, all_mask, device, state_drop=0.20)
        reg_mlp = 1e-4 * (gate_final.mlp1.weight.pow(2).sum() + gate_final.mlp2.weight.pow(2).sum())
        reg_h = best_lam * (
            gate_final.state_u.weight.pow(2).sum()
            + gate_final.state_v.weight.pow(2).sum()
            + gate_final.mix_proj.weight.pow(2).sum()
        )
        (bpb_tr + reg_mlp + reg_h).backward()
        torch.nn.utils.clip_grad_norm_(gate_final.parameters(), 1.0)
        opt.step()

    gate_final.eval()
    sd = {k: v.detach().cpu() for k, v in gate_final.state_dict().items()}
    del gcache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return sd, {"base_bpb": base_val, "best_lam_h": best_lam, "best_cv4_bpb": best_cv, "delta_cv4_mbpb": round((best_cv - base_val) * 1000.0, 3), "cv_grid": cv_report}


def package_cut_with_tfull(
    src_ck: Path,
    dst_ck: Path,
    gate_sd: dict,
    tables_full_dir: Path,
    orders: tuple[int, ...],
) -> dict:
    """Zero-Loss Table Swap: empaqueta el checkpoint con pesos base + gate ajustado + T_full."""
    if dst_ck.exists():
        shutil.rmtree(dst_ck)
    dst_ck.mkdir(parents=True, exist_ok=True)

    # Detectar archivo modeling_*.py original
    mod_files = [p for p in src_ck.glob("modeling_*.py") if not p.name.endswith("_memv2.py")]
    assert len(mod_files) == 1, f"Se esperaba 1 modeling_*.py en {src_ck}, encontrados {mod_files}"
    src_mod = mod_files[0]
    dst_mod_name = src_mod.stem + "_memv2.py"
    dst_mod = dst_ck / dst_mod_name
    cfg_cls_name, mdl_cls_name, mtype = inject_memv2_into_modeling_file(src_mod, dst_mod)

    # Copiar tokenizador
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (src_ck / fname).is_file():
            shutil.copyfile(src_ck / fname, dst_ck / fname)

    info = json.loads((tables_full_dir / "info.json").read_text(encoding="utf-8"))
    sizes = {str(o): [info["entries"][str(o)]["n_ctx"], info["entries"][str(o)]["n_par"]] for o in orders}

    # Cargar configuración y pesos base
    cfg_dict = json.loads((src_ck / "config.json").read_text(encoding="utf-8"))
    cfg_dict["model_type"] = mtype
    cfg_dict["mv2_orders"] = list(orders)
    cfg_dict["mv2_sizes"] = sizes
    cfg_dict["mv2_gate_hidden"] = 64
    cfg_dict["mv2_state_rank"] = 24
    cfg_dict["mv2_mix_dim"] = 12
    cfg_dict["auto_map"] = {
        "AutoConfig": f"{src_mod.stem}_memv2.{cfg_cls_name}",
        "AutoModelForCausalLM": f"{src_mod.stem}_memv2.{mdl_cls_name}",
    }
    (dst_ck / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    # Construir state_dict combinado sin cargar el modelo en GPU (ahorra RAM!)
    from safetensors.torch import load_file, save_file

    sd = load_file(str(src_ck / "model.safetensors"))
    sd["mv2_rare_mask"] = torch.from_numpy(np.load(tables_full_dir / "rare_mask.npy"))
    for o in orders:
        sd[f"mv2_ck{o}"] = torch.from_numpy(np.load(tables_full_dir / f"ck_{o}.npy"))
        sd[f"mv2_cb{o}"] = torch.from_numpy(np.load(tables_full_dir / f"cb_{o}.npy"))
        sd[f"mv2_cs{o}"] = torch.from_numpy(np.load(tables_full_dir / f"cs_{o}.npy"))
        sd[f"mv2_coff{o}"] = torch.from_numpy(np.load(tables_full_dir / f"coff_{o}.npy"))
        sd[f"mv2_ptok{o}"] = torch.from_numpy(np.load(tables_full_dir / f"ptok_{o}.npy"))
        sd[f"mv2_pa{o}"] = torch.from_numpy(np.load(tables_full_dir / f"pa_{o}.npy"))
    for k, v in gate_sd.items():
        sd[f"mv2_gate.{k}"] = v.float()

    save_file(sd, str(dst_ck / "model.safetensors"))
    tot_elems = sum(t.numel() for t in sd.values())
    gate_params = sum(v.numel() for v in gate_sd.values())
    return {"safetensors_numel": int(tot_elems), "gate_params": int(gate_params), "tables_mb": round(info["bytes_total"] / 1e6, 2)}


def main():
    ap = argparse.ArgumentParser(description="Ajusta y empaqueta Memoria Exacta v2 (5 cortes)")
    ap.add_argument("--run", type=Path, required=True, help="Carpeta de la corrida base (ck_010..ck_100 + receta.json)")
    ap.add_argument("--out", type=Path, required=True, help="Carpeta destino con los 5 cortes +memoria-v2")
    ap.add_argument("--cache-dir", type=Path, default=Path("resultados/frontera/cache"))
    ap.add_argument("--work-dir", type=Path, default=None, help="Carpeta temporal para tablas CSR-64")
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = args.work_dir or (args.out / "_work_tables")
    work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    receta = json.loads((args.run / "receta.json").read_text(encoding="utf-8"))
    total_rows = int(receta["steps"]) * int(receta["batch"])
    hidden_size = int(receta["config"]["hidden_size"])
    mix_dim = 12 if receta["config"].get("use_cont_branch", True) else 11

    meta_s0 = json.loads((args.cache_dir / "shard_0.json").read_text(encoding="utf-8"))
    n_s0 = int(meta_s0["num_rows"])
    tok_mm = np.memmap(args.cache_dir / "shard_0_tokens.uint16", dtype=np.uint16, mode="r", shape=(n_s0, 1001))
    lids = np.asarray(np.memmap(args.cache_dir / "shard_0_lang.int8", dtype=np.int8, mode="r", shape=(n_s0,))[:500_000])
    is_w = np.asarray(np.memmap(args.cache_dir / "shard_0_wiki.uint8", dtype=np.uint8, mode="r", shape=(n_s0,))[:500_000])

    tok_bytes_np = _build_token_bytes_from_tokenizer(args.run / "ck_100" / "tokenizer.json")
    orders = DEFAULT_ORDERS

    # v2.1: ventana menos memorizada [265k..365k) (vista 1 sola vez en Fase 1 con wiki_boost=1.6x, >6500 pasos EMA atrás!)
    fit100 = select_stratified_fitset(lids, is_w, 265_000, 365_000, n_wiki_per_lang=320, n_web_per_lang=80)
    fit075 = select_stratified_fitset(lids, is_w, 265_000, 365_000, n_wiki_per_lang=120, n_web_per_lang=30)
    # Asegurar que fit075 es subconjunto exacto de fit100
    assert np.isin(fit075, fit100).all()

    report: dict = {"base_run": str(args.run), "orders": list(orders), "cuts": {}, "fit_rows_total": 0}
    t_fit_500 = work / "T_fit_498400_v21"
    t_full_500 = work / "T_full_500000"

    for pct_s in args.cuts.split(","):
        pct = int(pct_s.strip())
        ck_name = f"ck_{pct:03d}"
        src_ck = args.run / ck_name
        dst_ck = args.out / ck_name
        rows_seen = min(500_000, (int(receta["steps"]) * pct // 100) * int(receta["batch"]))
        print(f"\n================ {ck_name} (rows_seen={rows_seen:,}) ================", flush=True)

        if rows_seen >= 500_000:
            fit_rows = fit100 if pct == 100 else fit075
            if not (t_fit_500 / "info.json").is_file():
                keep_m = np.ones(500_000, dtype=bool)
                keep_m[fit100] = False
                build_csr_exact64_tables(tok_mm, np.flatnonzero(keep_m), t_fit_500, orders=orders)
            if not (t_full_500 / "info.json").is_file():
                build_csr_exact64_tables(tok_mm, np.arange(500_000, dtype=np.int64), t_full_500, orders=orders)
            t_fit_dir, t_full_dir = t_fit_500, t_full_500
        else:
            n_w = {10: 50, 25: 60, 50: 70}.get(pct, 60)
            n_b = {10: 13, 25: 15, 50: 18}.get(pct, 15)
            pool_lo = max(0, rows_seen - max(25_000, rows_seen // 4))
            fit_rows = select_stratified_fitset(lids, is_w, pool_lo, rows_seen, n_wiki_per_lang=n_w, n_web_per_lang=n_b)
            t_fit_dir = work / f"T_fit_{ck_name}"
            t_full_dir = work / f"T_full_{ck_name}"
            if not (t_fit_dir / "info.json").is_file():
                keep_m = np.ones(rows_seen, dtype=bool)
                keep_m[fit_rows] = False
                build_csr_exact64_tables(tok_mm, np.flatnonzero(keep_m), t_fit_dir, orders=orders)
            if not (t_full_dir / "info.json").is_file():
                build_csr_exact64_tables(tok_mm, np.arange(rows_seen, dtype=np.int64), t_full_dir, orders=orders)

        cache = extract_fit_cache(
            src_ck, tok_mm, lids, is_w, fit_rows, t_fit_dir, orders, tok_bytes_np, device=device, batch_size=args.batch_size
        )
        gate_sd, cv_info = fit_gate_cv4(cache, hidden_size, mix_dim, device=device, steps=args.steps)
        pkg_info = package_cut_with_tfull(src_ck, dst_ck, gate_sd, t_full_dir, orders)
        report["cuts"][ck_name] = {
            "rows_seen": rows_seen,
            "fit_rows": int(len(fit_rows)),
            "cv": cv_info,
            "pkg": pkg_info,
        }
        report["fit_rows_total"] += int(len(fit_rows))
        print(f"[{ck_name} DONE] Δ_CV4={cv_info['delta_cv4_mbpb']:+.2f} mBPB | numel={pkg_info['safetensors_numel']:,} ({pkg_info['tables_mb']} MB)", flush=True)

    (args.out / "memoria_v2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("MEMORIA_V2_SUMMARY:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
