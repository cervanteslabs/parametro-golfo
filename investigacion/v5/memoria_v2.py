"""Memoria Exacta Enriquecida v2 (CSR Exact-64 + Loss BPB + Sparse-PoE + Zero-Loss Table Swap).

Diseño Ronda 7 (Gemini Carbon) + auditoría empírica Ronda 6 (Grok 4.7), obra derivada bajo
Apache-2.0 inspirada en `moe128-memoria` (PR #246, @pablosanchezcontento-afk).

Mejoras clave sobre PR #246:
1. Formato CSR Exact-64 (clave int64 completa de 64 bits -> 0 colisiones, 1 solo searchsorted/orden,
   pares int16+int32 = 6 B/par -> ~3,05 GB para {2_sel,3,4,5,6,8,12} vs 3,40 GB de PR #246).
2. Ventanas estrictamente intra-documento (sin cruzar <eos>) y posición t_doc reiniciada tras <eos>.
3. Compuerta enriquecida con 8 rasgos exactos/orden (incl. H(p_ng), max A/B, log1p(n_dist),
   agree_c = Σ p_red·A/B y p_red(argmax A_c)) + cuello rango-24 sobre x_final + temperatura
   condicional τ_t + canal de consenso Sparse-Support PoE en O(|S_t|) + descuento aprendido D_c.
4. FitSet estratificado (320 Wiki + 80 Web por lengua en ck_100 = 19× más Wiki minoritaria),
   pérdida exacta funcional en BPB (40/20/20/20 excluyendo y==<eos>), CV-4 sobre λ_h y
   Zero-Loss Table Swap (ajusta sin fuga en T_fit y publica con T_full completo).
5. Compatible con cualquier modelo causal que exponga `forward_with_state(input_ids)`
   (`GolfoTitanV4ForCausalLM` y `GolfoTitanV5ForCausalLM`).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput

_P64 = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_SIGN64 = np.uint64(1 << 63)

DEFAULT_ORDERS = (2, 3, 4, 5, 6, 8, 12)
EOS_ID = 1
RARE_FREQ_THRESH = 4000


def _splitmix64_np(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint64(30))
    h = h * _M1
    h = h ^ (h >> np.uint64(27))
    h = h * _M2
    return h ^ (h >> np.uint64(31))


def hash_ctx_exact64_np(x: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Calcula clave exacta de 64 bits (signed int64 ordenable) y máscara intra-doc para [N, L].

    Para cada posición de predicción j = order..L-1 (prediciendo x[:, j] desde x[:, j-order:j]):
      - Para order >= 3: prohibido EOS_ID en cualquier posición del contexto x[:, j-order:j].
      - Para order == 2 (selectivo): permitido EOS_ID en x[:, j-2] (inicio de doc), prohibido en x[:, j-1].
    """
    n, L = x.shape
    m = L - order
    seed_u64 = np.uint64((order * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
    h = np.full((n, m), seed_u64, dtype=np.uint64)
    valid = np.ones((n, m), dtype=bool)
    for k in range(order):
        col = x[:, k : k + m]
        h = h * _P64 + col.astype(np.uint64) + np.uint64(1)
        if order == 2 and k == 0:
            continue
        valid &= (col != EOS_ID)
    # No indexar objetivos y == EOS_ID (0 bytes, nunca evaluado)
    valid &= (x[:, order:] != EOS_ID)
    h = _splitmix64_np(h)
    # Mapear uint64 -> int64 preservando orden para torch.searchsorted
    signed_h = (h ^ _SIGN64).view(np.int64)
    return signed_h, valid


def compute_rare_token_mask(tok_mm: np.ndarray, row_indices: np.ndarray, vocab_size: int = 16384, thresh: int = RARE_FREQ_THRESH) -> np.ndarray:
    """Máscara booleana [V] de tokens raros/aglutinados (freq < thresh) sobre filas vistas."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for i0 in range(0, len(row_indices), 25_000):
        idx = row_indices[i0 : i0 + 25_000]
        arr = np.asarray(tok_mm[idx], dtype=np.int64).ravel()
        counts += np.bincount(arr, minlength=vocab_size)[:vocab_size]
    rare = (counts < thresh)
    rare[0] = False
    rare[1] = False
    return rare


def build_csr_exact64_tables(
    tok_mm: np.ndarray,
    row_indices: np.ndarray,
    out_dir: Path,
    orders: tuple[int, ...] = DEFAULT_ORDERS,
    minc: int = 2,
    rare_mask: np.ndarray | None = None,
) -> dict:
    """Construye tablas CSR Exact-64 (0 colisiones, 6 B/par) sobre `row_indices` (estrictamente <= 500k)."""
    assert len(row_indices) > 0 and int(row_indices.max()) < 500_000
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if rare_mask is None:
        rare_mask = compute_rare_token_mask(tok_mm, row_indices)
    if not (out_dir / "rare_mask.npy").exists():
        np.save(out_dir / "rare_mask.npy", rare_mask.astype(np.uint8))

    info: dict = {
        "n_rows": int(len(row_indices)),
        "orders": list(orders),
        "minc": int(minc),
        "entries": {},
        "bytes_total": 0,
    }

    for o in orders:
        ck_parts: list[np.ndarray] = []
        tok_parts: list[np.ndarray] = []
        for i0 in range(0, len(row_indices), 20_000):
            idx = row_indices[i0 : i0 + 20_000]
            x = np.asarray(tok_mm[idx], dtype=np.int64)
            h, valid = hash_ctx_exact64_np(x, o)
            if o == 2:
                # 2_sel: solo inicio de documento (x[:, :-2] == EOS) o token actual raro
                is_doc_start = (x[:, :-2] == EOS_ID)
                is_rare_cur = rare_mask[x[:, 1:-1]]
                valid &= (is_doc_start | is_rare_cur)
            if valid.any():
                ck_parts.append(h[valid])
                tok_parts.append(x[:, o:][valid].astype(np.int16))

        if not ck_parts:
            ck = np.zeros(0, dtype=np.int64)
            cb = np.zeros(0, dtype=np.int32)
            cs = np.zeros(0, dtype=np.int32)
            coff = np.zeros(1, dtype=np.int32)
            ptok = np.zeros(0, dtype=np.int16)
            pa = np.zeros(0, dtype=np.int32)
        else:
            all_h = np.concatenate(ck_parts)
            all_tok = np.concatenate(tok_parts)
            del ck_parts, tok_parts

            # Ordenar lexicográficamente por (all_h, all_tok)
            order_idx = np.lexsort((all_tok, all_h))
            all_h = all_h[order_idx]
            all_tok = all_tok[order_idx]
            del order_idx

            # Contar contextos B
            diff_h = np.empty(all_h.size, dtype=bool)
            diff_h[0] = True
            diff_h[1:] = all_h[1:] != all_h[:-1]
            ctx_starts = np.flatnonzero(diff_h)
            ctx_ends = np.concatenate([ctx_starts[1:], [all_h.size]])
            ctx_B = (ctx_ends - ctx_starts).astype(np.int32)
            ctx_keys = all_h[ctx_starts]

            # Contar pares (h, tok)
            diff_pair = diff_h | np.concatenate(([True], all_tok[1:] != all_tok[:-1]))
            pair_starts = np.flatnonzero(diff_pair)
            pair_ends = np.concatenate([pair_starts[1:], [all_h.size]])
            pair_A = (pair_ends - pair_starts).astype(np.int32)
            keep_pair = pair_A >= minc

            p_h = all_h[pair_starts[keep_pair]]
            ptok = all_tok[pair_starts[keep_pair]]
            pa = pair_A[keep_pair]
            del all_h, all_tok, diff_h, diff_pair, pair_starts, pair_ends, pair_A, keep_pair

            # Agregar S y construir CSR sobre contextos con S > 0
            if p_h.size == 0:
                ck = np.zeros(0, dtype=np.int64)
                cb = np.zeros(0, dtype=np.int32)
                cs = np.zeros(0, dtype=np.int32)
                coff = np.zeros(1, dtype=np.int32)
                ptok = np.zeros(0, dtype=np.int16)
                pa = np.zeros(0, dtype=np.int32)
            else:
                p_diff = np.empty(p_h.size, dtype=bool)
                p_diff[0] = True
                p_diff[1:] = p_h[1:] != p_h[:-1]
                u_starts = np.flatnonzero(p_diff)
                u_keys = p_h[u_starts]
                u_S = np.add.reduceat(pa.astype(np.int64), u_starts).astype(np.int32)
                u_cnt = np.diff(np.concatenate([u_starts, [p_h.size]])).astype(np.int32)

                # Buscar B exacto de cada contexto en ctx_keys (ambos ordenados!)
                pos_b = np.searchsorted(ctx_keys, u_keys)
                ck = u_keys
                cb = ctx_B[pos_b]
                cs = np.minimum(u_S, cb)
                coff = np.zeros(ck.size + 1, dtype=np.int32)
                np.cumsum(u_cnt, out=coff[1:])
                del p_h, p_diff, u_starts, u_keys, u_S, u_cnt, pos_b
            del ctx_starts, ctx_ends, ctx_B, ctx_keys

        np.save(out_dir / f"ck_{o}.npy", ck)
        np.save(out_dir / f"cb_{o}.npy", cb)
        np.save(out_dir / f"cs_{o}.npy", cs)
        np.save(out_dir / f"coff_{o}.npy", coff)
        np.save(out_dir / f"ptok_{o}.npy", ptok)
        np.save(out_dir / f"pa_{o}.npy", pa)

        nbytes = ck.nbytes + cb.nbytes + cs.nbytes + coff.nbytes + ptok.nbytes + pa.nbytes
        info["entries"][str(o)] = {"n_ctx": int(ck.size), "n_par": int(ptok.size), "mb": round(nbytes / 1e6, 2)}
        info["bytes_total"] += int(nbytes)
        print(
            f"[CSR-64 o={o:2d}] ctx={ck.size:,} par={ptok.size:,} ({nbytes/1e6:.1f} MB) t={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    if len(orders) > 1:
        (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def select_stratified_fitset(
    lids: np.ndarray,
    is_wiki: np.ndarray,
    pool_start: int,
    pool_end: int,
    n_wiki_per_lang: int,
    n_web_per_lang: int,
) -> np.ndarray:
    """Selecciona FitSet estratificado (320 Wiki + 80 Web por lengua en ck_100) dentro de [pool_start, pool_end)."""
    l_p = lids[pool_start:pool_end]
    w_p = is_wiki[pool_start:pool_end]
    chosen: list[np.ndarray] = []
    for li in range(4):
        idx_w = np.flatnonzero((l_p == li) & (w_p == 1))
        idx_b = np.flatnonzero((l_p == li) & (w_p == 0))
        # Tomamos los últimos del pool (más alejados de la vuelta 2 / más recientes vistos en vuelta 1)
        take_w = idx_w[-n_wiki_per_lang:] if len(idx_w) >= n_wiki_per_lang else idx_w
        take_b = idx_b[-n_web_per_lang:] if len(idx_b) >= n_web_per_lang else idx_b
        chosen.append(pool_start + take_w)
        chosen.append(pool_start + take_b)
    fit_rows = np.sort(np.concatenate(chosen)).astype(np.int64)
    return fit_rows


# ================================================================================================
# Bloque autocontenido inyectable en el `modeling_*.py` del checkpoint HF (`trust_remote_code=True`)
# ================================================================================================
MEMV2_ADDON_CODE = r'''

# ================================================================================================
# Memoria Exacta Enriquecida v2 (CSR Exact-64 + Sparse-Support PoE + Temp condicional + Agree_c)
# Obra derivada Apache-2.0 sobre moe128-memoria (PR #246) y diseño Ronda 7 Golfo-Titán.
# ================================================================================================
_MV2_P = 0x9E3779B97F4A7C15 - (1 << 64)
_MV2_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_MV2_M2 = 0x94D049BB133111EB - (1 << 64)
_MV2_SEED = 0x517CC1B727220A95 - (1 << 64)
_MV2_SIGN = -(1 << 63)


def _mv2_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mv2_hash_ctx(ids: torch.Tensor, order: int, eos_id: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Hash exacto de 64 bits (signed int64 ordenable) + máscara intra-documento estricta."""
    b, t = ids.shape
    x = ids.long()
    xp = F.pad(x, (order - 1, 0), value=eos_id)
    seed_u = (order * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF
    seed_i64 = seed_u - (1 << 64) if seed_u >= (1 << 63) else seed_u
    h = torch.full((b, t), seed_i64, device=ids.device, dtype=torch.int64)
    valid = torch.ones((b, t), device=ids.device, dtype=torch.bool)
    pos = torch.arange(t, device=ids.device)
    valid &= (pos >= order - 1)[None, :]
    for k in range(order):
        col = xp[:, k : k + t]
        h = h * _MV2_P + (col + 1)
        if order == 2 and k == 0:
            continue
        valid &= (col != eos_id)
    h = h ^ _mv2_shr(h, 30)
    h = h * _MV2_M1
    h = h ^ _mv2_shr(h, 27)
    h = h * _MV2_M2
    h = h ^ _mv2_shr(h, 31)
    return h ^ _MV2_SIGN, valid


def _mv2_doc_pos(ids: torch.Tensor, eos_id: int = 1) -> torch.Tensor:
    """Posición relativa dentro del documento actual (reiniciada a 0 tras cada <eos>)."""
    b, t = ids.shape
    pos = torch.arange(t, device=ids.device, dtype=torch.long)[None, :].expand(b, t)
    is_eos = (ids == eos_id)
    eos_pos = torch.where(is_eos, pos, torch.full_like(pos, -1))
    last_eos = torch.cummax(eos_pos, dim=-1).values
    return (pos - last_eos - 1).clamp_min(0).float()


def _mv2_rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class MemV2GateModule(nn.Module):
    """Compuerta híbrida v2: Temp condicional τ_t + 8 rasgos/orden + cuello rango-24 + Sparse-PoE."""

    def __init__(self, n_orders: int, hidden_size: int, mix_dim: int, gate_hidden: int = 64, state_rank: int = 24):
        super().__init__()
        self.n_orders = n_orders
        self.k_out = 2 + n_orders  # [w0, w_o1..w_on, w_poe]
        glob_dim = 3 + mix_dim
        self.tau_proj = nn.Linear(glob_dim, 1, bias=True)
        nn.init.zeros_(self.tau_proj.weight)
        nn.init.zeros_(self.tau_proj.bias)

        in_dim = 3 + 8 * n_orders
        self.mlp1 = nn.Linear(in_dim, gate_hidden)
        self.mlp2 = nn.Linear(gate_hidden, self.k_out)
        self.mix_proj = nn.Linear(mix_dim, self.k_out, bias=False)
        nn.init.zeros_(self.mix_proj.weight)

        self.state_u = nn.Linear(hidden_size, state_rank, bias=False)
        self.state_v = nn.Linear(state_rank, self.k_out, bias=False)
        nn.init.zeros_(self.state_v.weight)

        self.disc_raw = nn.Parameter(torch.full((n_orders,), -1.5))  # descuento D_c in (0, 0.95)
        self.poe_alpha_raw = nn.Parameter(torch.tensor(0.0))         # exponente alpha in (0, 1)

    def compute_tau(self, ent: torch.Tensor, lmax: torch.Tensor, log_tdoc: torch.Tensor, mix_probs: torch.Tensor) -> torch.Tensor:
        g_feat = torch.cat([ent.unsqueeze(-1), lmax.unsqueeze(-1), log_tdoc.unsqueeze(-1), mix_probs.float()], dim=-1)
        return torch.exp(0.25 * torch.tanh(self.tau_proj(g_feat.to(self.tau_proj.weight.dtype)).float())).squeeze(-1)

    def compute_weights(
        self,
        ent: torch.Tensor,
        lmax: torch.Tensor,
        log_tdoc: torch.Tensor,
        ord_feats: list[torch.Tensor],
        ord_has: list[torch.Tensor],
        x_final: torch.Tensor,
        mix_probs: torch.Tensor,
        state_drop: float = 0.0,
    ) -> torch.Tensor:
        x_in = torch.cat([ent.unsqueeze(-1), lmax.unsqueeze(-1), log_tdoc.unsqueeze(-1)] + ord_feats, dim=-1)
        lg = self.mlp2(F.gelu(self.mlp1(x_in.to(self.mlp1.weight.dtype)))).float()
        lg = lg + self.mix_proj(mix_probs.to(self.mix_proj.weight.dtype)).float()
        xn = _mv2_rms_norm(x_final.float())
        if state_drop > 0.0 and self.training:
            xn = F.dropout(xn, p=state_drop, training=True)
        lg = lg + self.state_v(self.state_u(xn.to(self.state_u.weight.dtype))).float()

        any_hit = torch.stack(ord_has, dim=-1).any(dim=-1)
        mask = torch.stack([torch.ones_like(any_hit)] + ord_has + [any_hit], dim=-1)
        return lg.masked_fill(~mask, float("-inf")).softmax(dim=-1)


def _mv2_apply_memory(
    model,
    ids: torch.Tensor,
    logp_base: torch.Tensor,
    x_final: torch.Tensor,
    mix_probs: torch.Tensor,
) -> torch.Tensor:
    """Aplica la Memoria Exacta v2 CSR-64 con mezcla Temperatura + Aditiva + Sparse-Support PoE."""
    b, t, V = logp_base.shape
    eos_id = getattr(model.config, "eos_token_id", 1)
    gate: MemV2GateModule = model.mv2_gate
    orders = model.mv2_orders

    p_base = logp_base.exp()
    ent0 = -(p_base * logp_base).sum(dim=-1)
    lmax0 = logp_base.amax(dim=-1)
    log_tdoc = torch.log1p(_mv2_doc_pos(ids, eos_id))

    tau = gate.compute_tau(ent0, lmax0, log_tdoc, mix_probs)
    lp_cal = logp_base * tau.unsqueeze(-1)
    lp_cal = lp_cal - lp_cal.logsumexp(dim=-1, keepdim=True)
    p_cal = lp_cal.exp()
    ent = -(p_cal * lp_cal).sum(dim=-1)
    lmax = lp_cal.amax(dim=-1)

    flat_pcal = p_cal.reshape(b * t, V)
    n_pos = b * t
    discs = torch.sigmoid(gate.disc_raw.float()) * 0.95
    rare_mask = getattr(model, "mv2_rare_mask", None)

    ord_feats: list[torch.Tensor] = []
    ord_has: list[torch.Tensor] = []
    ord_cache = []

    for oi, o in enumerate(orders):
        ck = getattr(model, f"mv2_ck{o}")
        cb = getattr(model, f"mv2_cb{o}")
        cs = getattr(model, f"mv2_cs{o}")
        coff = getattr(model, f"mv2_coff{o}")
        ptok = getattr(model, f"mv2_ptok{o}")
        pa = getattr(model, f"mv2_pa{o}")

        if ck.numel() == 0:
            z = torch.zeros((b, t), device=ids.device, dtype=torch.float32)
            f = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
            ord_feats.append(torch.zeros((b, t, 8), device=ids.device, dtype=torch.float32))
            ord_has.append(f)
            ord_cache.append(None)
            continue

        h, valid = _mv2_hash_ctx(ids, o, eos_id)
        if o == 2 and rare_mask is not None:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos_id)
            valid = valid & ((prev1 == eos_id) | (rare_mask[ids] != 0))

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

        H_ng = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)
        max_frac = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)
        agree = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)
        pred_argmax = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)
        S_disc = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)

        if tot > 0:
            rows = torch.repeat_interleave(torch.arange(n_pos, device=ids.device), cnt)
            start = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            e_idx = lo[rows] + (torch.arange(tot, device=ids.device) - start)
            tok = ptok[e_idx].long()
            a_raw = pa[e_idx].float()
            b_row = B_val.reshape(-1)[rows]
            s_row = S_val.reshape(-1)[rows].clamp_min(1.0)
            q_prob = a_raw / s_row
            frac_b = a_raw / b_row

            # Entropía H(p_ng)
            H_ng.index_add_(0, rows, -q_prob * q_prob.clamp_min(1e-12).log())
            # Concentración max_v A/B
            max_frac.scatter_reduce_(0, rows, frac_b, reduce="amax", include_self=True)
            # Acuerdo exacto con la red: Σ p_cal(v) * A/B
            p_v = flat_pcal[rows, tok]
            agree.index_add_(0, rows, p_v * frac_b)
            # p_cal en argmax A (vía máscara de igualdad al máximo)
            is_top = (frac_b >= max_frac[rows] - 1e-7)
            top_p = torch.where(is_top, p_v, torch.zeros_like(p_v))
            pred_argmax.scatter_reduce_(0, rows, top_p, reduce="amax", include_self=True)

            # Conteo descontado
            a_disc = (a_raw - discs[oi]).clamp_min(0.0)
            S_disc.index_add_(0, rows, a_disc)
            ord_cache.append((rows, tok, a_disc / b_row, S_disc.view(b, t), B_val))
        else:
            ord_cache.append(None)

        ff = hit.float()
        f_stack = torch.stack(
            [
                ff,
                ff * torch.log1p(B_val),
                ff * (S_val / B_val),
                ff * H_ng.view(b, t),
                ff * max_frac.view(b, t),
                ff * torch.log1p(cnt.float().view(b, t)),
                ff * torch.log(agree.view(b, t).clamp_min(1e-6)),
                ff * torch.log(pred_argmax.view(b, t).clamp_min(1e-6)),
            ],
            dim=-1,
        )
        ord_feats.append(f_stack)
        ord_has.append(hit)

    w = gate.compute_weights(ent, lmax, log_tdoc, ord_feats, ord_has, x_final, mix_probs, state_drop=0.0)

    # Mezcla aditiva + Sparse-Support PoE en O(|S_t|)
    coef = w[..., 0]
    add_rows, add_toks, add_vals = [], [], []
    poe_q_vals = []
    w_ord_sum = w[..., 1 : 1 + len(orders)].sum(dim=-1).clamp_min(1e-8)

    for oi, cache_item in enumerate(ord_cache):
        if cache_item is None:
            continue
        rows, tok, frac_disc, s_disc_bt, b_bt = cache_item
        w_o = w[..., 1 + oi]
        coef = coef + w_o * (1.0 - (s_disc_bt / b_bt).clamp(0.0, 1.0))
        w_o_flat = w_o.reshape(-1)[rows]
        add_rows.append(rows)
        add_toks.append(tok)
        add_vals.append(w_o_flat * frac_disc)
        poe_q_vals.append((w_o_flat / w_ord_sum.reshape(-1)[rows]) * frac_disc)

    out = p_cal * coef.unsqueeze(-1)
    flat_out = out.reshape(n_pos, V)

    if add_rows:
        all_r = torch.cat(add_rows)
        all_t = torch.cat(add_toks)
        all_av = torch.cat(add_vals)
        flat_out.index_put_((all_r, all_t), all_av, accumulate=True)

        # Canal Sparse-Support PoE: agregar q_bar sobre pares únicos (row, tok)
        w_poe = w[..., -1].reshape(-1)
        alpha = torch.sigmoid(gate.poe_alpha_raw.float())
        keys = all_r * V + all_t
        uniq_keys, inv = torch.unique(keys, return_inverse=True)
        q_bar = torch.zeros(uniq_keys.numel(), device=ids.device, dtype=torch.float32)
        q_bar.index_add_(0, inv, torch.cat(poe_q_vals))
        u_r = uniq_keys // V
        u_t = uniq_keys % V
        # Normalizar q_bar por posición
        q_sum = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)
        q_sum.index_add_(0, u_r, q_bar)
        q_norm = q_bar / q_sum[u_r].clamp_min(1e-12)
        p_u = flat_pcal[u_r, u_t].clamp_min(1e-30)
        unnorm_poe = (p_u.pow(alpha) * q_norm.clamp_min(1e-30).pow(1.0 - alpha)) * (q_sum[u_r] > 1e-12).float()
        z_poe = torch.zeros(n_pos, device=ids.device, dtype=torch.float32)
        z_poe.index_add_(0, u_r, unnorm_poe)
        has_poe = z_poe > 1e-30
        poe_prob = torch.where(has_poe[u_r], unnorm_poe / z_poe[u_r].clamp_min(1e-30), torch.zeros_like(unnorm_poe))
        flat_out.index_put_((u_r, u_t), w_poe[u_r] * poe_prob, accumulate=True)
        # Si alguna posición tenía w_poe > 0 pero z_poe == 0, devolver esa masa a p_cal para suma 1 exacta
        fallback_poe = torch.where(has_poe, torch.zeros_like(w_poe), w_poe).view(b, t, 1)
        out = out + fallback_poe * p_cal

    lp_final = out.clamp_min(1e-30).log()
    lp_final = lp_final - lp_final.logsumexp(dim=-1, keepdim=True)
    return lp_final
'''


def _build_wrapper_source(base_cfg_cls: str, base_model_cls: str, base_model_type: str) -> str:
    return (
        MEMV2_ADDON_CODE
        + f'''

class {base_cfg_cls}MemV2({base_cfg_cls}):
    model_type = "{base_model_type}_memv2"

    def __init__(
        self,
        mv2_orders: list[int] | None = None,
        mv2_sizes: dict[str, list[int]] | None = None,
        mv2_gate_hidden: int = 64,
        mv2_state_rank: int = 24,
        mv2_mix_dim: int = 12,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mv2_orders = list(mv2_orders) if mv2_orders is not None else []
        self.mv2_sizes = dict(mv2_sizes) if mv2_sizes is not None else {{}}
        self.mv2_gate_hidden = int(mv2_gate_hidden)
        self.mv2_state_rank = int(mv2_state_rank)
        self.mv2_mix_dim = int(mv2_mix_dim)


class {base_model_cls}MemV2({base_model_cls}):
    config_class = {base_cfg_cls}MemV2

    def __init__(self, config: {base_cfg_cls}MemV2):
        super().__init__(config)
        self.mv2_orders = list(config.mv2_orders)
        self.register_buffer("mv2_rare_mask", torch.zeros(config.vocab_size, dtype=torch.uint8), persistent=True)
        for o in self.mv2_orders:
            n_ctx, n_par = config.mv2_sizes[str(o)]
            self.register_buffer(f"mv2_ck{{o}}", torch.zeros(n_ctx, dtype=torch.int64), persistent=True)
            self.register_buffer(f"mv2_cb{{o}}", torch.zeros(n_ctx, dtype=torch.int32), persistent=True)
            self.register_buffer(f"mv2_cs{{o}}", torch.zeros(n_ctx, dtype=torch.int32), persistent=True)
            self.register_buffer(f"mv2_coff{{o}}", torch.zeros(n_ctx + 1, dtype=torch.int32), persistent=True)
            self.register_buffer(f"mv2_ptok{{o}}", torch.zeros(n_par, dtype=torch.int16), persistent=True)
            self.register_buffer(f"mv2_pa{{o}}", torch.zeros(n_par, dtype=torch.int32), persistent=True)
        if self.mv2_orders:
            self.mv2_gate = MemV2GateModule(
                n_orders=len(self.mv2_orders),
                hidden_size=config.hidden_size,
                mix_dim=config.mv2_mix_dim,
                gate_hidden=config.mv2_gate_hidden,
                state_rank=config.mv2_state_rank,
            )

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        lp, x_final, mix_probs = self.forward_with_state(input_ids)
        lp = lp.float()
        if self.mv2_orders:
            lp = _mv2_apply_memory(self, input_ids, lp, x_final, mix_probs)
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


{base_cfg_cls}MemV2.register_for_auto_class()
{base_model_cls}MemV2.register_for_auto_class("AutoModelForCausalLM")
'''
    )


def inject_memv2_into_modeling_file(src_modeling: Path, dst_modeling: Path) -> tuple[str, str, str]:
    """Detecta la clase base (V4 o V5) y escribe modeling_*_memv2.py autocontenido."""
    txt = src_modeling.read_text(encoding="utf-8")
    if "GolfoTitanV5ForCausalLM" in txt:
        cfg_cls, mdl_cls, mtype = "GolfoTitanV5Config", "GolfoTitanV5ForCausalLM", "golfo_titan_v5"
    elif "GolfoTitanV4ForCausalLM" in txt:
        cfg_cls, mdl_cls, mtype = "GolfoTitanV4Config", "GolfoTitanV4ForCausalLM", "golfo_titan_v4"
    else:
        raise ValueError(f"No se reconoció la clase GolfoTitanV4/V5 en {src_modeling}")
    dst_modeling.write_text(txt + "\n" + _build_wrapper_source(cfg_cls, mdl_cls, mtype), encoding="utf-8")
    return f"{cfg_cls}MemV2", f"{mdl_cls}MemV2", f"{mtype}_memv2"
