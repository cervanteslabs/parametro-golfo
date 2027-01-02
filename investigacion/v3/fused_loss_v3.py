"""Entropía cruzada + calibración de logits + log-sum-exp en Triton (vocabulario 16.384).

Retiene los logits en BF16 (sin recomputar d->V en backward y sin materializar tensores
FP32 de tamaño [B, T, 16384]). Devuelve (ce, lse) en FP32 para combinar exactamente con
mezcla de copia (-logaddexp) y z-loss (lse^2), propagando gradientes exactos a logits,
calib_a y calib_b.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_ce_calib(
    x_ptr,
    y_ptr,
    a_ptr,
    b_ptr,
    lse_ptr,
    ce_ptr,
    USE_CALIB: tl.constexpr,
    V: tl.constexpr,
):
    i = tl.program_id(0)
    idx = tl.arange(0, V)
    row = x_ptr + i * V
    z = tl.load(row + idx).to(tl.float32)
    if USE_CALIB:
        a = tl.load(a_ptr).to(tl.float32)
        b = tl.load(b_ptr).to(tl.float32)
        u = a * z + b
        ls = tl.where(u >= 0.0, -tl.log(1.0 + tl.exp(-u)), u - tl.log(1.0 + tl.exp(u)))
        zp = z + ls
    else:
        zp = z

    top = tl.max(zp, 0)
    log_sum = tl.log(tl.sum(tl.exp(zp - top), 0))
    lse = top + log_sum

    target = tl.load(y_ptr + i)
    z_gold = tl.load(row + target, (target >= 0) & (target < V), other=float("nan")).to(tl.float32)
    if USE_CALIB:
        u_g = a * z_gold + b
        ls_g = tl.where(u_g >= 0.0, -tl.log(1.0 + tl.exp(-u_g)), u_g - tl.log(1.0 + tl.exp(u_g)))
        zp_gold = z_gold + ls_g
    else:
        zp_gold = z_gold

    tl.store(lse_ptr + i, lse)
    tl.store(ce_ptr + i, lse - zp_gold)


@triton.jit
def _bwd_ce_calib(
    x_ptr,
    y_ptr,
    a_ptr,
    b_ptr,
    lse_ptr,
    g_ce_ptr,
    g_lse_ptr,
    dx_ptr,
    da_row_ptr,
    db_row_ptr,
    USE_CALIB: tl.constexpr,
    V: tl.constexpr,
):
    i = tl.program_id(0)
    idx = tl.arange(0, V)
    row = x_ptr + i * V
    z = tl.load(row + idx).to(tl.float32)
    if USE_CALIB:
        a = tl.load(a_ptr).to(tl.float32)
        b = tl.load(b_ptr).to(tl.float32)
        u = a * z + b
        ls = tl.where(u >= 0.0, -tl.log(1.0 + tl.exp(-u)), u - tl.log(1.0 + tl.exp(u)))
        zp = z + ls
        sig_neg_u = tl.where(u >= 0.0, tl.exp(-u) / (1.0 + tl.exp(-u)), 1.0 / (1.0 + tl.exp(u)))
    else:
        zp = z

    lse = tl.load(lse_ptr + i)
    prob = tl.exp(zp - lse)
    gold = tl.load(y_ptr + i)
    g_ce = tl.load(g_ce_ptr + i)
    g_lse = tl.load(g_lse_ptr + i)

    d_zp = g_ce * (prob - (idx == gold).to(tl.float32)) + g_lse * prob

    if USE_CALIB:
        d_z = d_zp * (1.0 + a * sig_neg_u)
        d_u = d_zp * sig_neg_u
        tl.store(da_row_ptr + i, tl.sum(d_u * z, 0))
        tl.store(db_row_ptr + i, tl.sum(d_u, 0))
    else:
        d_z = d_zp

    tl.store(dx_ptr + i * V + idx, d_z)


class _FusedCECalib(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, calib_a: torch.Tensor | None, calib_b: torch.Tensor | None):
        vsize = logits.size(-1)
        if logits.shape[:-1] != targets.shape or vsize != 16384 or not logits.is_contiguous():
            raise ValueError("Se requieren logits contiguos con última dimensión 16.384.")
        use_calib = calib_a is not None and calib_b is not None
        targets_c = targets.contiguous()
        n_rows = targets_c.numel()
        ce = torch.empty(targets_c.shape, device=logits.device, dtype=torch.float32)
        lse = torch.empty_like(ce)
        if use_calib:
            a_buf = calib_a.detach().float().contiguous()
            b_buf = calib_b.detach().float().contiguous()
        else:
            a_buf = ce
            b_buf = ce
        _fwd_ce_calib[(n_rows,)](logits, targets_c, a_buf, b_buf, lse, ce, use_calib, vsize, num_warps=8)
        ctx.use_calib = use_calib
        ctx.save_for_backward(logits, targets_c, lse, a_buf, b_buf)
        return ce, lse

    @staticmethod
    def backward(ctx, grad_ce: torch.Tensor, grad_lse: torch.Tensor):
        logits, targets_c, lse, a_buf, b_buf = ctx.saved_tensors
        n_rows = targets_c.numel()
        vsize = logits.size(-1)
        g_ce = torch.zeros_like(lse) if grad_ce is None else grad_ce.contiguous().float()
        g_lse = torch.zeros_like(lse) if grad_lse is None else grad_lse.contiguous().float()
        dx = torch.empty_like(logits)
        if ctx.use_calib:
            da_row = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
            db_row = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
        else:
            da_row = g_ce
            db_row = g_ce
        _bwd_ce_calib[(n_rows,)](
            logits, targets_c, a_buf, b_buf, lse, g_ce, g_lse, dx, da_row, db_row,
            ctx.use_calib, vsize, num_warps=8,
        )
        if ctx.use_calib:
            return dx, None, da_row.sum(), db_row.sum()
        return dx, None, None, None


def fused_ce_calib(
    logits: torch.Tensor,
    targets: torch.Tensor,
    calib_a: torch.Tensor | None = None,
    calib_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula (ce, lse) en FP32 desde logits BF16/FP32 contiguos de 16.384 columnas."""
    return _FusedCECalib.apply(logits, targets, calib_a, calib_b)
