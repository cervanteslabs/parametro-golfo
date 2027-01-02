"""NorMuon V4 + decoupled AdamW optimizer adapted for DPC-KAN-Picaro.

Combines:
- NorMuon V4 (PR #67 / PR #82): split QKV orthogonalization, fixed-point polish on last NS iter,
  col-wise v^-0.25 on MLP up / row-wise elsewhere, adaptive cosine-opposition momentum, 2% trust cap, Cautious WD.
- Split DPCNet DeltaProduct Q/K1/K2/V1/V2 orthogonalization (5 separate (h_a*p, d) projections!).
- Dedicated AdamW groups for SplineKAN FP32 coefficients (lr=0.003, wd=0.0, PR #89) and DPCNet recurrent gates/conv (lr=0.002, wd=0.0).
"""
from __future__ import annotations

import math
import torch


class FusedOptim:
    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_muon: float = 0.010,
        lr_tokens: float = 0.007,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0014,
        lr_spline: float = 0.003,
        lr_dpc_aux: float = 0.002,
        lr_scalar: float = 0.008,
        wd_muon: float = 0.02,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.0,
        wd_head: float = 0.1,
        ns_iters: int = 5,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 23,
        ramp: int = 781,
        decay_frac: float = 0.25,
        decay_shape: str = "sqrt",
        floor: float = 0.03,
        cautious_wd: bool = True,
    ):
        self.lr_muon = lr_muon
        self.wd_muon = wd_muon
        self.ns_iters = ns_iters
        self.normuon_power = normuon_power
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd

        cfg = model.config
        self.d_model = cfg.hidden_size
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.dpc_heads = cfg.dpc_heads
        self.head_dim = cfg.head_dim
        self.dpc_qkv_rows = 5 * cfg.dpc_heads * cfg.head_dim

        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_small_2d = (
                p.ndim != 2
                or ".canon_" in name
                or ".ffn.coeff" in name
                or ".trigram." in name
                or ".dpc.diag." in name
                or ".dpc.product.gate." in name
                or ".dpc.memory.clock." in name
                or ".dpc.memory.mix." in name
                or min(p.shape) < 32
            )
            use_muon = p.ndim == 2 and (not is_small_2d) and name.startswith("layers.")
            if use_muon:
                if name.endswith(".dpc.product.qkv.weight"):
                    role = "dpc_qkv"
                elif name.endswith(".qkv.weight"):
                    role = "qkv"
                elif ".ffn.up.weight" in name:
                    role = "up"
                else:
                    role = "std"
                self.groups.setdefault((p.shape[0], p.shape[1], role), []).append(p)
            else:
                if ".ffn.coeff" in name:
                    lr, wd = lr_spline, 0.0
                elif ".dpc." in name or ".trigram." in name:
                    wd = 0.0 if (p.ndim != 2 or ".conv." in name or ".clock." in name or ".mix." in name or ".trigram." in name or ".product.gate." in name) else 0.05
                    lr = lr_dpc_aux
                elif p.ndim != 2 or ".canon_" in name:
                    lr, wd = lr_scalar, 0.0
                elif name == "tokens.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif name in ("pairs_a.weight", "pairs_b.weight", "trigrams.weight"):
                    lr, wd = lr_pairs, wd_pairs
                else:
                    lr, wd = lr_head, wd_head
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in adam_buckets.items()],
            betas=(0.9, beta2),
            fused=is_cuda,
        )
        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        self.row_v = []
        for (m, n, role), ps in self.groups.items():
            if role == "up":
                self.row_v.append(ps[0].new_zeros(len(ps), 1, n))
            else:
                self.row_v.append(ps[0].new_zeros(len(ps), m, 1))

    def muon_flops_per_step(self) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        total = 0
        for (m, n, role), g in self.groups.items():
            if role == "qkv" and m == self.d_model + 2 * self.kv_dim:
                q_cost = 2 * ns_cost(self.d_model // 2, n, self.ns_iters) if self.d_model % 2 == 0 else ns_cost(self.d_model, n, self.ns_iters)
                total += len(g) * (q_cost + 2 * ns_cost(self.kv_dim, n, self.ns_iters))
            elif role == "dpc_qkv" and m == self.dpc_qkv_rows:
                total += len(g) * 5 * ns_cost(self.dpc_heads * self.head_dim, n, self.ns_iters)
            else:
                total += len(g) * ns_cost(m, n, self.ns_iters)
        return total

    def _ortho(self, mat: torch.Tensor) -> torch.Tensor:
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        for k_it in range(self.ns_iters):
            if k_it == self.ns_iters - 1:
                a_c, b_c, c_c = 1.875, -1.25, 0.375  # Exact fixed-point polish (PR #67)
            else:
                a_c, b_c, c_c = 3.4445, -4.775, 2.0315
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def lr_scale(self, i: int, steps: int) -> float:
        u = i / max(1, steps - 1)
        warm = min((i + 1) / max(1, self.warmup), 1.0)
        start_d = 1.0 - self.decay_frac
        if u <= start_d:
            return warm
        prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, self.decay_frac)))
        if self.decay_shape == "sqrt":
            dec = self.floor + (1.0 - self.floor) * (1.0 - math.sqrt(prog))
        elif self.decay_shape == "cosine":
            dec = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = self.floor + (1.0 - self.floor) * (1.0 - prog)
        return min(warm, dec)

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = self.lr_scale(i, steps)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_muon * scale
        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers, self.groups.items(), strict=True)):
            grad = torch.stack([p.grad for p in ps])
            # Adaptive cosine-opposition momentum (NorMuon V4, PR #67)
            dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
            denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
            mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
            buf.copy_(buf.lerp(grad, 1.0 - mom))
            upd_in = grad.lerp(buf, mom)

            if role == "qkv" and m == self.d_model + 2 * self.kv_dim:
                q_g, k_g, v_g = upd_in.split([self.d_model, self.kv_dim, self.kv_dim], dim=-2)
                if self.d_model % 2 == 0:
                    q1, q2 = q_g.chunk(2, dim=-2)
                    q_o = torch.cat((self._ortho(q1), self._ortho(q2)), dim=-2)
                else:
                    q_o = self._ortho(q_g)
                k_o = self._ortho(k_g)
                v_o = self._ortho(v_g)
                update = torch.cat((q_o, k_o, v_o), dim=-2)
            elif role == "dpc_qkv" and m == self.dpc_qkv_rows:
                # Split (L, h_a*5*p, d) into 5 separate role matrices (Q, K1, K2, V1, V2) of shape (L, h_a*p, d)
                n_l = upd_in.size(0)
                parts = upd_in.view(n_l, self.dpc_heads, 5, self.head_dim, n).permute(2, 0, 1, 3, 4)
                parts = parts.reshape(5 * n_l, self.dpc_heads * self.head_dim, n)
                ortho = self._ortho(parts).view(5, n_l, self.dpc_heads, self.head_dim, n)
                update = ortho.permute(1, 2, 0, 3, 4).reshape(n_l, m, n)
            else:
                update = self._ortho(upd_in)

            step_scale = lr * max(1.0, math.sqrt(m / n))
            rv = self.row_v[gi]
            if role == "up":
                stat = grad.square().mean(dim=-2, keepdim=True)
                floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
            else:
                stat = grad.square().mean(dim=-1, keepdim=True)
                floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
            rv.lerp_(stat, 0.05)

            target = update.norm(dim=(-2, -1), keepdim=True)
            if step_scale > 0.0:
                w_norm = torch.stack([p.detach() for p in ps]).norm(dim=(-2, -1), keepdim=True)
                limit = w_norm * (0.02 / step_scale)
                target = torch.where(limit > 0, target.minimum(limit), target)
            denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
            update = update / denom
            update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))

            if self.cautious_wd and self.wd_muon > 0.0:
                w_stack = torch.stack([p.detach() for p in ps])
                wd_mask = (update * w_stack) > 0
                wd_delta = (w_stack * wd_mask.to(w_stack.dtype)).unbind()
                torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)
            else:
                if self.wd_muon > 0.0:
                    torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)
        return lr
