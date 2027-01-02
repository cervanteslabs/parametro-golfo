"""Picaro V5 Optimizer (`PicaroV5Optim`): NorMuon + Safe Dense-Only AdEMAMix + Optional FP16 Polar Express Trunk & MLP-only NorMuon.

Derived from `optim_w7.py` (Iznardo, PR #193, Apache-2.0) with modular frontier extensions:
- Optional precision-hardened FP16 Polar Express (safety_factor=1.04, 5 steps, FP32 fallback) on 2D trunk ONLY
  (preserving proven NS-3 on the 128 narrow MoE experts).
- Optional MLP-only NorMuon variance scaling (disabling v^-0.25 scaling on QKV and attention output projections).
- Optional full-Q orthogonalization (orthogonalizing [384, 512] whole instead of 2x [192, 512]).
- Clean parameter routing for V5 head hygiene (`head_bias` -> 0.5*lr_head, wd=0), Clean-CLB (`0.25*lr_scalar, wd=0`),
  affine QK-norm, SSMax, SGFB, BoV, Memory Mosaic key-shift, and xIELU parameters.
"""
from __future__ import annotations

import math
import torch

# Exact minimax quintic Polar Express coefficients (Amsel et al., arXiv:2505.16932, l=1e-3, 5 steps)
POLAR_EXPRESS_RAW_5 = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def rescale_polar_express_coeffs(steps: int = 5, safety_factor: float = 1.04) -> tuple[tuple[float, float, float], ...]:
    s = float(safety_factor)
    s3, s5 = s**3, s**5
    return tuple(
        (a / s, b / s3, c / s5) if k < steps - 1 else (a, b, c)
        for k, (a, b, c) in enumerate(POLAR_EXPRESS_RAW_5[:steps])
    )


def lr_wsd_scale(i: int, steps: int, warmup: int, decay_frac: float, decay_shape: str, floor: float) -> float:
    u = i / max(1, steps - 1)
    warm = min((i + 1) / max(1, warmup), 1.0)
    start_d = 1.0 - decay_frac
    if u <= start_d:
        return warm
    prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, decay_frac)))
    if decay_shape == "sqrt":
        dec = floor + (1.0 - floor) * (1.0 - math.sqrt(prog))
    elif decay_shape == "cosine":
        dec = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        dec = floor + (1.0 - floor) * (1.0 - prog)
    return min(warm, dec)


def _is_sparse_hash_param(name: str) -> bool:
    return (
        name.startswith("lex_embs.")
        or (name.startswith("engrams.") and ".embs." in name)
        or name == "morph_emb.weight"
    )


def _is_value_emb_param(name: str) -> bool:
    return name.startswith("value_emb_tables.")


def _is_gate_or_router_param(name: str) -> bool:
    return (
        name.endswith("router.weight")
        or name.endswith("shared_gate.weight")
        or name.endswith(".gate_proj.weight")
        or name.endswith(".write_proj.weight")
        or name in (
            "lex_gates.weight",
            "lex_mid_gates.weight",
            "rosa_gate.weight",
            "rosa_mid_gate.weight",
            "mos_gate.weight",
        )
        or name.startswith("lex_ple_gates.")
    )


def _is_conv_or_spline_or_small_param(name: str) -> bool:
    return (
        ".canon_" in name
        or ".conv.weight" in name
        or ".spline_coeff" in name
        or ".moe_spline_coeff" in name
        or ".xielu_" in name
        or ".clb_" in name
        or "clb_out_w" in name
        or "q_norm_gamma" in name
        or "k_norm_gamma" in name
        or "ssmax_s" in name
        or "bov_gate" in name
        or "k_shift_logit" in name
        or "sgfb_" in name
    )


def split_v5_params(
    model: torch.nn.Module,
    lr_tokens: float,
    lr_pairs: float,
    lr_head: float,
    lr_scalar: float,
    wd_tokens: float,
    wd_pairs: float,
    wd_head: float,
    wd_ve: float = 0.01,
    use_ademamix: bool = False,
):
    """Route every model parameter cleanly into (muon_2d, muon_3d, dense_ademamix_groups, adam_groups)."""
    muon_2d: list[tuple[str, torch.nn.Parameter]] = []
    muon_3d: list[tuple[str, torch.nn.Parameter]] = []
    buckets: dict[tuple[float, float, bool], list[torch.nn.Parameter]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # 1) Native 3D MoE expert matrices -> NorMuon 3D (NS-3)
        if p.ndim == 3 and name.startswith("layers.") and (name.endswith(".w_up") or name.endswith(".w_down")):
            muon_3d.append((name, p))
            continue

        # 2) 2D Backbone trunk matrices -> NorMuon/Polar 2D (NS-5)
        if (
            p.ndim == 2
            and name.startswith("layers.")
            and not _is_gate_or_router_param(name)
            and not _is_conv_or_spline_or_small_param(name)
            and not name.endswith(".ple_to_v.weight")
            and min(p.shape) >= 32
        ):
            muon_2d.append((name, p))
            continue

        # 3) Non-backbone parameter classification
        if name == "head_bias":
            lr, wd, to_amix = 0.5 * lr_head, 0.0, False
        elif ".clb_" in name or name == "clb_out_w":
            lr, wd, to_amix = 0.25 * lr_scalar, 0.0, False
        elif p.ndim != 2 or _is_conv_or_spline_or_small_param(name):
            lr, wd, to_amix = lr_scalar, 0.0, False
        elif _is_sparse_hash_param(name):
            lr, wd, to_amix = lr_pairs, wd_pairs, False
        elif _is_value_emb_param(name):
            lr, wd, to_amix = lr_tokens, wd_ve, False
        elif _is_gate_or_router_param(name):
            lr, wd, to_amix = lr_head, 0.0, False
        elif name == "tokens.weight":
            lr, wd, to_amix = lr_tokens, wd_tokens, use_ademamix
        else:
            lr, wd, to_amix = lr_head, wd_head, use_ademamix

        buckets.setdefault((lr, wd, to_amix), []).append(p)

    amix_groups = [
        dict(params=g, lr=lr, peak=lr, weight_decay=wd)
        for (lr, wd, is_amix), g in buckets.items()
        if is_amix
    ]
    adam_groups = [
        dict(params=g, lr=lr, peak=lr, weight_decay=wd)
        for (lr, wd, is_amix), g in buckets.items()
        if not is_amix
    ]
    return muon_2d, muon_3d, amix_groups, adam_groups


class SafeAdEMAMixOptim:
    """Safe Dense-Only AdEMAMix (Pagliardini et al., ICLR 2025) with conservative defaults."""

    def __init__(
        self,
        param_groups: list[dict],
        beta1: float = 0.9,
        beta2: float = 0.98,
        beta3: float = 0.995,
        alpha: float = 3.0,
        eps: float = 1e-8,
        t_alpha_beta3_frac: float = 0.25,
    ):
        self.param_groups = [dict(g) for g in param_groups]
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha = alpha
        self.eps = eps
        self.t_frac = t_alpha_beta3_frac
        self.step_count = 0
        self.state: dict[int, dict[str, torch.Tensor]] = {}
        self._params_flat: list[torch.nn.Parameter] = [p for g in self.param_groups for p in g["params"]]
        for idx, p in enumerate(self._params_flat):
            self.state[idx] = {
                "m1": torch.zeros_like(p, dtype=torch.float32),
                "m2": torch.zeros_like(p, dtype=torch.float32),
                "v": torch.zeros_like(p, dtype=torch.float32),
            }

    def num_params(self) -> int:
        return sum(p.numel() for p in self._params_flat)

    def state_dict(self) -> dict:
        return {
            "step_count": self.step_count,
            "state": {
                idx: {k: v.detach().cpu() for k, v in st.items()}
                for idx, st in self.state.items()
            },
        }

    def load_state_dict(self, sd: dict, device: str):
        self.step_count = int(sd["step_count"])
        for idx, st in sd["state"].items():
            ii = int(idx)
            for k, v in st.items():
                self.state[ii][k].copy_(v.to(device))

    @torch.no_grad()
    def step(self, total_steps: int):
        self.step_count += 1
        t = self.step_count
        t_warm = max(1, int(round(total_steps * self.t_frac)))
        r = min(1.0, t / float(t_warm))
        alpha_t = self.alpha * r
        if r >= 1.0:
            beta3_t = self.beta3
        elif r <= 0.0:
            beta3_t = self.beta1
        else:
            lb1 = math.log(self.beta1)
            lb3 = math.log(self.beta3)
            beta3_t = math.exp((lb1 * lb3) / ((1.0 - r) * lb3 + r * lb1))

        bc1 = 1.0 - self.beta1**t
        bc2 = 1.0 - self.beta2**t
        inv_bc1 = 1.0 / bc1
        inv_bc2 = 1.0 / bc2
        one_m_b1 = 1.0 - self.beta1
        one_m_b2 = 1.0 - self.beta2
        one_m_b3 = 1.0 - beta3_t

        idx = 0
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            ps, gs, m1s, m2s, vs = [], [], [], [], []
            for p in g["params"]:
                st = self.state[idx]
                idx += 1
                if p.grad is None:
                    continue
                ps.append(p)
                gs.append(p.grad.float())
                m1s.append(st["m1"])
                m2s.append(st["m2"])
                vs.append(st["v"])
            if not ps:
                continue
            torch._foreach_mul_(m1s, self.beta1)
            torch._foreach_add_(m1s, gs, alpha=one_m_b1)
            torch._foreach_mul_(m2s, beta3_t)
            torch._foreach_add_(m2s, gs, alpha=one_m_b3)
            torch._foreach_mul_(vs, self.beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=one_m_b2)
            denoms = torch._foreach_sqrt(torch._foreach_mul(vs, inv_bc2))
            torch._foreach_add_(denoms, self.eps)
            nums = torch._foreach_add(torch._foreach_mul(m1s, inv_bc1), m2s, alpha=alpha_t)
            upds = torch._foreach_div(nums, denoms)
            if wd > 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            if ps[0].dtype == torch.float32:
                torch._foreach_add_(ps, upds, alpha=-lr)
            else:
                torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(upds, ps)], alpha=-lr)


class PicaroV5Optim:
    """NorMuon (2D trunk NS-5 or FP16 Polar Express + native 3D MoE NS-3) + AdamW + Safe Dense-Only AdEMAMix."""

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 64,
        lr_matrix: float = 0.0125,
        lr_tokens: float = 0.008,
        lr_pairs: float = 0.008,
        lr_head: float = 0.0016,
        lr_scalar: float = 0.006,
        wd_matrix: float = 0.025,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.03,
        wd_head: float = 0.015,
        wd_ve: float = 0.01,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        normuon_power: float = 0.25,
        use_polar_trunk: bool = False,
        use_polar_experts: bool = False,
        polar_safety: float = 1.04,
        normuon_mlp_only: bool = False,
        full_q_ortho: bool = False,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 800,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        cautious_wd: bool = True,
        use_ademamix: bool = True,
        ademamix_alpha: float = 3.0,
        ademamix_beta3: float = 0.995,
        ademamix_t_frac: float = 0.25,
    ):
        self.lr_matrix = lr_matrix
        self.wd_matrix = wd_matrix
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.normuon_power = normuon_power
        self.use_polar_trunk = bool(use_polar_trunk)
        self.use_polar_experts = bool(use_polar_experts)
        self.pe_coeffs_trunk = rescale_polar_express_coeffs(ns_iters, polar_safety)
        self.pe_coeffs_expert = rescale_polar_express_coeffs(expert_ns_iters, polar_safety)
        self.normuon_mlp_only = bool(normuon_mlp_only)
        self.full_q_ortho = bool(full_q_ortho)
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd
        self.use_ademamix = use_ademamix

        cfg = model.config
        self.d_model = cfg.hidden_size
        self.q_dim = cfg.attn_dim
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda

        muon_2d, muon_3d, amix_groups, adam_groups = split_v5_params(
            model,
            lr_tokens=lr_tokens,
            lr_pairs=lr_pairs,
            lr_head=lr_head,
            lr_scalar=lr_scalar,
            wd_tokens=wd_tokens,
            wd_pairs=wd_pairs,
            wd_head=wd_head,
            wd_ve=wd_ve,
            use_ademamix=use_ademamix,
        )
        self.ademamix = (
            SafeAdEMAMixOptim(
                amix_groups,
                beta1=0.9,
                beta2=beta2,
                beta3=ademamix_beta3,
                alpha=ademamix_alpha,
                t_alpha_beta3_frac=ademamix_t_frac,
            )
            if (use_ademamix and amix_groups)
            else None
        )
        self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, beta2), fused=is_cuda) if adam_groups else None

        # Group 2D trunk params by (m, n, role)
        self.groups_2d: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_2d:
            if name.endswith("qkv.weight"):
                role = "qkv"
            elif name.endswith("proj.weight") and ".shared_ffn." not in name:
                role = "attn_o"
            elif ".up.weight" in name:
                role = "up"
            elif ".down.weight" in name:
                role = "down"
            else:
                role = "std"
            self.groups_2d.setdefault((p.shape[0], p.shape[1], role), []).append(p)

        self.buf_2d = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups_2d.items()]
        self.rv_2d: list[torch.Tensor | None] = []
        for (m, n, role), ps in self.groups_2d.items():
            if self.normuon_mlp_only and role not in ("up", "down"):
                self.rv_2d.append(None)
            else:
                self.rv_2d.append(
                    ps[0].new_zeros(len(ps), 1, n) if role == "up" else ps[0].new_zeros(len(ps), m, 1)
                )

        # Group 3D native MoE params by (E, m, n, role)
        self.groups_3d: dict[tuple[int, int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_3d:
            role = "exp_up" if name.endswith(".w_up") else "exp_down"
            self.groups_3d.setdefault((p.shape[0], p.shape[1], p.shape[2], role), []).append(p)

        self.buf_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]
        self.rv_3d = [
            ps[0].new_zeros(len(ps) * e, 1, n) if role == "exp_up" else ps[0].new_zeros(len(ps) * e, m, 1)
            for (e, m, n, role), ps in self.groups_3d.items()
        ]
        self._ns_compiled_cache: dict[tuple[tuple[int, ...], int], object] = {}

    @staticmethod
    def _ortho_ns_impl(mat: torch.Tensor, iters: int) -> torch.Tensor:
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        for k_it in range(iters):
            if iters >= 4 and k_it == iters - 1:
                a_c, b_c, c_c = 1.875, -1.25, 0.375
            else:
                a_c, b_c, c_c = 3.4445, -4.775, 2.0315
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def total_flops(self, steps: int) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        per_step = 0
        for (m, n, role), ps in self.groups_2d.items():
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                if self.full_q_ortho:
                    q_cost = ns_cost(self.q_dim, n, self.ns_iters)
                else:
                    q_cost = 2 * ns_cost(self.q_dim // 2, n, self.ns_iters)
                per_step += len(ps) * (q_cost + 2 * ns_cost(self.kv_dim, n, self.ns_iters))
            else:
                per_step += len(ps) * ns_cost(m, n, self.ns_iters)
        for (e, m, n, _), ps in self.groups_3d.items():
            per_step += len(ps) * e * ns_cost(m, n, self.expert_ns_iters)
        if self.ademamix is not None:
            per_step += 8 * self.ademamix.num_params()
        return per_step * steps

    def _ortho_ns(self, mat: torch.Tensor, iters: int) -> torch.Tensor:
        if mat.is_cuda:
            key = (tuple(mat.shape), int(iters))
            fn = self._ns_compiled_cache.get(key)
            if fn is None:
                def _run(t, _iters=int(iters)):
                    return PicaroV5Optim._ortho_ns_impl(t, _iters)
                fn = torch.compile(_run, dynamic=False)
                self._ns_compiled_cache[key] = fn
            return fn(mat)
        return self._ortho_ns_impl(mat, iters)

    def _ortho_polar(self, mat: torch.Tensor, coeffs: tuple[tuple[float, float, float], ...] | None = None) -> torch.Tensor:
        """Precision-hardened FP16 Polar Express (safety=1.04) with exact FP32 fallback on non-finite."""
        use_c = self.pe_coeffs_trunk if coeffs is None else coeffs
        m, n = mat.shape[-2], mat.shape[-1]
        xf = mat.float()
        xf = xf / xf.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        if m > n:
            xf = xf.mT
        x = xf.to(torch.float16) if xf.is_cuda else xf
        for a_c, b_c, c_c in use_c:
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b, x, beta=a_c)
        out = x.float()
        if not torch.isfinite(out).all():
            bad = ~torch.isfinite(out).all(dim=(-2, -1))
            xr = xf[bad]
            for a_c, b_c, c_c in use_c:
                a = xr @ xr.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                xr = torch.baddbmm(xr, b, xr, beta=a_c)
            out[bad] = xr
        return out.mT if m > n else out

    def state_dict(self) -> dict:
        return {
            "kind": "picaro_v5",
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "ademamix": self.ademamix.state_dict() if self.ademamix is not None else None,
            "buf_2d": [b.detach().cpu() for b in self.buf_2d],
            "rv_2d": [None if b is None else b.detach().cpu() for b in self.rv_2d],
            "buf_3d": [b.detach().cpu() for b in self.buf_3d],
            "rv_3d": [b.detach().cpu() for b in self.rv_3d],
        }

    def load_state_dict(self, state: dict, device: str):
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])
        if self.ademamix is not None and state.get("ademamix") is not None:
            self.ademamix.load_state_dict(state["ademamix"], device)
        for dst, src in zip(self.buf_2d, state["buf_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_2d, state["rv_2d"], strict=True):
            if dst is not None and src is not None:
                dst.copy_(src.to(device))
        for dst, src in zip(self.buf_3d, state["buf_3d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_3d, state["rv_3d"], strict=True):
            dst.copy_(src.to(device))

    def _compute_update(
        self,
        grad: torch.Tensor,
        w_stack: torch.Tensor,
        buf: torch.Tensor,
        rv: torch.Tensor | None,
        role: str,
        beta: float,
        lr: float,
        iters: int,
        is_exp: bool,
    ):
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None

        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
        upd_in = grad.lerp(buf, mom)

        if is_exp:
            ortho_fn = (lambda t: self._ortho_polar(t, self.pe_coeffs_expert)) if self.use_polar_experts else (lambda t: self._ortho_ns(t, iters))
        else:
            ortho_fn = (lambda t: self._ortho_polar(t, self.pe_coeffs_trunk)) if self.use_polar_trunk else (lambda t: self._ortho_ns(t, iters))

        if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
            q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
            if self.full_q_ortho:
                q_o = ortho_fn(q_g)
            else:
                q1, q2 = q_g.chunk(2, dim=-2)
                q_o = torch.cat((ortho_fn(q1), ortho_fn(q2)), dim=-2)
            update = torch.cat((q_o, ortho_fn(k_g), ortho_fn(v_g)), dim=-2)
        else:
            update = ortho_fn(upd_in)

        step_scale = lr * max(1.0, math.sqrt(m / n))
        if rv is not None:
            if role in ("up", "exp_up"):
                stat = grad.square().mean(dim=-2, keepdim=True)
                floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
            else:
                stat = grad.square().mean(dim=-1, keepdim=True)
                floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
            new_rv = rv.lerp(stat, 0.05)
            rv.copy_(torch.where(active, new_rv, rv) if active is not None else new_rv)

            target = update.norm(dim=(-2, -1), keepdim=True)
            if step_scale > 0.0:
                w_norm = w_stack.norm(dim=(-2, -1), keepdim=True)
                limit = w_norm * (0.02 / step_scale)
                target = torch.where(limit > 0, target.minimum(limit), target)
            denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
            update = update / denom
            update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        elif step_scale > 0.0:
            # Keep exact 2% trust cap even when NorMuon scaling is disabled on QKV/attn_o
            target = update.norm(dim=(-2, -1), keepdim=True)
            w_norm = w_stack.norm(dim=(-2, -1), keepdim=True)
            limit = w_norm * (0.02 / step_scale)
            clipped = torch.where(limit > 0, target.minimum(limit), target)
            update = update * (clipped / target.clamp_min(1e-30))

        if active is not None:
            update = torch.where(active, update, torch.zeros_like(update))
        return update, step_scale, active

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)
        if self.adam is not None:
            for group in self.adam.param_groups:
                group["lr"] = group["peak"] * scale
            self.adam.step()
        if self.ademamix is not None:
            for group in self.ademamix.param_groups:
                group["lr"] = group["peak"] * scale
            self.ademamix.step(steps)

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_matrix * scale

        # 1) 2D trunk
        for buf, rv, ((_m, _n, role), ps) in zip(self.buf_2d, self.rv_2d, self.groups_2d.items(), strict=True):
            grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
            w_stack = torch.stack([p.detach() for p in ps])
            update, step_scale, _ = self._compute_update(
                grad, w_stack, buf, rv, role, beta, lr, self.ns_iters, is_exp=False
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                mask = (update * w_stack) > 0
                torch._foreach_add_(ps, (w_stack * mask.to(w_stack.dtype)).unbind(), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)

        # 2) 3D native MoE experts (always proven NS-3 + NorMuon)
        for buf, rv, ((e, _m, _n, role), ps) in zip(self.buf_3d, self.rv_3d, self.groups_3d.items(), strict=True):
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            w_stack = torch.cat([p.detach() for p in ps], dim=0)
            update, step_scale, active = self._compute_update(
                grad, w_stack, buf, rv, role, beta, lr, self.expert_ns_iters, is_exp=True
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                mask = ((update * w_stack) > 0) & active
                torch._foreach_add_(
                    ps,
                    (w_stack * mask.to(w_stack.dtype)).chunk(len(ps), dim=0),
                    alpha=-self.wd_matrix * lr,
                )
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.chunk(len(ps), dim=0), alpha=-step_scale)

        return lr
