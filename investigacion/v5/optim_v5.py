"""Optimizador Golfo-Titán v5: NorMuon Polar Express 5+1 + stride 3D + Cautious AdEMAMix + WD ramp.

Obra derivada bajo Apache-2.0 sobre `optim_v4.py` / `optim_w7.py` (`alberti-v4`, `moe128g-ns5`).
Novedades v5 (estrategia Gemini Carbon):
- `expert_ortho_stride=2` tras `step > ramp`: acumula `buf_3d` cada paso y re-ortogonaliza cada 2 pasos
  (reutilizando el último paso ortogonal amortiguado en los pasos impares), ahorrando ~9,5 PF en `ext`!
- Rampa opcional `wd_pairs` (`0.025 -> 0.045` en Vuelta 2) para frenar memorización de tablas hash.
- Cautious Weight Decay en `NorMuon` y en `SafeAdEMAMixOptim`.
"""
from __future__ import annotations

import copy
import math
import torch

POLAR_EXPRESS_5 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)
POLISH_STEP = (1.875, -1.25, 0.375)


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
        or name.endswith(".beta_proj.weight")
        or name.endswith(".gamma_proj.weight")
        or name in (
            "lex_gates.weight",
            "lex_mid_gates.weight",
            "rosa_gate.weight",
            "rosa_mid_gate.weight",
            "mos_gate.weight",
        )
        or name.startswith("lex_ple_gates.")
    )


def _is_conv_or_spline_param(name: str) -> bool:
    return (
        ".canon_" in name
        or ".conv.weight" in name
        or ".spline_coeff" in name
        or ".moe_spline_coeff" in name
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
    use_ademamix: bool = True,
):
    muon_2d: list[tuple[str, torch.nn.Parameter]] = []
    muon_3d: list[tuple[str, torch.nn.Parameter]] = []
    buckets: dict[tuple[float, float, bool, str], list[torch.nn.Parameter]] = {}
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert id(p) not in seen, f"Parámetro duplicado: {name}"
        seen.add(id(p))

        if p.ndim == 3 and name.startswith("layers.") and (name.endswith(".w_up") or name.endswith(".w_down")):
            muon_3d.append((name, p))
            continue

        if (
            p.ndim == 2
            and name.startswith("layers.")
            and not _is_gate_or_router_param(name)
            and not _is_conv_or_spline_param(name)
            and not name.endswith(".ve_proj.weight")
            and min(p.shape) >= 32
        ):
            muon_2d.append((name, p))
            continue

        if p.ndim != 2 or _is_conv_or_spline_param(name):
            lr, wd, to_amix, tag = lr_scalar, 0.0, False, "scalar"
        elif _is_sparse_hash_param(name):
            lr, wd, to_amix, tag = lr_pairs, wd_pairs, False, "pairs"
        elif _is_value_emb_param(name):
            lr, wd, to_amix, tag = lr_tokens, wd_ve, False, "ve"
        elif _is_gate_or_router_param(name):
            lr, wd, to_amix, tag = lr_head, 0.0, False, "gate"
        elif name == "tokens.weight":
            lr, wd, to_amix, tag = lr_tokens, wd_tokens, use_ademamix, "tokens"
        else:
            lr, wd, to_amix, tag = lr_head, wd_head, use_ademamix, "head"

        buckets.setdefault((lr, wd, to_amix, tag), []).append(p)

    amix_groups = [
        dict(params=g, lr=lr, peak=lr, weight_decay=wd, tag=tag)
        for (lr, wd, is_amix, tag), g in buckets.items()
        if is_amix
    ]
    adam_groups = [
        dict(params=g, lr=lr, peak=lr, weight_decay=wd, tag=tag)
        for (lr, wd, is_amix, tag), g in buckets.items()
        if not is_amix
    ]
    total_routed = (
        sum(p.numel() for _, p in muon_2d)
        + sum(p.numel() for _, p in muon_3d)
        + sum(p.numel() for g in amix_groups for p in g["params"])
        + sum(p.numel() for g in adam_groups for p in g["params"])
    )
    total_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_routed == total_model, f"Partición incompleta: {total_routed} vs {total_model}"
    return muon_2d, muon_3d, amix_groups, adam_groups


class SafeAdEMAMixOptim:
    def __init__(
        self,
        param_groups: list[dict],
        beta1: float = 0.9,
        beta2: float = 0.98,
        beta3: float = 0.995,
        alpha: float = 3.0,
        eps: float = 1e-8,
        t_alpha_beta3_frac: float = 0.25,
        cautious_wd: bool = True,
    ):
        self.param_groups = [dict(g) for g in param_groups]
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha = alpha
        self.eps = eps
        self.t_frac = t_alpha_beta3_frac
        self.cautious_wd = cautious_wd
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
                idx: {k: v.detach().cpu().clone() for k, v in st.items()}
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

        bc1 = 1.0 - self.beta1 ** t
        bc2 = 1.0 - self.beta2 ** t

        idx = 0
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            for p in g["params"]:
                st = self.state[idx]
                idx += 1
                if p.grad is None:
                    continue
                grad = p.grad.float()
                m1, m2, v = st["m1"], st["m2"], st["v"]
                m1.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
                m2.mul_(beta3_t).add_(grad, alpha=1.0 - beta3_t)
                v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
                denom = (v / bc2).sqrt_().add_(self.eps)
                upd = (m1 / bc1 + alpha_t * m2) / denom
                if wd > 0.0:
                    if self.cautious_wd:
                        mask = ((upd * p.float()) > 0).to(p.dtype)
                        p.add_(p * mask, alpha=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)


class NorMuonV5Optim:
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
        ns_iters: int = 6,
        expert_ns_iters: int = 6,
        expert_ortho_stride: int = 1,
        use_polar_express: bool = True,
        pe_safety: float = 1.01,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 600,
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
        self.ns_iters = int(ns_iters)
        self.expert_ns_iters = int(expert_ns_iters)
        self.expert_ortho_stride = max(1, int(expert_ortho_stride))
        self.use_polar_express = bool(use_polar_express)
        self.pe_safety = float(pe_safety)
        self.normuon_power = normuon_power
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
                cautious_wd=cautious_wd,
            )
            if (use_ademamix and amix_groups)
            else None
        )
        self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, beta2), fused=is_cuda) if adam_groups else None

        self.groups_2d: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_2d:
            if name.endswith("qkv.weight"):
                role = "qkv"
            elif ".up.weight" in name:
                role = "up"
            else:
                role = "std"
            self.groups_2d.setdefault((p.shape[0], p.shape[1], role), []).append(p)

        self.buf_2d = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups_2d.items()]
        self.rv_2d = [
            ps[0].new_zeros(len(ps), 1, n) if role == "up" else ps[0].new_zeros(len(ps), m, 1)
            for (m, n, role), ps in self.groups_2d.items()
        ]

        self.groups_3d: dict[tuple[int, int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in muon_3d:
            role = "exp_up" if name.endswith(".w_up") else "exp_down"
            self.groups_3d.setdefault((p.shape[0], p.shape[1], p.shape[2], role), []).append(p)

        self.buf_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]
        self.rv_3d = [
            ps[0].new_zeros(len(ps) * e, 1, n) if role == "exp_up" else ps[0].new_zeros(len(ps) * e, m, 1)
            for (e, m, n, role), ps in self.groups_3d.items()
        ]
        # Buffer para reutilizar actualización ortogonal en pasos saltados cuando expert_ortho_stride > 1
        self.last_ortho_3d = [ps[0].new_zeros(len(ps) * e, m, n) for (e, m, n, _), ps in self.groups_3d.items()]

    def set_pairs_wd(self, wd_pairs: float):
        if self.adam is None:
            return
        for g in self.adam.param_groups:
            if g.get("tag") == "pairs":
                g["weight_decay"] = float(wd_pairs)

    def _expert_ortho_steps(self, steps: int) -> int:
        if self.expert_ortho_stride <= 1:
            return steps
        # Todos los pasos durante ramp (i < ramp) + 1 de cada stride después
        n_full = min(steps, self.ramp)
        rem = max(0, steps - n_full)
        return n_full + (rem + self.expert_ortho_stride - 1) // self.expert_ortho_stride

    def total_flops(self, steps: int) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        per_step_2d = 0
        for (m, n, role), ps in self.groups_2d.items():
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_cost = 2 * ns_cost(self.q_dim // 2, n, self.ns_iters)
                per_step_2d += len(ps) * (q_cost + 2 * ns_cost(self.kv_dim, n, self.ns_iters))
            else:
                per_step_2d += len(ps) * ns_cost(m, n, self.ns_iters)

        per_step_3d = 0
        for (e, m, n, _), ps in self.groups_3d.items():
            per_step_3d += len(ps) * e * ns_cost(m, n, self.expert_ns_iters)

        amix_flops = (8 * self.ademamix.num_params() * steps) if self.ademamix is not None else 0
        return per_step_2d * steps + per_step_3d * self._expert_ortho_steps(steps) + amix_flops

    def _ortho_schedule(self, iters: int) -> list[tuple[float, float, float]]:
        if self.use_polar_express and iters >= 5:
            seq = list(POLAR_EXPRESS_5)
            for _ in range(iters - 5):
                seq.append(POLISH_STEP)
            return seq
        seq = [(3.4445, -4.775, 2.0315)] * iters
        if iters >= 5:
            seq[-1] = POLISH_STEP
        return seq

    def _ortho(self, mat: torch.Tensor, iters: int) -> torch.Tensor:
        m, n = mat.shape[-2], mat.shape[-1]
        safety = self.pe_safety if (self.use_polar_express and iters >= 5) else 1.0
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        for a_c, b_c, c_c in self._ortho_schedule(iters):
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def state_dict(self) -> dict:
        adam_sd = None
        if self.adam is not None:
            raw = self.adam.state_dict()
            adam_sd = {
                "param_groups": copy.deepcopy(raw["param_groups"]),
                "state": {
                    k: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else copy.deepcopy(sv)) for sk, sv in st.items()}
                    for k, st in raw["state"].items()
                },
            }
        return {
            "kind": "normuon_v5_pe",
            "adam": adam_sd,
            "ademamix": self.ademamix.state_dict() if self.ademamix is not None else None,
            "buf_2d": [b.detach().cpu().clone() for b in self.buf_2d],
            "rv_2d": [b.detach().cpu().clone() for b in self.rv_2d],
            "buf_3d": [b.detach().cpu().clone() for b in self.buf_3d],
            "rv_3d": [b.detach().cpu().clone() for b in self.rv_3d],
            "last_ortho_3d": [b.detach().cpu().clone() for b in self.last_ortho_3d],
        }

    def load_state_dict(self, state: dict, device: str):
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])
        if self.ademamix is not None and state.get("ademamix") is not None:
            self.ademamix.load_state_dict(state["ademamix"], device)
        for dst, src in zip(self.buf_2d, state["buf_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_2d, state["rv_2d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.buf_3d, state["buf_3d"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.rv_3d, state["rv_3d"], strict=True):
            dst.copy_(src.to(device))
        if "last_ortho_3d" in state:
            for dst, src in zip(self.last_ortho_3d, state["last_ortho_3d"], strict=True):
                dst.copy_(src.to(device))

    def _compute_normuon_update(
        self,
        grad: torch.Tensor,
        w_stack: torch.Tensor,
        buf: torch.Tensor,
        rv: torch.Tensor,
        role: str,
        beta: float,
        lr: float,
        iters: int,
        is_exp: bool,
        do_ortho: bool = True,
        cached_ortho: torch.Tensor | None = None,
    ):
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None

        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
        upd_in = grad.lerp(buf, mom)

        if do_ortho or cached_ortho is None:
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
                q1, q2 = q_g.chunk(2, dim=-2)
                q_o = torch.cat((self._ortho(q1, iters), self._ortho(q2, iters)), dim=-2)
                update = torch.cat((q_o, self._ortho(k_g, iters), self._ortho(v_g, iters)), dim=-2)
            else:
                update = self._ortho(upd_in, iters)
            if cached_ortho is not None:
                cached_ortho.copy_(torch.where(active, update, cached_ortho) if active is not None else update)
        else:
            # Paso con stride saltado: usa la última dirección ortogonal del experto (0 GEMM FLOPs de NS!)
            update = cached_ortho.clone()

        step_scale = lr * max(1.0, math.sqrt(m / n))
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

        for buf, rv, ((m, n, role), ps) in zip(self.buf_2d, self.rv_2d, self.groups_2d.items(), strict=True):
            grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
            w_stack = torch.stack([p.detach() for p in ps])
            update, step_scale, _ = self._compute_normuon_update(
                grad, w_stack, buf, rv, role, beta, lr, self.ns_iters, is_exp=False
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                wd_mask = ((update * w_stack) > 0).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).unbind(), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)

        do_ortho_3d = (self.expert_ortho_stride <= 1) or (i < self.ramp) or ((i - self.ramp) % self.expert_ortho_stride == 0)
        for buf, rv, cached, ((e, m, n, role), ps) in zip(
            self.buf_3d, self.rv_3d, self.last_ortho_3d, self.groups_3d.items(), strict=True
        ):
            grad = torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps], dim=0)
            w_stack = torch.cat([p.detach() for p in ps], dim=0)
            update, step_scale, active = self._compute_normuon_update(
                grad,
                w_stack,
                buf,
                rv,
                role,
                beta,
                lr,
                self.expert_ns_iters,
                is_exp=True,
                do_ortho=do_ortho_3d,
                cached_ortho=cached,
            )
            if self.cautious_wd and self.wd_matrix > 0.0:
                wd_mask = (((update * w_stack) > 0) & active).to(w_stack.dtype)
                torch._foreach_add_(ps, (w_stack * wd_mask).chunk(len(ps), dim=0), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.chunk(len(ps), dim=0), alpha=-step_scale)

        return lr
