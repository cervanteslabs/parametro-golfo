"""Optimizador Golfo-Titán v3: NorMuon V5 (Polar Express 5-step + NS-3 expertos) + AdEMAMix / AdamW.

Atribuciones Apache-2.0:
- NorMuon V4/V5 con expertos 3D contiguos y WD cauteloso (Generación del 27 / Cauce Léxico / Golfo-Fusión).
- Polar Express 5-step (Amsel et al., 2025) y AdEMAMix en parámetros no-Muon (Pagliardini et al., ICLR 2025;
  PR #138 Stack2 @DAG00DAG33: −3,9 mBPB ponderados / −5,2 mBPB en euskera a 0 GEMM FLOPs).

Garantías:
- Auditoría explícita de TODOS los parámetros por nombre (error si aparece un parámetro no clasificado).
- WD == 0.0 verificado sobre todos los splines, Canon, puertas, routers, calibración, escalares y tablas léxicas.
- Toggle limpio `use_ademamix=True/False` para ablaciones de una sola variable.
- Reanudación exacta preservando m1, m2, v, contadores de paso, momentos NorMuon y estadísticas de fila.
"""
from __future__ import annotations

import math
import torch

# Coeficientes óptimos Polar Express 5-step (Amsel et al., 2025)
POLAR_EXPRESS_5 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

ZERO_WD_EXACT = frozenset({
    "lag", "lag2", "char_ng_scale",
    "rosa_scale", "rosa_mid_scale", "unet_scales",
    "attnres_q", "attnres_gamma",
    "post_engram.gate_bias", "post_engram.dw_conv.weight",
    "ptr_log_temp", "ptr_dist_bias", "ptr_freq_scale", "ptr_lex_bias_h",
    "suf_recency", "suf56_log_w", "suf_discount_raw", "calib_a", "calib_b",
})
ZERO_WD_SUBSTR = (
    "spline_coeff", "canon_", ".mix", ".gain", ".gate", ".v_lambda",
    "rosa_gate.weight", "rosa_mid_gate.weight", "router_stats.weight",
    "lex_gates_", "lex_ple_gates.", "shared_gate.weight",
)
LEX_TABLE_PREFIXES = (
    "lex_embs.", "morph_suf2.", "morph_suf3.", "morph_suf4.", "morph_pre3.",
    "post_engram.embs.", "char_ng_emb.",
)
HEAD_WD_EXACT = frozenset({
    "tokens_proj.weight", "head.weight", "mos_down.weight", "mos_up.weight",
    "pointer.weight", "pointer_mid.weight",
    "lex_proj_0.weight", "lex_ple_down.weight",
    "post_engram.w_k.weight", "post_engram.w_v.weight",
    "char_ng_proj.weight",
})
HEAD_ZERO_WD_EXACT = frozenset({"gate.weight"})


class _AdEMAMixEngine:
    """AdEMAMix vectorizado por grupos (Pagliardini et al., ICLR 2025): m1 rápido + α(t)·m2 lento."""

    def __init__(
        self,
        groups: list[dict],
        beta1: float = 0.9,
        beta2: float = 0.96,
        beta3: float = 0.999,
        alpha: float = 5.0,
        warmup_steps: int = 3750,
        eps: float = 1e-8,
    ):
        self.param_groups = groups
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.alpha = alpha
        self.warmup_steps = max(1, int(warmup_steps))
        self.eps = eps
        self.step_count = 0

        # Preasignar estados FP32 por grupo manteniendo orden determinista
        self.m1: list[list[torch.Tensor]] = []
        self.m2: list[list[torch.Tensor]] = []
        self.v: list[list[torch.Tensor]] = []
        for g in self.param_groups:
            ps = g["params"]
            self.m1.append([torch.zeros_like(p, dtype=torch.float32) for p in ps])
            self.m2.append([torch.zeros_like(p, dtype=torch.float32) for p in ps])
            self.v.append([torch.zeros_like(p, dtype=torch.float32) for p in ps])

    def _schedules(self, step_idx_0: int) -> tuple[float, float]:
        t = min(1.0, (step_idx_0 + 1) / float(self.warmup_steps))
        alpha_t = t * self.alpha
        log_b1 = math.log(self.beta1)
        log_b3 = math.log(self.beta3)
        beta3_t = math.exp((1.0 - t) * log_b1 + t * log_b3)
        return alpha_t, beta3_t

    @torch.no_grad()
    def step(self) -> None:
        step_idx_0 = self.step_count
        self.step_count += 1
        t_step = self.step_count
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** t_step
        bc2 = 1.0 - b2 ** t_step
        inv_bc1 = 1.0 / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        alpha_t, b3_t = self._schedules(step_idx_0)

        for gi, grp in enumerate(self.param_groups):
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            ps = grp["params"]
            m1s, m2s, vs = self.m1[gi], self.m2[gi], self.v[gi]
            for p, m1, m2, v in zip(ps, m1s, m2s, vs, strict=True):
                g = p.grad
                if g is None:
                    continue
                gf = g if g.dtype == torch.float32 else g.float()
                m1.mul_(b1).add_(gf, alpha=1.0 - b1)
                m2.mul_(b3_t).add_(gf, alpha=1.0 - b3_t)
                v.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
                # num = m1 / bc1 + alpha_t * m2
                num = m1.mul(inv_bc1).add_(m2, alpha=alpha_t)
                upd = num.div_(denom)
                p.data.add_(upd if p.dtype == torch.float32 else upd.to(p.dtype), alpha=-lr)

    def state_dict(self) -> dict:
        return {
            "step_count": self.step_count,
            "m1": [[t.detach().cpu().clone() for t in g] for g in self.m1],
            "m2": [[t.detach().cpu().clone() for t in g] for g in self.m2],
            "v": [[t.detach().cpu().clone() for t in g] for g in self.v],
        }

    def load_state_dict(self, state: dict, device: str | torch.device | None = None) -> None:
        self.step_count = int(state["step_count"])
        for dst_groups, src_groups in ((self.m1, state["m1"]), (self.m2, state["m2"]), (self.v, state["v"])):
            for dg, sg in zip(dst_groups, src_groups, strict=True):
                for dt, st in zip(dg, sg, strict=True):
                    dt.copy_(st.to(dt.device if device is None else device))


class TitanOptim:
    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 128,
        total_steps: int = 15000,
        lr_muon: float = 0.016,
        lr_tokens: float = 0.009,
        lr_lex: float = 0.008,
        lr_head: float = 0.0018,
        lr_scalar: float = 0.006,
        wd_muon: float = 0.02,
        wd_tokens: float = 0.0,
        wd_lex: float = 0.0,
        wd_head: float = 0.02,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        use_polar_express: bool = True,
        normuon_power: float = 0.25,
        cautious_wd: bool = True,
        use_ademamix: bool = True,
        ademamix_dense_only: bool = True,
        ademamix_alpha: float = 4.0,
        ademamix_beta3: float = 0.999,
        ademamix_warmup_frac: float = 0.25,
        ademamix_auto_beta3: bool = False,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 8,
        ramp: int = 500,
        decay_frac: float = 0.40,
        decay_shape: str = "sqrt",
        floor: float = 0.005,
        expert_chunk: int = 16,
    ):
        self.lr_muon = lr_muon
        self.wd_muon = wd_muon
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.use_polar_express = use_polar_express
        self.normuon_power = normuon_power
        self.cautious_wd = cautious_wd
        self.use_ademamix = use_ademamix
        self.ademamix_dense_only = ademamix_dense_only
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.expert_chunk = expert_chunk

        cfg = getattr(model, "config", None)
        self.d_model = getattr(cfg, "hidden_size", 320)
        cfg_attn = getattr(cfg, "attn_dim", 0)
        self.q_dim = cfg_attn if cfg_attn > 0 else self.d_model
        self.kv_dim = getattr(cfg, "num_kv_heads", 2) * getattr(cfg, "head_dim", 64)

        self.trunk_groups: dict[tuple[int, int, str], list[tuple[str, torch.nn.Parameter]]] = {}
        self.expert_params: list[tuple[str, str, torch.nn.Parameter]] = []
        dense_adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        sparse_adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        self.param_audit: dict[str, dict[str, object]] = {}
        self.ademamix_numel = 0
        self.non_muon_numel = 0

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 3 and name.startswith("layers.") and name.endswith((".w_up", ".w_down")):
                role = "exp_up" if name.endswith(".w_up") else "exp_down"
                self.expert_params.append((name, role, p))
                self.param_audit[name] = {
                    "opt": "normuon_3d", "role": role, "lr": lr_muon, "wd": wd_muon, "shape": list(p.shape),
                }
            elif p.ndim == 2 and name.startswith("layers.") and not (
                name.endswith("router.weight")
                or name.endswith("shared_gate.weight")
                or "canon_" in name
                or "spline_coeff" in name
                or min(p.shape) < 32
            ):
                if name.endswith("qkv.weight"):
                    role = "qkv"
                elif ".up.weight" in name:
                    role = "up"
                else:
                    role = "std"
                self.trunk_groups.setdefault((p.shape[0], p.shape[1], role), []).append((name, p))
                self.param_audit[name] = {
                    "opt": "normuon_2d", "role": role, "lr": lr_muon, "wd": wd_muon, "shape": list(p.shape),
                }
            else:
                if name in ZERO_WD_EXACT or any(s in name for s in ZERO_WD_SUBSTR) or p.ndim != 2:
                    is_gate_2d = p.ndim == 2 and (
                        "lex_gates_" in name
                        or "lex_ple_gates." in name
                        or "rosa_gate" in name
                        or "rosa_mid_gate" in name
                        or "router_stats" in name
                        or "shared_gate" in name
                    )
                    lr = lr_head if is_gate_2d else lr_scalar
                    wd, tag = 0.0, ("gate_zero_wd" if is_gate_2d else "scalar_zero_wd")
                elif name == "tokens.weight":
                    lr, wd, tag = lr_tokens, wd_tokens, "tokens"
                elif name.startswith(LEX_TABLE_PREFIXES):
                    lr, wd, tag = lr_lex, wd_lex, "lex_tables"
                elif name.endswith("router.weight") or name in HEAD_ZERO_WD_EXACT:
                    lr, wd, tag = lr_head, 0.0, "router_zero_wd"
                elif name in HEAD_WD_EXACT or name.startswith("lex_ple_ups."):
                    lr, wd, tag = lr_head, wd_head, "head_proj"
                else:
                    raise ValueError(f"Parámetro sin regla explícita en TitanOptim: {name} {tuple(p.shape)}")
                is_sparse_tbl = name.startswith(LEX_TABLE_PREFIXES)
                use_am_here = use_ademamix and (not (ademamix_dense_only and is_sparse_tbl))
                if use_am_here:
                    dense_adam_buckets.setdefault((lr, wd), []).append(p)
                    self.ademamix_numel += p.numel()
                else:
                    sparse_adam_buckets.setdefault((lr, wd), []).append(p)
                self.non_muon_numel += p.numel()
                self.param_audit[name] = {
                    "opt": "ademamix" if use_am_here else "adamw",
                    "role": tag, "lr": lr, "wd": wd, "shape": list(p.shape),
                }

        # Auditoría defensiva de WD == 0.0 en splines, canon, routers y tablas léxicas
        for name, info in self.param_audit.items():
            must_zero = (
                "spline_coeff" in name
                or "canon_" in name
                or "dw_conv" in name
                or name.endswith("router.weight")
                or name.startswith(LEX_TABLE_PREFIXES)
            )
            if must_zero and info["wd"] != 0.0:
                raise AssertionError(f"{name} no tiene wd=0.0: {info}")

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        dense_groups = [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in dense_adam_buckets.items()]
        sparse_groups = [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in sparse_adam_buckets.items()]
        if use_ademamix and dense_groups:
            eff_b3 = min(ademamix_beta3, max(0.95, 1.0 - 15.0 / max(1, total_steps))) if ademamix_auto_beta3 else ademamix_beta3
            self.ademamix_beta3_eff = eff_b3
            self.adam = _AdEMAMixEngine(
                dense_groups,
                beta1=0.9,
                beta2=beta2,
                beta3=eff_b3,
                alpha=ademamix_alpha,
                warmup_steps=max(1, int(round(ademamix_warmup_frac * total_steps))),
            )
            self.sparse_adam = (
                torch.optim.AdamW(sparse_groups, betas=(0.9, beta2), fused=is_cuda) if sparse_groups else None
            )
        else:
            self.ademamix_beta3_eff = 0.0
            all_groups = dense_groups + sparse_groups
            self.adam = torch.optim.AdamW(all_groups, betas=(0.9, beta2), fused=is_cuda)
            self.sparse_adam = None

        self.trunk_bufs: list[torch.Tensor] = []
        self.trunk_rv: list[torch.Tensor] = []
        for (m, n, role), items in self.trunk_groups.items():
            p0 = items[0][1]
            self.trunk_bufs.append(p0.new_zeros(len(items), m, n, dtype=torch.float32))
            if role == "up":
                self.trunk_rv.append(p0.new_zeros(len(items), 1, n, dtype=torch.float32))
            else:
                self.trunk_rv.append(p0.new_zeros(len(items), m, 1, dtype=torch.float32))

        self.exp_bufs: list[torch.Tensor] = []
        self.exp_rv: list[torch.Tensor] = []
        for _, role, p in self.expert_params:
            e, m, n = p.shape
            self.exp_bufs.append(p.new_zeros(e, m, n, dtype=torch.float32))
            if role == "exp_up":
                self.exp_rv.append(p.new_zeros(e, 1, n, dtype=torch.float32))
            else:
                self.exp_rv.append(p.new_zeros(e, m, 1, dtype=torch.float32))

    @staticmethod
    def _ns_cost(m: int, n: int, iters: int) -> int:
        a, b = sorted((m, n))
        return 2 * iters * (a * a) * (2 * b + a)

    def muon_flops_per_step(self) -> tuple[int, int]:
        trunk = 0
        for (m, n, role), items in self.trunk_groups.items():
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_cost = 2 * self._ns_cost(self.q_dim // 2, n, self.ns_iters) if self.q_dim % 2 == 0 else self._ns_cost(self.q_dim, n, self.ns_iters)
                trunk += len(items) * (q_cost + 2 * self._ns_cost(self.kv_dim, n, self.ns_iters))
            else:
                trunk += len(items) * self._ns_cost(m, n, self.ns_iters)
        experts = 0
        for _, _, p in self.expert_params:
            e, m, n = p.shape
            experts += e * self._ns_cost(m, n, self.expert_ns_iters)
        return trunk, experts

    def ademamix_extra_flops_per_step(self) -> int:
        return (5 * self.ademamix_numel) if self.use_ademamix else 0

    def state_dict(self) -> dict:
        import copy
        adam_sd = self.adam.state_dict()
        if not isinstance(self.adam, _AdEMAMixEngine):
            adam_sd = copy.deepcopy(adam_sd)
        sparse_sd = copy.deepcopy(self.sparse_adam.state_dict()) if self.sparse_adam is not None else None
        return {
            "adam": adam_sd,
            "sparse_adam": sparse_sd,
            "trunk_bufs": [b.detach().cpu().clone() for b in self.trunk_bufs],
            "trunk_rv": [b.detach().cpu().clone() for b in self.trunk_rv],
            "exp_bufs": [b.detach().cpu().clone() for b in self.exp_bufs],
            "exp_rv": [b.detach().cpu().clone() for b in self.exp_rv],
        }

    def load_state_dict(self, state: dict, device: str | torch.device | None = None) -> None:
        if isinstance(self.adam, _AdEMAMixEngine):
            self.adam.load_state_dict(state["adam"], device=device)
        else:
            self.adam.load_state_dict(state["adam"])
        if self.sparse_adam is not None and state.get("sparse_adam") is not None:
            self.sparse_adam.load_state_dict(state["sparse_adam"])
        for dst, src in (
            (self.trunk_bufs, state["trunk_bufs"]),
            (self.trunk_rv, state["trunk_rv"]),
            (self.exp_bufs, state["exp_bufs"]),
            (self.exp_rv, state["exp_rv"]),
        ):
            for d_t, s_t in zip(dst, src, strict=True):
                d_t.copy_(s_t.to(d_t.device if device is None else device))

    def _ortho(self, mat: torch.Tensor, iters: int, refine: bool) -> torch.Tensor:
        m, n = mat.shape[-2], mat.shape[-1]
        use_pe = self.use_polar_express and refine and iters == 5
        norm = mat.norm(dim=(-2, -1), keepdim=True)
        x = mat / (norm * (1.02 if use_pe else 1.0) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        if use_pe:
            for a_c, b_c, c_c in POLAR_EXPRESS_5:
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        else:
            for k_it in range(iters):
                if refine and k_it == iters - 1:
                    a_c, b_c, c_c = 1.875, -1.25, 0.375
                else:
                    a_c, b_c, c_c = 3.4445, -4.775, 2.0315
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def _normuon_update(
        self,
        grad: torch.Tensor,
        w: torch.Tensor,
        buf: torch.Tensor,
        rv: torch.Tensor,
        role: str,
        beta: float,
        lr: float,
        iters: int,
        refine: bool,
        freeze_inactive: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        m, n = grad.shape[-2], grad.shape[-1]
        active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if freeze_inactive else None

        dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
        denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
        mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
        new_buf = buf.lerp(grad, 1.0 - mom)
        if active is not None:
            buf.copy_(torch.where(active, new_buf, buf))
        else:
            buf.copy_(new_buf)
        upd_in = grad.lerp(buf, mom)

        if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
            q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
            if self.q_dim % 2 == 0:
                q1, q2 = q_g.chunk(2, dim=-2)
                q_o = torch.cat((self._ortho(q1, iters, refine), self._ortho(q2, iters, refine)), dim=-2)
            else:
                q_o = self._ortho(q_g, iters, refine)
            update = torch.cat((q_o, self._ortho(k_g, iters, refine), self._ortho(v_g, iters, refine)), dim=-2)
        else:
            update = self._ortho(upd_in, iters, refine)

        step_scale = lr * max(1.0, math.sqrt(m / n))
        if role in ("up", "exp_up"):
            stat = grad.square().mean(dim=-2, keepdim=True)
            floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
        else:
            stat = grad.square().mean(dim=-1, keepdim=True)
            floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
        new_rv = rv.lerp(stat, 0.05)
        if active is not None:
            rv.copy_(torch.where(active, new_rv, rv))
        else:
            rv.copy_(new_rv)

        target = update.norm(dim=(-2, -1), keepdim=True)
        if step_scale > 0.0:
            w_norm = w.norm(dim=(-2, -1), keepdim=True)
            limit = w_norm * (0.02 / step_scale)
            target = torch.where(limit > 0, target.minimum(limit), target)
        denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
        update = update / denom
        update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        if active is not None:
            update = torch.where(active, update, torch.zeros_like(update))
        return update, active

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
        if self.sparse_adam is not None:
            for group in self.sparse_adam.param_groups:
                group["lr"] = group["peak"] * scale
            self.sparse_adam.step()

        beta = min(0.95, 0.85 + 0.10 * (i / max(1, self.ramp)))
        lr = self.lr_muon * scale

        for buf, rv, ((m, n, role), items) in zip(self.trunk_bufs, self.trunk_rv, self.trunk_groups.items(), strict=True):
            ps = [p for _, p in items]
            grad = torch.stack([p.grad.float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in ps])
            w_stack = torch.stack([p.detach().float() for p in ps])
            update, _ = self._normuon_update(grad, w_stack, buf, rv, role, beta, lr, self.ns_iters, True, False)
            step_scale = lr * max(1.0, math.sqrt(m / n))
            if self.cautious_wd and self.wd_muon > 0.0:
                wd_mask = (update * w_stack) > 0
                wd_delta = (w_stack * wd_mask.to(w_stack.dtype)).unbind()
                torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
            elif self.wd_muon > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)

        for buf, rv, (_, role, p) in zip(self.exp_bufs, self.exp_rv, self.expert_params, strict=True):
            e, m, n = p.shape
            step_scale = lr * max(1.0, math.sqrt(m / n))
            g_full = p.grad if p.grad is not None else torch.zeros_like(p)
            for c0 in range(0, e, self.expert_chunk):
                c1 = min(e, c0 + self.expert_chunk)
                g_c = g_full[c0:c1].float()
                w_c = p.data[c0:c1].float()
                upd_c, act_c = self._normuon_update(
                    g_c, w_c, buf[c0:c1], rv[c0:c1], role, beta, lr,
                    self.expert_ns_iters, False, True,
                )
                if self.cautious_wd and self.wd_muon > 0.0:
                    wd_mask = ((upd_c * w_c) > 0) & act_c
                    p.data[c0:c1].add_(w_c.to(p.dtype) * wd_mask.to(p.dtype), alpha=-self.wd_muon * lr)
                elif self.wd_muon > 0.0:
                    p.data[c0:c1].add_(w_c.to(p.dtype) * act_c.to(p.dtype), alpha=-self.wd_muon * lr)
                p.data[c0:c1].add_(upd_c.to(p.dtype), alpha=-step_scale)
        return lr
