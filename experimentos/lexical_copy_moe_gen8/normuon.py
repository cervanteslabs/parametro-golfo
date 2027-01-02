"""Optimizador NorMuon + DenseAdEMAMix + AdamW en PyTorch estandar para LexicalCopyMoE Gen-8.

Particion exacta de parametros de `lexical-copy-moe-gen8` (`gen8_m2_clean_full_s101`):
- `embed_tokens` -> DenseAdEMAMix (`embed_lr=0.009`, `embed_wd=0.0`).
- `lm_head` y proyecciones 2D auxiliares (`lexical_proj`, `lex_mid_proj`, `lex_ple_down`,
  `lex_ple_ups`, `engram_modules.`, `morph_proj`, `copy_q`, `copy_k`) -> DenseAdEMAMix (`head_lr=0.0018`, `head_wd=0.02`).
- Tablas hash/dispersas (`lex_tables`, `engram_modules.*.tables`, `morph_embs`) -> AdamW (`lex_lr=0.008`, `lex_wd=0.03`).
- `gate_weight` y gates delgados (`lex_gates`, `lex_ple_gates`, `rosa*_gate`, `shared_gate`,
  `morph_gate`, `engram_modules.*.gate`, `gate_proj`) -> AdamW (`router_lr=0.0015`, `wd=0.0`).
- Normas, splines, convs, biases, `readout_skip` y escalares de copia/sufijo/calibracion -> AdamW (`norm_lr=0.0015`, `wd=0.0`).
- Matrices 2D ocultas (`wqkv` dividida en Q/K/V, `o_proj`, `attn_gate`, `shared.w_up`, `shared.w_down`)
  -> NorMuon (`NS=5`, `muon_lr=0.016`, `CWD=0.02`).
- Expertos 3D MoE (`w_up`, `w_down`) -> NorMuon por experto (`NS=5`, `muon_lr=0.016`, `CWD=0.02`).
"""

from __future__ import annotations

import math

import torch
from torch import nn


def ns_matrix_flops(rows: int, cols: int, steps: int = 5) -> int:
    """FLOPs matriciales de Newton-Schulz quintico para una matriz (rows, cols)."""
    m = min(rows, cols)
    n = max(rows, cols)
    return int(steps * (4 * m * m * n + 2 * m * m * m))


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Ortogonalizacion aproximada por Newton-Schulz quintico en BF16."""
    if grad.ndim != 2:
        raise ValueError(f"Se esperaba una matriz 2D, se recibio {tuple(grad.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.bfloat16()
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a, alpha=1.0)
    if transposed:
        x = x.T
    return x


class DenseAdEMAMix(torch.optim.Optimizer):
    """AdEMAMix (Pagliardini et al., 2024) en PyTorch estandar para pesos densos 2D."""

    def __init__(
        self,
        params,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.995),
        alpha: float = 1.0,
        eps: float = 1e-8,
        t_alpha_beta3: int = 2000,
    ) -> None:
        defaults = dict(
            lr=1e-3,
            initial_lr=1e-3,
            weight_decay=0.0,
            betas=tuple(float(b) for b in betas),
            alpha=float(alpha),
            eps=float(eps),
            t_alpha_beta3=int(t_alpha_beta3),
        )
        super().__init__(params, defaults)
        for g in self.param_groups:
            g.setdefault("initial_lr", g["lr"])

    @staticmethod
    def _warmup_coeffs(
        step_val: int, beta1: float, beta3_cfg: float, alpha_cfg: float, t_warm: int
    ) -> tuple[float, float]:
        if t_warm <= 0 or step_val >= t_warm:
            return alpha_cfg, beta3_cfg
        frac = step_val / float(t_warm)
        alpha_t = frac * alpha_cfg
        if beta3_cfg <= beta1:
            return alpha_t, beta3_cfg
        ln_b1 = math.log(beta1)
        ln_b3 = math.log(beta3_cfg)
        beta3_t = math.exp((ln_b1 * ln_b3) / ((1.0 - frac) * ln_b3 + frac * ln_b1))
        return alpha_t, min(beta3_t, beta3_cfg)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2, beta3_cfg = group["betas"]
            alpha_cfg = float(group["alpha"])
            eps = float(group["eps"])
            t_warm = int(group["t_alpha_beta3"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m1"] = torch.zeros_like(p, dtype=torch.float32)
                    st["m2"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                sv = int(st["step"])
                g = p.grad.float()
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                alpha_t, beta3_t = self._warmup_coeffs(sv, beta1, beta3_cfg, alpha_cfg, t_warm)
                bc1 = 1.0 - (beta1**sv)
                bc2 = 1.0 - (beta2**sv)
                m1, m2, v = st["m1"], st["m2"], st["v"]
                m1.mul_(beta1).add_(g, alpha=1.0 - beta1)
                m2.mul_(beta3_t).add_(g, alpha=1.0 - beta3_t)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                u = (m1 / bc1 + alpha_t * m2) / (v.sqrt() / (bc2**0.5) + eps)
                p.add_(u.to(p.dtype), alpha=-lr)
        return loss


class NorMuonAdamW(torch.optim.Optimizer):
    """NorMuon (con Cautious Weight Decay) + DenseAdEMAMix + AdamW en PyTorch estandar."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.016,
        muon_wd: float = 0.02,
        embed_lr: float = 0.009,
        embed_wd: float = 0.0,
        lex_lr: float = 0.008,
        lex_wd: float = 0.03,
        head_lr: float = 0.0018,
        head_wd: float = 0.02,
        norm_lr: float = 0.0015,
        router_lr: float = 0.0015,
        momentum: float = 0.95,
        nesterov: bool = True,
        beta2: float = 0.95,
        ns_steps: int = 5,
        expert_ns_steps: int = 3,
        betas: tuple[float, float] = (0.9, 0.95),
        use_cwd: bool = True,
        split_qkv: bool = True,
        decoupled_clip: bool = True,
        use_ademamix_dense: bool = True,
        ademamix_alpha: float = 1.0,
        ademamix_beta2: float = 0.999,
        ademamix_beta3: float = 0.995,
        ademamix_t_warmup: int = 2000,
    ) -> None:
        self.base_muon_lr = float(muon_lr)
        self.muon_wd = float(muon_wd)
        self.embed_lr = float(embed_lr)
        self.embed_wd = float(embed_wd)
        self.lex_lr = float(lex_lr)
        self.lex_wd = float(lex_wd)
        self.head_lr = float(head_lr)
        self.head_wd = float(head_wd)
        self.norm_lr = float(norm_lr)
        self.router_lr = float(router_lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.beta2 = float(beta2)
        self.ns_steps = int(ns_steps)
        self.expert_ns_steps = int(expert_ns_steps)
        self.use_cwd = bool(use_cwd)
        self.split_qkv = bool(split_qkv)
        self.decoupled_clip = bool(decoupled_clip)
        self.use_ademamix_dense = bool(use_ademamix_dense)
        self.lr_scale = 1.0

        cfg = getattr(model, "cfg", None)
        if cfg is not None and hasattr(cfg, "num_attention_heads"):
            hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
            n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
            self.qkv_splits: tuple[int, int, int] | None = (
                cfg.num_attention_heads * hd,
                n_kv * hd,
                n_kv * hd,
            )
        else:
            self.qkv_splits = None

        self.muon_2d: list[tuple[str, nn.Parameter]] = []
        self.muon_3d: list[tuple[str, nn.Parameter]] = []
        self.embed_params: list[nn.Parameter] = []
        self.lex_table_params: list[nn.Parameter] = []
        self.head_params: list[nn.Parameter] = []
        self.router_params: list[nn.Parameter] = []
        self.nodecay_params: list[nn.Parameter] = []

        head_proj_tokens = (
            "lexical_proj",
            "lex_mid_proj",
            "lex_ple_down",
            "lex_ple_ups",
            "engram_modules.",
            "morph_proj",
            "copy_q",
            "copy_k",
        )
        thin_gate_tokens = (
            "gate_proj",
            "lex_gates",
            "lex_mid_gate",
            "lex_ple_gates",
            "rosa0_gate",
            "rosa_mid_gate",
            "shared_gate",
            "morph_gate",
        )
        nodecay_tokens = (
            "conv.weight",
            "spline_coeff",
            "canon_",
            "unet_gates",
            "readout_skip",
            "lag1_scale",
            "lag2_scale",
            "copy_temp",
            "copy_dist_bias",
            "copy_freq_scale",
            "copy_null_logit",
            "copy_lex_bias",
            "suffix_",
            "suffix5_",
            "calib_",
        )

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "embed_tokens" in name:
                self.embed_params.append(p)
            elif (
                "bigram_table" in name
                or "trigram_table" in name
                or "lex_tables" in name
                or ".tables." in name
                or "morph_embs" in name
            ):
                self.lex_table_params.append(p)
            elif (
                "gate_weight" in name
                or ".gate.weight" in name
                or ("router" in name and p.ndim >= 2)
                or any(t in name for t in thin_gate_tokens)
                or (".gate." in name and "engram_modules." in name)
            ):
                self.router_params.append(p)
            elif p.ndim < 2 or any(t in name for t in nodecay_tokens):
                self.nodecay_params.append(p)
            elif "lm_head" in name or (p.ndim == 2 and any(t in name for t in head_proj_tokens)):
                self.head_params.append(p)
            elif p.ndim == 3 and ("w_gate_up" in name or "w_up" in name or "w_down" in name):
                self.muon_3d.append((name, p))
            elif p.ndim == 2:
                self.muon_2d.append((name, p))
            else:
                self.nodecay_params.append(p)

        self.muon_all_params = [p for _, p in self.muon_2d] + [p for _, p in self.muon_3d]
        self.aux_params = self.lex_table_params + self.head_params
        self.adam_all_params = (
            self.embed_params
            + self.lex_table_params
            + self.head_params
            + self.router_params
            + self.nodecay_params
        )

        adam_groups = [
            {"params": self.embed_params, "lr": self.embed_lr, "initial_lr": self.embed_lr, "weight_decay": self.embed_wd},
            {"params": self.nodecay_params, "lr": self.norm_lr, "initial_lr": self.norm_lr, "weight_decay": 0.0},
        ]
        if self.lex_table_params:
            adam_groups.append(
                {"params": self.lex_table_params, "lr": self.lex_lr, "initial_lr": self.lex_lr, "weight_decay": self.lex_wd}
            )
        if self.head_params:
            adam_groups.append(
                {"params": self.head_params, "lr": self.head_lr, "initial_lr": self.head_lr, "weight_decay": self.head_wd}
            )
        if self.router_params:
            adam_groups.append(
                {"params": self.router_params, "lr": self.router_lr, "initial_lr": self.router_lr, "weight_decay": 0.0}
            )

        self.dense_opt: DenseAdEMAMix | None = None
        if self.use_ademamix_dense:
            adam_only_ids = {id(self.lex_table_params), id(self.nodecay_params), id(self.router_params)}
            adamw_only = [g for g in adam_groups if id(g["params"]) in adam_only_ids]
            dense_only = [g for g in adam_groups if id(g["params"]) not in adam_only_ids]
            self.adamw = torch.optim.AdamW(adamw_only, betas=betas, eps=1e-8) if adamw_only else None
            self.dense_opt = DenseAdEMAMix(
                dense_only,
                betas=(betas[0], float(ademamix_beta2), float(ademamix_beta3)),
                alpha=float(ademamix_alpha),
                eps=1e-8,
                t_alpha_beta3=int(ademamix_t_warmup),
            )
        else:
            self.adamw = torch.optim.AdamW(adam_groups, betas=betas, eps=1e-8)

        super().__init__(
            self.muon_all_params,
            dict(lr=self.base_muon_lr, initial_lr=self.base_muon_lr, weight_decay=self.muon_wd),
        )
        if self.adamw is not None:
            self.param_groups.extend(self.adamw.param_groups)
        if self.dense_opt is not None:
            self.param_groups.extend(self.dense_opt.param_groups)

        self.buf_by_name: dict[str, torch.Tensor] = {}
        self.v_by_key: dict[tuple[str, int], torch.Tensor] = {}

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        for group in self.param_groups:
            group["lr"] = group["initial_lr"] * self.lr_scale

    def clip_grads(self, max_norm: float) -> None:
        if max_norm <= 0.0:
            return
        if self.decoupled_clip:
            for params in (self.muon_all_params, self.adam_all_params):
                if params:
                    torch.nn.utils.clip_grad_norm_(params, max_norm)
        else:
            torch.nn.utils.clip_grad_norm_(self.muon_all_params + self.adam_all_params, max_norm)

    def ns_flops_per_step(self) -> int:
        """FLOPs matriciales de Newton-Schulz por paso (tronco NS=5, expertos NS=3)."""
        total = 0
        for name, p in self.muon_2d:
            is_split = (
                self.split_qkv
                and self.qkv_splits is not None
                and name.endswith("wqkv.weight")
                and p.size(0) == sum(self.qkv_splits)
            )
            if is_split and self.qkv_splits is not None:
                for sz in self.qkv_splits:
                    total += ns_matrix_flops(sz, p.size(1), self.ns_steps)
            else:
                total += ns_matrix_flops(p.size(0), p.size(1), self.ns_steps)
        for _, p in self.muon_3d:
            total += p.size(0) * ns_matrix_flops(p.size(1), p.size(2), self.expert_ns_steps)
        return int(total)

    def _row_norm(self, u: torch.Tensor, key: tuple[str, int], row_dim: int) -> torch.Tensor:
        u_f = u.float()
        mean_sq = u_f.pow(2).mean(dim=row_dim, keepdim=True)
        v = self.v_by_key.get(key)
        if v is None:
            v = torch.zeros_like(mean_sq)
            self.v_by_key[key] = v
        v.mul_(self.beta2).add_(mean_sq, alpha=1.0 - self.beta2)
        orig_norm = u_f.norm(dim=(-2, -1), keepdim=True)
        u_hat = u_f / (v.sqrt() + 1e-8)
        new_norm = u_hat.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return u_hat * (orig_norm / new_norm)

    def _apply_update(self, p: torch.Tensor, u: torch.Tensor, lr: float, scale: float) -> None:
        u_dt = u.to(p.dtype)
        if self.muon_wd > 0.0:
            if self.use_cwd:
                mask = ((u_dt * p) > 0).to(p.dtype)
                p.add_(p * mask, alpha=-lr * self.muon_wd)
            else:
                p.mul_(1.0 - lr * self.muon_wd)
        p.add_(u_dt, alpha=-lr * scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lr = float(self.param_groups[0]["lr"])

        for name, p in self.muon_2d:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.buf_by_name.get(name)
            if buf is None:
                buf = torch.zeros_like(g)
                self.buf_by_name[name] = buf
            buf.mul_(self.momentum).add_(g)
            g_eff = g + self.momentum * buf if self.nesterov else buf
            is_split = (
                self.split_qkv
                and self.qkv_splits is not None
                and name.endswith("wqkv.weight")
                and p.size(0) == sum(self.qkv_splits)
            )
            if is_split and self.qkv_splits is not None:
                offset = 0
                for ci, sz in enumerate(self.qkv_splits):
                    u = zeropower_via_newtonschulz5(g_eff[offset : offset + sz], self.ns_steps)
                    u = self._row_norm(u, (name, ci), row_dim=1)
                    sc = max(1.0, sz / p.size(1)) ** 0.5
                    self._apply_update(p[offset : offset + sz], u, lr, sc)
                    offset += sz
            else:
                u = zeropower_via_newtonschulz5(g_eff, self.ns_steps)
                u = self._row_norm(u, (name, 0), row_dim=1)
                sc = max(1.0, p.size(0) / p.size(1)) ** 0.5
                self._apply_update(p, u, lr, sc)

        for name, p in self.muon_3d:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.buf_by_name.get(name)
            if buf is None:
                buf = torch.zeros_like(g)
                self.buf_by_name[name] = buf
            buf.mul_(self.momentum).add_(g)
            g_eff = g + self.momentum * buf if self.nesterov else buf
            e_cnt, d_in, d_out = p.shape
            sc = max(1.0, d_out / d_in) ** 0.5
            u_list = [
                zeropower_via_newtonschulz5(g_eff[ei], self.expert_ns_steps)
                for ei in range(e_cnt)
            ]
            u_stack = torch.stack(u_list, dim=0)
            u_stack = self._row_norm(u_stack, (name, 0), row_dim=1)
            self._apply_update(p, u_stack, lr, sc)

        if self.adamw is not None:
            self.adamw.step()
        if self.dense_opt is not None:
            self.dense_opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_all_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)
        if self.dense_opt is not None:
            self.dense_opt.zero_grad(set_to_none=set_to_none)
