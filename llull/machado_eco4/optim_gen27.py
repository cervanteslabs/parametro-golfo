"""Optimizers for the Generacion del 27 contenders:
1. NorMuonV4Optim : Split QKV (2 Q groups + K + V), cosine-opposition momentum, v^-0.25
                    row/col variance scaling, 2% trust cap, Cautious Weight Decay, WSD 1-sqrt.
2. GroupedSoapOptim: Grouped Two-Sided SOAP (Vyas et al. ICLR 2025) supporting GQA QKV split
                    (Q, K, V separated), Cautious Weight Decay, WSD 1-sqrt (floor 0 or 0.03),
                    and exact FLOP accounting (including MoE experts).

Both cleanly decouple auxiliary AdamW groups with wd=0 on embeddings, bigram tables, and 1D/scalars.
"""
from __future__ import annotations

import math
import torch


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


def is_sparse_pair_name(name: str) -> bool:
    """Lexical/engram hash tables: the params whose lr/wd are --lr-pairs/--wd-pairs."""
    return name in ("pairs_a.weight", "pairs_b.weight") or name.startswith("lex_v4_embs.") or (
        name.startswith("engrams.") and name.split(".")[2] in ("t2_a", "t2_b", "t3_a", "t3_b", "ts_a", "ts_b", "t4_a", "t4_b", "tr2", "tr3")
    )


def _split_matrix_and_adam_params(
    model: torch.nn.Module,
    lr_tokens: float,
    lr_pairs: float,
    lr_head: float,
    lr_scalar: float,
    wd_tokens: float,
    wd_pairs: float,
    wd_head: float,
    separate_sparse_pairs: bool = False,
):
    matrix_params: list[tuple[str, torch.nn.Parameter]] = []
    adam_buckets: dict[tuple[float, float, bool], list[torch.nn.Parameter]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_small_or_aux = (
            p.ndim != 2
            or name.endswith("router.weight")
            or ".canon_" in name
            or ".spline_coeff" in name
            or ".moe_spline_coeff" in name
            or ".expert_splines." in name
            or min(p.shape) < 32
        )
        if p.ndim == 2 and not is_small_or_aux and name.startswith("layers."):
            matrix_params.append((name, p))
        else:
            is_sparse_pair = is_sparse_pair_name(name)
            if p.ndim != 2 or ".canon_" in name or ".spline_coeff" in name or ".expert_splines." in name or (
                name.startswith("engrams.") and name.endswith(".dw_weight")
            ):
                lr, wd = lr_scalar, 0.0
            elif name == "tokens.weight":
                lr, wd = lr_tokens, wd_tokens
            elif is_sparse_pair:
                lr, wd = lr_pairs, wd_pairs
            elif (
                name in (
                    "lexgate_a.weight",
                    "lexgate_b.weight",
                    "lex_v4_gates.weight",
                    "lex_v4_mid_gates.weight",
                    "gate.weight",
                    "suf_v4_gate.weight",
                    "rosa_gate.weight",
                    "rosa_mid_gate.weight",
                )
                or name.endswith("router.weight")
                or name.endswith("shared_gate.weight")
                or name.startswith("lex_ple_gates.")
            ):
                lr, wd = lr_head, 0.0
            else:
                # head.weight, head_down.weight, pointer.weight, pointer_mid.weight, lex_v4_proj, lex_ple_down/ups
                lr, wd = lr_head, wd_head
            sp_flag = bool(separate_sparse_pairs and is_sparse_pair)
            adam_buckets.setdefault((lr, wd, sp_flag), []).append(p)

    if separate_sparse_pairs:
        dense_groups = [
            dict(params=g, lr=lr, peak=lr, weight_decay=wd)
            for (lr, wd, sp), g in adam_buckets.items()
            if not sp
        ]
        sparse_groups = [
            dict(params=g, lr=lr, peak=lr, weight_decay=wd)
            for (lr, wd, sp), g in adam_buckets.items()
            if sp
        ]
        return matrix_params, dense_groups, sparse_groups

    adam_groups = [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd, _), g in adam_buckets.items()]
    return matrix_params, adam_groups


class AdEMAMixOptim:
    """AdEMAMix (Pagliardini et al., ICLR 2025) for dense non-NorMuon params (embeddings/head/pointer/1D).

    Maintains fast EMA (beta1=0.9) + slow EMA (beta3->0.999) with smooth warmup ramp
    (alpha: 0 -> 5.0, beta3: beta1 -> beta3 over warmup_steps) and decoupled weight decay.
    """

    def __init__(
        self,
        param_groups: list[dict],
        beta1: float = 0.9,
        beta2: float = 0.98,
        beta3: float = 0.999,
        alpha: float = 5.0,
        eps: float = 1e-8,
        t_alpha_beta3_frac: float = 0.20,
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
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)


class NorMuonV4Optim:
    """NorMuon V4 (PR #67 + #81) + decoupled AdamW (wd=0 on lexical tables by default)."""

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_matrix: float = 0.010,
        lr_tokens: float = 0.0075,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0015,
        lr_scalar: float = 0.006,
        wd_matrix: float = 0.025,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.0,
        wd_head: float = 0.02,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 40,
        ramp: int = 800,
        decay_frac: float = 0.25,
        decay_shape: str = "sqrt",
        floor: float = 0.03,
        cautious_wd: bool = True,
        use_ademamix: bool = False,
        ademamix_alpha: float = 5.0,
        ademamix_beta3: float = 0.999,
    ):
        self.lr_matrix = lr_matrix
        self.wd_matrix = wd_matrix
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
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
        self.q_dim = cfg.attn_dim if getattr(cfg, "attn_dim", 0) > 0 else cfg.hidden_size
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        if use_ademamix:
            matrix_params, dense_groups, sparse_groups = _split_matrix_and_adam_params(
                model,
                lr_tokens,
                lr_pairs,
                lr_head,
                lr_scalar,
                wd_tokens,
                wd_pairs,
                wd_head,
                separate_sparse_pairs=True,
            )
            self.ademamix = AdEMAMixOptim(
                dense_groups,
                beta1=0.9,
                beta2=beta2,
                beta3=ademamix_beta3,
                alpha=ademamix_alpha,
            )
            self.adam = (
                torch.optim.AdamW(sparse_groups, betas=(0.9, beta2), fused=is_cuda)
                if sparse_groups
                else None
            )
        else:
            matrix_params, adam_groups = _split_matrix_and_adam_params(
                model, lr_tokens, lr_pairs, lr_head, lr_scalar, wd_tokens, wd_pairs, wd_head
            )
            self.ademamix = None
            self.adam = torch.optim.AdamW(adam_groups, betas=(0.9, beta2), fused=is_cuda)

        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        for name, p in matrix_params:
            if ".expand." in name:
                role = "exp_up"
            elif ".reduce." in name:
                role = "exp_down"
            elif name.endswith("qkv.weight"):
                role = "qkv"
            elif ".up.weight" in name:
                role = "up"
            else:
                role = "std"
            self.groups.setdefault((p.shape[0], p.shape[1], role), []).append(p)

        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        self.row_v = []
        for (m, n, role), ps in self.groups.items():
            if role in ("up", "exp_up"):
                self.row_v.append(ps[0].new_zeros(len(ps), 1, n))
            else:
                self.row_v.append(ps[0].new_zeros(len(ps), m, 1))

    def total_flops(self, steps: int) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        per_step = 0
        for (m, n, role), g in self.groups.items():
            iters = self.expert_ns_iters if role in ("exp_up", "exp_down") else self.ns_iters
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_cost = 2 * ns_cost(self.q_dim // 2, n, iters)
                per_step += len(g) * (q_cost + 2 * ns_cost(self.kv_dim, n, iters))
            else:
                per_step += len(g) * ns_cost(m, n, iters)
        if self.ademamix is not None:
            per_step += 8 * self.ademamix.num_params()
        return per_step * steps

    def _ortho(self, mat: torch.Tensor, iters: int | None = None) -> torch.Tensor:
        n_it = self.ns_iters if iters is None else iters
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        for k_it in range(n_it):
            if n_it >= 5 and k_it == n_it - 1:
                a_c, b_c, c_c = 1.875, -1.25, 0.375
            else:
                a_c, b_c, c_c = 3.4445, -4.775, 2.0315
            a = x @ x.mT
            b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
            x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def state_dict(self) -> dict:
        return {
            "kind": "normuon_v4",
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "ademamix": self.ademamix.state_dict() if self.ademamix is not None else None,
            "buffers": [b.detach().cpu() for b in self.buffers],
            "row_v": [b.detach().cpu() for b in self.row_v],
        }

    def load_state_dict(self, state: dict, device: str):
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])
        if self.ademamix is not None and state.get("ademamix") is not None:
            self.ademamix.load_state_dict(state["ademamix"], device)
        for dst, src in zip(self.buffers, state["buffers"], strict=True):
            dst.copy_(src.to(device))
        for dst, src in zip(self.row_v, state["row_v"], strict=True):
            dst.copy_(src.to(device))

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

        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers, self.groups.items(), strict=True)):
            grad = torch.stack(
                [p.grad if p.grad is not None else torch.zeros_like(p) for p in ps]
            )
            is_exp = role in ("exp_up", "exp_down")
            active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None

            dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
            denom_c = (
                grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)
            ).clamp_min(1e-30)
            mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
            new_buf = buf.lerp(grad, 1.0 - mom)
            buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
            upd_in = grad.lerp(buf, mom)

            iters_g = self.expert_ns_iters if is_exp else self.ns_iters
            if role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
                q1, q2 = q_g.chunk(2, dim=-2)
                q_o = torch.cat((self._ortho(q1, iters_g), self._ortho(q2, iters_g)), dim=-2)
                update = torch.cat((q_o, self._ortho(k_g, iters_g), self._ortho(v_g, iters_g)), dim=-2)
            else:
                update = self._ortho(upd_in, iters_g)

            step_scale = lr * max(1.0, math.sqrt(m / n))
            rv = self.row_v[gi]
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
                w_norm = torch.stack([p.detach() for p in ps]).norm(dim=(-2, -1), keepdim=True)
                limit = w_norm * (0.02 / step_scale)
                target = torch.where(limit > 0, target.minimum(limit), target)
            denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
            update = update / denom
            update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))

            if active is not None:
                update = torch.where(active, update, torch.zeros_like(update))

            if self.cautious_wd and self.wd_matrix > 0.0:
                w_stack = torch.stack([p.detach() for p in ps])
                wd_mask = (update * w_stack) > 0
                if active is not None:
                    wd_mask = wd_mask & active
                torch._foreach_add_(ps, (w_stack * wd_mask.to(w_stack.dtype)).unbind(), alpha=-self.wd_matrix * lr)
            elif self.wd_matrix > 0.0:
                torch._foreach_mul_(ps, 1.0 - self.wd_matrix * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)
        return lr


class GroupedSoapOptim:
    """Grouped Two-Sided SOAP (Vyas et al., ICLR 2025) with GQA Q/K/V splitting + Cautious WD.

    Handles both MHA and GQA (`qkv.weight` of shape `(d + 2*kv_dim, d)` split into
    `Q (d, d)`, `K (kv_dim, d)`, `V (kv_dim, d)`), as well as MoE routed experts.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_matrix: float = 0.0024,
        lr_tokens: float = 0.0075,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0015,
        lr_scalar: float = 0.006,
        wd_matrix: float = 0.05,
        wd_tokens: float = 0.0,
        wd_pairs: float = 0.0,
        wd_head: float = 0.02,
        precondition_frequency: int = 20,
        max_precond_dim: int = 1024,
        eps: float = 1e-8,
        beta1: float = 0.95,
        beta2: float | None = None,
        shampoo_beta: float | None = None,
        warmup: int = 60,
        decay_frac: float = 0.30,
        decay_shape: str = "sqrt",
        floor: float = 0.0,
        cautious_wd: bool = True,
    ):
        self.lr_matrix = lr_matrix
        self.wd_matrix = wd_matrix
        self.precondition_frequency = precondition_frequency
        self.max_precond_dim = max_precond_dim
        self.eps = eps
        b2_def = round(0.95 ** (batch / 128.0), 6)
        self.betas = (beta1, b2_def if beta2 is None else beta2)
        self.shampoo_beta = b2_def if shampoo_beta is None else shampoo_beta
        self.warmup = warmup
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd

        cfg = model.config
        self.d_model = cfg.hidden_size
        self.q_dim = cfg.attn_dim if getattr(cfg, "attn_dim", 0) > 0 else cfg.hidden_size
        self.kv_dim = cfg.num_kv_heads * cfg.head_dim

        matrix_params, adam_groups = _split_matrix_and_adam_params(
            model, lr_tokens, lr_pairs, lr_head, lr_scalar, wd_tokens, wd_pairs, wd_head
        )
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            adam_groups,
            betas=(0.9, 0.96 ** (batch / 100.0)),
            fused=is_cuda,
        )

        # Group slices by effective 2D shape (m, n):
        # Each entry in self.groups[(m, n)] is (param, row_start, row_end)
        self.groups: dict[tuple[int, int], list[tuple[torch.nn.Parameter, int, int]]] = {}
        for name, p in matrix_params:
            if name.endswith("qkv.weight") and p.size(0) == self.d_model + 2 * self.kv_dim:
                d = self.d_model
                kv = self.kv_dim
                self.groups.setdefault((d, p.size(1)), []).append((p, 0, d))
                self.groups.setdefault((kv, p.size(1)), []).append((p, d, d + kv))
                self.groups.setdefault((kv, p.size(1)), []).append((p, d + kv, d + 2 * kv))
            else:
                self.groups.setdefault((p.size(0), p.size(1)), []).append((p, 0, p.size(0)))

        self.step_count = 0
        self.states: dict[tuple[int, int], dict] = {}

    def _init_group_state(self, shape: tuple[int, int], items: list):
        m, n = shape
        cnt = len(items)
        device = items[0][0].device
        use_l = m <= self.max_precond_dim
        use_r = n <= self.max_precond_dim
        return {
            "use_l": use_l,
            "use_r": use_r,
            "exp_avg": torch.zeros((cnt, m, n), device=device, dtype=torch.float32),
            "exp_avg_sq": torch.zeros((cnt, m, n), device=device, dtype=torch.float32),
            "L": torch.zeros((cnt, m, m), device=device, dtype=torch.float32) if use_l else None,
            "R": torch.zeros((cnt, n, n), device=device, dtype=torch.float32) if use_r else None,
            "Q_L": None,
            "Q_R": None,
        }

    @staticmethod
    def _project(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l.mT @ x
        if q_r is not None:
            x = x @ q_r
        return x

    @staticmethod
    def _project_back(x: torch.Tensor, q_l: torch.Tensor | None, q_r: torch.Tensor | None) -> torch.Tensor:
        if q_l is not None:
            x = q_l @ x
        if q_r is not None:
            x = x @ q_r.mT
        return x

    @staticmethod
    def _init_eigenbasis(mat: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        _, q = torch.linalg.eigh(sym)
        return q.flip(-1).contiguous()

    @staticmethod
    def _update_eigenbasis_qr(mat: torch.Tensor, q_prev: torch.Tensor, exp_avg_sq: torch.Tensor, dim_axis: int):
        eye = torch.eye(mat.size(-1), device=mat.device, dtype=torch.float32)
        sym = 0.5 * (mat + mat.mT) + 1e-30 * eye
        sq = sym @ q_prev
        rayleigh = (q_prev * sq).sum(dim=-2)
        order = torch.argsort(rayleigh, dim=-1, descending=True)

        idx_q = order.unsqueeze(-2).expand_as(sq)
        y = torch.gather(sq, -1, idx_q)
        if dim_axis == -2:
            idx_v = order.unsqueeze(-1).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -2, idx_v)
        else:
            idx_v = order.unsqueeze(-2).expand_as(exp_avg_sq)
            exp_avg_sq = torch.gather(exp_avg_sq, -1, idx_v)

        q_new, r = torch.linalg.qr(y)
        signs = torch.where(torch.diagonal(r, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        q_new = q_new * signs.unsqueeze(-2)
        return q_new.contiguous(), exp_avg_sq.contiguous()

    def total_flops(self, steps: int) -> int:
        n_qr = steps // self.precondition_frequency
        per_step = 0
        per_qr = 0
        init_eigh = 0
        for (m, n), items in self.groups.items():
            cnt = len(items)
            if m <= self.max_precond_dim:
                per_step += cnt * 8 * (m * m * n)
                per_qr += cnt * 6 * (m ** 3)
                init_eigh += cnt * 10 * (m ** 3)
            if n <= self.max_precond_dim:
                per_step += cnt * 8 * (m * n * n)
                per_qr += cnt * 6 * (n ** 3)
                init_eigh += cnt * 10 * (n ** 3)
        if self.ademamix is not None:
            per_step += 8 * self.ademamix.num_params()
        return per_step * steps + per_qr * n_qr + init_eigh

    def state_dict(self) -> dict:
        return {
            "kind": "soap",
            "adam": self.adam.state_dict(),
            "step_count": self.step_count,
            "states": {
                shape: {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                for shape, st in self.states.items()
            },
        }

    def load_state_dict(self, state: dict, device: str):
        self.adam.load_state_dict(state["adam"])
        self.step_count = int(state["step_count"])
        self.states = {}
        for shape, saved_st in state["states"].items():
            self.states[shape] = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in saved_st.items()
            }

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale_adam = lr_wsd_scale(i, steps, max(30, self.warmup // 2), self.decay_frac, self.decay_shape, self.floor)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale_adam
        self.adam.step()

        scale_soap = lr_wsd_scale(i, steps, self.warmup, self.decay_frac, self.decay_shape, self.floor)
        lr = self.lr_matrix * scale_soap
        b1, b2 = self.betas
        self.step_count += 1
        step_t = self.step_count
        b_sh_eff = min(self.shampoo_beta, 1.0 - 1.0 / step_t)
        bc1 = 1.0 - b1 ** step_t
        bc2 = 1.0 - b2 ** step_t
        do_qr = step_t > 1 and (step_t % self.precondition_frequency == 0)

        for shape, items in self.groups.items():
            st = self.states.get(shape)
            if st is None:
                st = self._init_group_state(shape, items)
                self.states[shape] = st

            g_3d = torch.stack(
                [
                    (p.grad[r0:r1].float() if p.grad is not None else torch.zeros((r1 - r0, p.size(1)), device=p.device, dtype=torch.float32))
                    for p, r0, r1 in items
                ],
                dim=0,
            )

            if st["use_l"]:
                st["L"].lerp_(g_3d @ g_3d.mT, 1.0 - b_sh_eff)
            if st["use_r"]:
                st["R"].lerp_(g_3d.mT @ g_3d, 1.0 - b_sh_eff)

            if step_t == 1:
                if st["use_l"]:
                    st["Q_L"] = self._init_eigenbasis(st["L"])
                if st["use_r"]:
                    st["Q_R"] = self._init_eigenbasis(st["R"])
            elif do_qr:
                if st["use_l"]:
                    st["Q_L"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                        st["L"], st["Q_L"], st["exp_avg_sq"], dim_axis=-2
                    )
                if st["use_r"]:
                    st["Q_R"], st["exp_avg_sq"] = self._update_eigenbasis_qr(
                        st["R"], st["Q_R"], st["exp_avg_sq"], dim_axis=-1
                    )

            q_l, q_r = st["Q_L"], st["Q_R"]
            st["exp_avg"].lerp_(g_3d, 1.0 - b1)
            g_rot = self._project(g_3d, q_l, q_r)
            st["exp_avg_sq"].lerp_(g_rot.square(), 1.0 - b2)

            m_rot = self._project(st["exp_avg"], q_l, q_r)
            u_rot = (m_rot / bc1) / ((st["exp_avg_sq"] / bc2).sqrt() + self.eps)
            upd = self._project_back(u_rot, q_l, q_r)

            for idx_item, (p, r0, r1) in enumerate(items):
                p_slice = p[r0:r1]
                u_slice = upd[idx_item].to(dtype=p.dtype)
                if self.wd_matrix > 0.0:
                    if self.cautious_wd:
                        mask = (u_slice * p_slice) >= 0
                        p_slice.addcmul_(p_slice, mask.to(p.dtype), value=-lr * self.wd_matrix)
                    else:
                        p_slice.mul_(1.0 - lr * self.wd_matrix)
                p_slice.add_(u_slice, alpha=-lr)
        return lr
