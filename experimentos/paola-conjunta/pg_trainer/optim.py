"""Optimizers, parameter grouping, fractional schedules and EMA for the Parámetro golfo trainer.

`MuonAdamW`, `adamw_step_fused` and `muon_step_fused` are vendored from nanochat @92d63d4
(`https://github.com/karpathy/nanochat/blob/92d63d4/nanochat/optim.py`), which itself says:

    A nice and efficient mixed AdamW/Muon Combined Optimizer.
    Adapted from: https://github.com/KellerJordan/modded-nanogpt
    Further contributions from @karpathy and @chrisjmccormick.

Changes from the nanochat copy (math unchanged):
- no `nanochat.common` import: Polar Express runs in bf16 on CUDA and in fp32 on CPU;
- the fused steps are compiled lazily and only for CUDA tensors (eager on CPU, so unit tests run anywhere);
- `distributed=False` lets DDP-synchronised training reuse the single-rank path;
- the NorMuon second-moment buffer keeps leading batch dims, so stacked 3D expert weights (E, out, in) work;
- v5.5: an optional per-matrix `update_scale` multiplies the whole update (orthogonalised step + weight decay), used
  by the trainer's expert_token_scale (per-expert scales of stacked routed-expert weights);
- v6: `gram_ns` runs the Polar Express iteration in m x m Gram space (zeropower_via_gram_ns3, fp32), the same
  polynomial as the standard iteration, for matrices with max(rows, cols) > GRAM_MIN_ASPECT * min(rows, cols).
- v7: AdamW groups with 'ademamix' take the AdEMAMix step (_ademamix_step: + a slow EMA exp_avg_slow with
  coefficient 'ademamix_beta3_t', added with weight 'ademamix_alpha_t'; ScheduleController warms both up). Groups
  without the key run the unchanged _adamw_step.
- v8: Muon groups with 'wd_lr_decoupled' apply the cautious weight decay with the group LR without the aspect
  multiplier (#212 optim_w7.py: only the orthogonalised step gets max(1, sqrt(out / in))); groups with 'w7' take
  _muon_w7_step (#212 NorMuonW7: cosine-opposition momentum damping, active-expert masks, raw-gradient NorMuon
  v^-1/4, 2% relative trust cap, split-Q orthogonalisation, no MuonEq / Muon+); ModelEMA w7_warmup / buffers.
"""
import math
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import Tensor

# -----------------------------------------------------------------------------
# Fused kernels (vendored)


def _adamw_step(
    p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, step_t: Tensor, lr_t: Tensor,
    beta1_t: Tensor, beta2_t: Tensor, eps_t: Tensor, wd_t: Tensor,
) -> None:
    """Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update."""
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    p32.mul_(1 - lr_t * wd_t)
    exp_avg32.lerp_(grad32, 1 - beta1_t)
    exp_avg_sq32.lerp_(grad32.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p32.add_(exp_avg32 / denom, alpha=-step_size)
    p.copy_(p32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)


def _ademamix_step(
    p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, exp_avg_slow: Tensor, step_t: Tensor, lr_t: Tensor,
    beta1_t: Tensor, beta2_t: Tensor, eps_t: Tensor, wd_t: Tensor, alpha_t: Tensor, beta3_t: Tensor,
) -> None:
    """v7 AdEMAMix step (Pagliardini et al. 2024): the AdamW step with a slow EMA m2 (coefficient beta3_t, no bias
    correction) added to the bias-corrected momentum: p -= lr (m1 / (1 - beta1^t) + alpha_t m2) / (sqrt(v / (1 -
    beta2^t)) + eps), after the decoupled weight decay p *= 1 - lr wd."""
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    slow32 = exp_avg_slow.float()
    grad32 = grad.float()
    p32.mul_(1 - lr_t * wd_t)
    exp_avg32.lerp_(grad32, 1 - beta1_t)
    exp_avg_sq32.lerp_(grad32.square(), 1 - beta2_t)
    slow32.lerp_(grad32, 1 - beta3_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    p32.sub_(lr_t * (exp_avg32 / bias1 + alpha_t * slow32) / denom)
    p.copy_(p32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)
    exp_avg_slow.copy_(slow32)


def ademamix_beta3(beta1: float, beta3: float, r: float) -> float:
    """AdEMAMix beta3 warmup: exp(ln b1 ln b3 / ((1 - r) ln b3 + r ln b1)), b1 at r = 0 and b3 at r = 1."""
    l1, l3 = math.log(beta1), math.log(beta3)
    return math.exp(l1 * l3 / ((1.0 - r) * l3 + r * l1))


# Polar Express coefficients (num_iters=5, safety_factor=2e-2, cushion=2), https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


GRAM_MIN_ASPECT = 1.5  # Gram-space NS3 (4mmn + 18m^3) beats the standard 3 steps (12mmn + 6m^3) iff n > 1.5 m


def _gram_polar_express(X: Tensor, coeffs) -> Tensor:
    """Polar Express on an already normalised X [..., rows, cols], in fp32 Gram space (m = min, n = max of the
    last two dims): with X0 [m, n], A = X0 X0^T and P_i = a I + b A + c A^2, X_{i+1} = P_i X_i, so
    X_s = (P_{s-1} .. P_0) X0 and A_{i+1} = P_i A_i P_i (P_i is a polynomial in A_0: everything commutes).
    Matmuls: 2mmn (A) + per step 2m^3 (A^2) + 2m^3 (M = P M, steps >= 1) + 4m^3 (A update, all but the last step)
    + 2mmn (M X0) = 4mmn + 18m^3 for 3 steps."""
    tall = X.size(-2) > X.size(-1)
    X0 = (X.mT if tall else X).float()
    A = X0 @ X0.mT
    eye = torch.eye(A.size(-1), dtype=A.dtype, device=A.device)
    M = None
    for i, (a, b, c) in enumerate(coeffs):
        P = a * eye + b * A + c * (A @ A)
        M = P if M is None else P @ M
        if i < len(coeffs) - 1:
            A = P @ (A @ P)
    out = M @ X0
    return out.mT if tall else out


def zeropower_via_gram_ns3(G: Tensor) -> Tensor:
    """3-step Polar Express orthogonalisation (the muon_ns3 coefficients) of G [..., rows, cols] in fp32 Gram space,
    with the Muon step's normalisation X / (||X||_F * 1.01 + 1e-6). Same polynomial as zeropower_via_ns3."""
    X = G.float()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    return _gram_polar_express(X, polar_express_coeffs[:3])


def zeropower_via_ns3(G: Tensor) -> Tensor:
    """Reference: the standard 3-step Polar Express iteration of the Muon step, in fp32."""
    X = G.float()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    tall = X.size(-2) > X.size(-1)
    for a, b, c in polar_express_coeffs[:3]:
        if tall:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
        else:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    return X


def use_gram_space(shape) -> bool:
    m, n = sorted(shape[-2:])
    return n > GRAM_MIN_ASPECT * m


def _polar_express(X: Tensor, ns_steps: int, gram_ns: bool) -> Tensor:
    """Normalise X / (||X||_F * 1.01 + 1e-6) and run ns_steps Polar Express steps (Gram space when gram_ns and
    use_gram_space(shape)); returns X's dtype."""
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if gram_ns and use_gram_space(X.shape):
        X = _gram_polar_express(X, polar_express_coeffs[:ns_steps]).to(X.dtype)
    elif X.size(-2) > X.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    return X


def _muon_step(
    stacked_grads: Tensor, stacked_params: Tensor, momentum_buffer: Tensor, second_momentum_buffer: Tensor,
    momentum_t: Tensor, lr_t: Tensor, wd_t: Tensor, beta2_t: Tensor, ns_steps: int, red_dim: int,
    update_scale: Tensor | None = None, gram_ns: bool = False, wd_lr_t: Tensor | None = None,
) -> None:
    """Fused Muon step: Nesterov momentum -> MuonEq -> Polar Express -> Muon+ -> NorMuon -> cautious WD update.
    update_scale (broadcast over the stacked params, e.g. [n, E, 1, 1]) scales the whole update (step + decay).
    gram_ns (v6): Polar Express in fp32 Gram space when use_gram_space(shape), else the standard iteration.
    wd_lr_t (v8 decoupled aspect): the LR of the weight-decay term (None: lr_t, which carries the aspect scale)."""
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    X = g.bfloat16() if g.is_cuda else g

    # MuonEq row equilibration (https://arxiv.org/abs/2603.28254)
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)

    # Polar Express orthogonalization
    X = _polar_express(X, ns_steps, gram_ns)
    g = X.to(stacked_params.dtype)

    # Muon+ renormalization (https://arxiv.org/abs/2602.21545)
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm).to(g.dtype)

    # NorMuon variance reduction (https://arxiv.org/pdf/2510.05491)
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    wd_lr = lr if wd_lr_t is None else wd_lr_t.to(g.dtype)
    if update_scale is None:
        stacked_params.sub_(lr * g + wd_lr * wd * stacked_params * mask)
    else:
        stacked_params.sub_((lr * g + wd_lr * wd * stacked_params * mask) * update_scale.to(g.dtype))


W7_BETA2 = 0.95            # v8 NorMuonW7: second-moment EMA of the raw gradient statistics (#212 rv.lerp(stat, 0.05))
W7_POWER = 0.25            # update / max(v, floor) ** 0.25
W7_FLOOR = 1e-4            # floor = 1e-4 * mean(stat)
W7_TRUST = 0.02            # ||lr_step * update|| <= 0.02 ||W||
W7_COS_DAMP = 0.05         # momentum -= 0.05 * max(0, -cos(grad, buffer))


def _muon_w7_step(
    stacked_grads: Tensor, stacked_params: Tensor, momentum_buffer: Tensor, second_momentum_buffer: Tensor,
    momentum_t: Tensor, lr_t: Tensor, wd_t: Tensor, wd_lr_t: Tensor, ns_steps: int, role_up: bool, is_exp: bool,
    q_split: bool, gram_ns: bool = False, update_scale: Tensor | None = None,
) -> None:
    """v8 NorMuonW7 step (#212 optim_w7.py _compute_normuon_update + step), with this file's Polar Express.
    Per matrix (stacked [n, ..., m, k]; experts [n, E, m, k], is_exp: an expert with an all-zero gradient is inactive
    and keeps its momentum, second moment and weights; no decay):
      mom = max(0, beta + 0.05 min(0, cos(G, buf))); buf <- lerp(buf, G, 1 - mom); U = orth(lerp(G, buf, mom))
      (q_split: the two row halves are orthogonalised separately); stat = mean(G^2) over rows (role_up: per input
      column) or columns (per output row), v <- lerp(v, stat, 0.05), floor = 1e-4 mean(stat);
      target = min(||U||, 0.02 ||W|| / lr_t); U <- U / max(v, floor)^0.25 rescaled to norm target;
      cautious decay W -= wd_lr wd W [U W > 0]; W -= lr_t U.
    lr_t carries the aspect scale max(1, sqrt(m / k)); wd_lr_t is the decay LR (decoupled: without it)."""
    G = stacked_grads.float()
    buf = momentum_buffer
    active = G.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None
    dot = (G * buf).sum(dim=(-2, -1), keepdim=True)
    denom_c = (G.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
    mom = (momentum_t + W7_COS_DAMP * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
    new_buf = buf.lerp(G, 1.0 - mom)
    buf.copy_(torch.where(active, new_buf, buf) if active is not None else new_buf)
    upd_in = G.lerp(buf, mom)

    X = upd_in.bfloat16() if upd_in.is_cuda else upd_in
    if q_split:
        h = X.size(-2) // 2
        X = torch.cat([_polar_express(X[..., :h, :], ns_steps, gram_ns),
                       _polar_express(X[..., h:, :], ns_steps, gram_ns)], dim=-2)
    else:
        X = _polar_express(X, ns_steps, gram_ns)
    U = X.float()

    if role_up:
        stat = G.square().mean(dim=-2, keepdim=True)
        floor_v = stat.mean(dim=-1, keepdim=True) * W7_FLOOR
    else:
        stat = G.square().mean(dim=-1, keepdim=True)
        floor_v = stat.mean(dim=-2, keepdim=True) * W7_FLOOR
    rv = second_momentum_buffer
    new_rv = rv.lerp(stat, 1.0 - W7_BETA2)
    rv.copy_(torch.where(active, new_rv, rv) if active is not None else new_rv)

    W = stacked_params.float()
    target = U.norm(dim=(-2, -1), keepdim=True)
    limit = W.norm(dim=(-2, -1), keepdim=True) * (W7_TRUST / lr_t.clamp_min(1e-30))
    target = torch.where(limit > 0, target.minimum(limit), target)
    U = U / rv.maximum(floor_v).clamp_min(1e-30).pow(W7_POWER)
    U = U * (target / U.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
    mask = (U * W) > 0
    if active is not None:
        U = torch.where(active, U, torch.zeros_like(U))
        mask = mask & active
    step = lr_t * U + (wd_lr_t * wd_t) * W * mask
    if update_scale is not None:
        step = step * update_scale
    stacked_params.sub_(step.to(stacked_params.dtype))


_COMPILED = {}


def _dispatch(fn, *args, dynamic: bool = False):
    """Run `fn` compiled (fullgraph=True) on CUDA tensors, eagerly elsewhere."""
    if not args[0].is_cuda:
        return fn(*args)
    if fn not in _COMPILED:
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        torch._dynamo.config.accumulated_recompile_limit = max(
            getattr(torch._dynamo.config, "accumulated_recompile_limit", 256), 256
        )
        _COMPILED[fn] = torch.compile(fn, dynamic=dynamic, fullgraph=True)
    return _COMPILED[fn](*args)


def adamw_step_fused(p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, *rest) -> None:
    if p.is_contiguous() and grad.is_contiguous() and exp_avg.is_contiguous() and exp_avg_sq.is_contiguous():
        _dispatch(_adamw_step, p.view(-1), grad.view(-1), exp_avg.view(-1), exp_avg_sq.view(-1), *rest, dynamic=True)
    else:
        _dispatch(_adamw_step, p, grad, exp_avg, exp_avg_sq, *rest, dynamic=True)


def ademamix_step_fused(p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, exp_avg_slow: Tensor,
                        *rest) -> None:
    bufs = (p, grad, exp_avg, exp_avg_sq, exp_avg_slow)
    if all(t.is_contiguous() for t in bufs):
        bufs = tuple(t.view(-1) for t in bufs)
    _dispatch(_ademamix_step, *bufs, *rest, dynamic=True)


def muon_step_fused(*args) -> None:
    _dispatch(_muon_step, *args)


def muon_w7_step_fused(*args) -> None:
    _dispatch(_muon_w7_step, *args)


# -----------------------------------------------------------------------------
# MuonAdamW (vendored; see the nanochat docstring for the ZeRO-2 communication design)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for hidden matrices (2D, or stacked 3D experts), AdamW for the rest.

    param_groups: dicts with 'params' and 'kind' ('adamw' | 'muon').
      AdamW groups: 'lr', 'betas', 'eps', 'weight_decay', optional 'wd_target' (decay toward it, default 0);
      v7 optional 'ademamix' (True) with 'ademamix_alpha_t' / 'ademamix_beta3_t': AdEMAMix step (state exp_avg_slow).
      Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay' (all params of one shape); optional
      'aspect_scale' (default True: lr * max(1, out / in) ** 0.5).
    distributed: None = use the process group if initialised; False = single-rank path even under
      torch.distributed (gradients already all-reduced, e.g. by DDP).
    expert_update_scales: None, or {id(param): scale tensor [E]} set by the trainer before step() (expert_token_scale):
      each listed stacked expert parameter [E, out, in] gets its Muon update multiplied by scale[e] per expert.
    """

    def __init__(self, param_groups: list[dict], distributed: bool | None = None):
        super().__init__(param_groups, defaults={})
        self.distributed = distributed
        f32 = dict(dtype=torch.float32, device="cpu")
        self._adamw_step_t = torch.tensor(0.0, **f32)
        self._adamw_lr_t = torch.tensor(0.0, **f32)
        self._adamw_beta1_t = torch.tensor(0.0, **f32)
        self._adamw_beta2_t = torch.tensor(0.0, **f32)
        self._adamw_eps_t = torch.tensor(0.0, **f32)
        self._adamw_wd_t = torch.tensor(0.0, **f32)
        self._muon_momentum_t = torch.tensor(0.0, **f32)
        self._muon_lr_t = torch.tensor(0.0, **f32)
        self._muon_wd_t = torch.tensor(0.0, **f32)
        self._muon_beta2_t = torch.tensor(0.0, **f32)
        self._ademamix_alpha_t = torch.tensor(0.0, **f32)
        self._ademamix_beta3_t = torch.tensor(0.0, **f32)
        self._muon_wd_lr_t = torch.tensor(0.0, **f32)  # v8 decoupled aspect / NorMuonW7
        self.expert_update_scales = None

    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        param_infos = {}
        for p in group["params"]:
            grad = p.grad
            if world_size == 1:
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024:
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                assert grad.shape[0] % world_size == 0, f"AdamW reduce_scatter needs shape[0] ({grad.shape[0]}) % {world_size} == 0"
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        params = group["params"]
        if world_size == 1:
            grad_chunk = torch.stack([p.grad for p in params])
            return dict(future=None, grad_chunk=grad_chunk, stacked_grads=None, chunk_size=len(params))
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        grad_stack = torch.stack([p.grad for p in params])
        stacked_grads = torch.empty(padded_num_params, *shape, dtype=dtype, device=device)
        stacked_grads[: len(params)].copy_(grad_stack)
        if len(params) < padded_num_params:
            stacked_grads[len(params):].zero_()
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()
        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        param_infos = info["param_infos"]
        for p in group["params"]:
            pinfo = param_infos[p]
            if pinfo["future"] is not None:
                pinfo["future"].wait()
            grad_slice = pinfo["grad_slice"]
            state = self.state[p]
            if pinfo["is_small"]:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]
            ademamix = group.get("ademamix", False)
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p_slice)
                state["exp_avg_sq"] = torch.zeros_like(p_slice)
            if ademamix and "exp_avg_slow" not in state:  # v7
                state["exp_avg_slow"] = torch.zeros_like(p_slice)
            state["step"] += 1
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
            target = group.get("wd_target", 0.0)
            if target:  # decay toward `target`: p - lr*wd*(p - target) (the Adam update does not depend on p)
                p_slice.sub_(target)
            if ademamix:  # v7 AdEMAMix
                self._ademamix_alpha_t.fill_(group["ademamix_alpha_t"])
                self._ademamix_beta3_t.fill_(group["ademamix_beta3_t"])
                ademamix_step_fused(
                    p_slice, grad_slice, state["exp_avg"], state["exp_avg_sq"], state["exp_avg_slow"],
                    self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t, self._adamw_beta2_t, self._adamw_eps_t,
                    self._adamw_wd_t, self._ademamix_alpha_t, self._ademamix_beta3_t,
                )
            else:
                adamw_step_fused(
                    p_slice, grad_slice, state["exp_avg"], state["exp_avg_sq"], self._adamw_step_t, self._adamw_lr_t,
                    self._adamw_beta1_t, self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
                )
            if target:
                p_slice.add_(target)
            if not pinfo["is_small"]:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        if info["future"] is not None:
            info["future"].wait()
        params = group["params"]
        chunk_size = info["chunk_size"]
        grad_chunk = info["grad_chunk"]
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        state = self.state[p]
        w7 = group.get("w7", False)
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            lead = tuple(shape[:-2])
            if w7:  # v8 NorMuonW7: per input column (role up) or per output row
                tail = (1, shape[-1]) if group["w7_role"] == "up" else (shape[-2], 1)
            else:
                tail = (shape[-2], 1) if shape[-2] >= shape[-1] else (1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(chunk_size, *lead, *tail, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_owned = None
        if num_owned > 0:
            owned_params = [params[start_idx + i] for i in range(num_owned)]
            stacked_owned = torch.stack(owned_params)
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            if group.get("aspect_scale", True):
                self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5)
            else:  # v5.5 expert_aspect_scale=False
                self._muon_lr_t.fill_(group["lr"])
            self._muon_wd_t.fill_(group["weight_decay"])
            args = (grad_chunk[:num_owned], stacked_owned, state["momentum_buffer"][:num_owned],
                    state["second_momentum_buffer"][:num_owned], self._muon_momentum_t, self._muon_lr_t,
                    self._muon_wd_t, self._muon_beta2_t, group["ns_steps"], red_dim)
            scales = self.expert_update_scales
            s = None
            if scales is not None and id(owned_params[0]) in scales:  # v5.5 expert_token_scale
                s = torch.stack([scales[id(q)] for q in owned_params]).to(device=device, dtype=torch.float32)
                s = s.view(num_owned, -1, *([1] * (len(shape) - 1)))
            decoupled = group.get("wd_lr_decoupled", False)
            if decoupled:
                self._muon_wd_lr_t.fill_(group["lr"])
            if w7:  # v8 NorMuonW7
                muon_w7_step_fused(grad_chunk[:num_owned], stacked_owned, state["momentum_buffer"][:num_owned],
                                   state["second_momentum_buffer"][:num_owned], self._muon_momentum_t,
                                   self._muon_lr_t, self._muon_wd_t,
                                   self._muon_wd_lr_t if decoupled else self._muon_lr_t, group["ns_steps"],
                                   group["w7_role"] == "up", len(shape) == 3, group.get("q_split", False),
                                   group.get("gram_ns", False), s)
            elif decoupled:  # v8 decouple_muon_aspect_wd
                muon_step_fused(*args, s, group.get("gram_ns", False), self._muon_wd_lr_t)
            elif group.get("gram_ns", False):  # v6 muon_gram_ns3
                muon_step_fused(*args, s, True)
            elif s is not None:
                muon_step_fused(*args, s)
            else:
                muon_step_fused(*args)
        if info["stacked_grads"] is None:
            gather_list.append(dict(future=None, stacked_params=stacked_owned, params=params))
            return
        updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            updated_params[:num_owned].copy_(stacked_owned)
        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _finish_gathers(self, gather_list: list) -> None:
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][: len(info["params"])].unbind(0)))

    @torch.no_grad()
    def step(self):
        use_dist = self.distributed is not False and dist.is_available() and dist.is_initialized()
        rank, world_size = (dist.get_rank(), dist.get_world_size()) if use_dist else (0, 1)
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group["kind"] == "adamw":
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group["kind"] == "muon":
                reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group["kind"] == "adamw":
                self._compute_adamw(group, info, gather_list, rank, world_size)
            else:
                self._compute_muon(group, info, gather_list, rank)
        self._finish_gathers(gather_list)


# -----------------------------------------------------------------------------
# Parameter grouping

# v7 AdEMAMix: dense AdamW groups only (never the lookup tables, the bigram / token-router tables or the experts)
ADEMAMIX_GROUPS = ("embed", "lm_head", "router", "scalar", "scalar_norm")
GROUP_NAMES = ("muon_2d", "embed", "lm_head", "router", "scalar", "experts", "lex", "bigram_logit", "tok_router",
               "aux_dense", "gates", "sym_value", "spline")
# v8 optim_grouping_v8 (golfo_ultra only): "aux_dense" (auxiliary dense matrices, AdamW / AdEMAMix), "gates" (gate
# matrices and biases, AdamW), "sym_value" (symmetric value tables, AdamW, never AdEMAMix), "spline" (splinekan7_w7
# coefficients, AdamW). With v8 grouping, aux_dense joins the AdEMAMix groups.
V8_ADEMAMIX_EXTRA = ("aux_dense",)
V8_NEVER_ADEMAMIX = ("gates", "sym_value", "spline", "experts", "lex", "bigram_logit", "tok_router")
# "experts" (stacked routed-expert tensors), "lex" (lexical lookup tables), "bigram_logit" (the V x V bigram logit
# table) and "tok_router" (v6 token_hybrid per-token router tables) are only filled by golfo_ultra.
# golfo_ultra expert_optimizer -> Newton-Schulz steps; EXPERT_MUON_GRAM: run them in Gram space (v6)
EXPERT_MUON_NS_STEPS = {"muon_ns3": 3, "muon_ns2": 2, "muon_gram_ns3": 3}
EXPERT_MUON_GRAM = ("muon_gram_ns3",)


def default_param_groups(model: torch.nn.Module) -> dict[str, list]:
    """Name-based grouping for models without `param_groups_for_optim()`."""
    groups = {k: [] for k in GROUP_NAMES}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "wte" in name or "embed" in name:
            groups["embed"].append(p)
        elif "lm_head" in name:
            groups["lm_head"].append(p)
        elif "router" in name:
            groups["router"].append(p)
        elif p.ndim >= 2:
            groups["muon_2d"].append(p)
        else:
            groups["scalar"].append(p)
    return groups


def model_param_groups(model: torch.nn.Module, v8: bool = False) -> dict[str, list]:
    """Return the validated {group: params} map; every trainable parameter appears exactly once.
    v8: the golfo_ultra v8 grouping (model.param_groups_for_optim(v8=True))."""
    if v8:
        assert hasattr(model, "param_groups_for_optim"), "optim_grouping_v8 needs a golfo_ultra model"
        groups = model.param_groups_for_optim(v8=True)
    else:
        groups = model.param_groups_for_optim() if hasattr(model, "param_groups_for_optim") else \
            default_param_groups(model)
    unknown = set(groups) - set(GROUP_NAMES)
    assert not unknown, f"unknown optimizer groups {unknown}"
    seen = {}
    for gname, params in groups.items():
        for p in params:
            assert id(p) not in seen, f"parameter in both {seen[id(p)]} and {gname}"
            seen[id(p)] = gname
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(seen) == len(trainable) and all(id(p) in seen for p in trainable), "param groups must cover every trainable parameter"
    assert all(p.ndim >= 2 for p in groups.get("muon_2d", [])), "muon_2d must contain only matrices"
    return {k: list(groups.get(k, [])) for k in GROUP_NAMES}


def build_optimizer(model: torch.nn.Module, cfg, distributed: bool | None = None) -> torch.optim.Optimizer:
    """Build `MuonAdamW` (cfg.optimizer == 'muon') or the baseline-style fused AdamW (cfg.optimizer == 'adamw').

    Every group stores `initial_lr` and `name`; `ScheduleController` scales `lr` from `initial_lr`.
    golfo_ultra adds two groups: "lex" (lookup tables: AdamW, lex_lr, wd 0) and "experts" (stacked routed experts:
    AdamW with expert_lr/expert_betas/expert_wd if cfg.expert_optimizer == 'adamw', or Muon with muon_lr and
    muon_wd and ns_steps=3 ('muon_ns3') or 2 ('muon_ns2')). v5 use_bigram_logits adds "bigram_logit" (the V x V
    table: AdamW with bigram_logit_lr / bigram_logit_betas / bigram_logit_wd); empty groups are not created.
    v5.5 (every option at its default keeps the groups exactly as before): lex_wd is the "lex" group's weight decay;
    expert Muon groups take lr = expert_muon_lr (0 = muon_lr); expert_muon_wd >= 0 gives them their own decay
    ('expert_wd_base', following the muon_wd_schedule shape); expert_muon_mom > 0 a fixed momentum ('fixed_momentum');
    expert_aspect_scale=False drops the max(1, out / in) ** 0.5 LR multiplier ('aspect_scale': False).
    v6: expert_optimizer 'muon_gram_ns3' = muon_ns3 with 'gram_ns': True (Gram-space Polar Express); token_hybrid
    adds "tok_router" (per-token router tables: AdamW with tok_router_lr / tok_router_betas / tok_router_wd).
    cfg.scalar_wd_to_one > 0 moves the RMSNorm weights (1D params named '*norm*') out of 'scalar' into a
    'scalar_norm' group that decays their scale toward 1 with that coefficient: wd_target = 1 for weight-as-scale
    norms, 0 for Gemma3's (1 + weight) norms (model.norm_param_offset = 1).
    v7: cfg.ademamix_alpha > 0 marks the AdamW groups named in cfg.ademamix_groups (a subset of ADEMAMIX_GROUPS)
    'ademamix' with ademamix_alpha_t = 0 / ademamix_beta3_t = beta1 until ScheduleController.apply sets them.
    v8 (keys and groups only added when on): optim_grouping_v8 builds the aux_dense / gates / sym_value / spline AdamW
    groups (aux_dense_* / gates_* / sym_value_* / spline_* lr, betas, wd), adds aux_dense to the AdEMAMix groups and
    asserts ademamix_beta3 < sqrt(beta2) for every AdEMAMix group (a zero-gradient row then stays bounded);
    decouple_muon_aspect_wd marks every Muon group 'wd_lr_decoupled'; muon_w7_mode marks them 'w7' with
    'w7_role' ('up' for shared_up / w_up, 'q' for q_proj with 'q_split', else 'std') and splits the shape groups by
    role.
    """
    v8 = getattr(cfg, "optim_grouping_v8", False)
    groups = model_param_groups(model, v8)
    eps = cfg.adam_eps
    wd_to_one = getattr(cfg, "scalar_wd_to_one", 0.0)
    if cfg.optimizer == "adamw":
        assert not wd_to_one, "scalar_wd_to_one needs optimizer='muon'"
        # Same grouping as baseline/train.py: weight decay on every >=2D tensor, none on the rest.
        params = [p for k in GROUP_NAMES for p in groups[k]]
        decay = [p for p in params if p.ndim >= 2]
        rest = [p for p in params if p.ndim < 2]
        pg = [dict(params=decay, weight_decay=cfg.adamw_wd, name="adamw_decay"),
              dict(params=rest, weight_decay=0.0, name="adamw_no_decay")]
        pg = [g for g in pg if g["params"]]
        for g in pg:
            g.update(lr=cfg.adamw_lr, initial_lr=cfg.adamw_lr, betas=tuple(cfg.adamw_betas), eps=eps, kind="adamw")
        fused = all(p.is_cuda for p in params)
        return torch.optim.AdamW(pg, lr=cfg.adamw_lr, betas=tuple(cfg.adamw_betas), eps=eps, fused=fused)
    if cfg.optimizer != "muon":
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    pg = []
    adam_specs = [("embed", cfg.embed_lr, cfg.embed_betas, cfg.embed_wd),
                  ("lm_head", cfg.head_lr, cfg.head_betas, cfg.head_wd),
                  ("router", cfg.router_lr, cfg.router_betas, cfg.router_wd),
                  ("scalar", cfg.scalar_lr, cfg.scalar_betas, cfg.scalar_wd)]
    if wd_to_one > 0:
        norm_ids = {id(p) for n, p in model.named_parameters() if p.ndim == 1 and "norm" in n}
        norms = [p for p in groups["scalar"] if id(p) in norm_ids]
        groups["scalar"] = [p for p in groups["scalar"] if id(p) not in norm_ids]
        if norms:
            target = 1.0 - getattr(model, "norm_param_offset", 0.0)
            pg.append(dict(kind="adamw", name="scalar_norm", params=norms, lr=cfg.scalar_lr, initial_lr=cfg.scalar_lr,
                           betas=tuple(cfg.scalar_betas), eps=eps, weight_decay=wd_to_one, wd_target=target))
    if groups["lex"]:
        adam_specs.append(("lex", cfg.lex_lr, cfg.lex_betas, getattr(cfg, "lex_wd", 0.0)))
    if groups["bigram_logit"]:
        adam_specs.append(("bigram_logit", cfg.bigram_logit_lr, cfg.bigram_logit_betas, cfg.bigram_logit_wd))
    if groups["tok_router"]:
        adam_specs.append(("tok_router", cfg.tok_router_lr, cfg.tok_router_betas, cfg.tok_router_wd))
    expert_opt = getattr(cfg, "expert_optimizer", "adamw")
    if groups["experts"]:
        assert expert_opt == "adamw" or expert_opt in EXPERT_MUON_NS_STEPS, f"unknown expert_optimizer {expert_opt!r}"
        if expert_opt == "adamw":
            adam_specs.append(("experts", cfg.expert_lr, cfg.expert_betas, cfg.expert_wd))
    if v8:  # v8 groups
        adam_specs += [(k, getattr(cfg, f"{k}_lr"), getattr(cfg, f"{k}_betas"), getattr(cfg, f"{k}_wd"))
                       for k in ("aux_dense", "gates", "sym_value", "spline")]
    for name, lr, betas, wd in adam_specs:
        if groups[name]:
            pg.append(dict(kind="adamw", name=name, params=groups[name], lr=lr, initial_lr=lr,
                           betas=tuple(betas), eps=eps, weight_decay=wd))
    if getattr(cfg, "ademamix_alpha", 0.0) > 0:  # v7 (keys only added when on)
        chosen = set(cfg.ademamix_groups)
        assert chosen <= set(ADEMAMIX_GROUPS), f"ademamix_groups must be a subset of {ADEMAMIX_GROUPS}"
        if v8:
            chosen |= set(V8_ADEMAMIX_EXTRA)
        for g in pg:
            if g["name"] in chosen:
                assert g["name"] not in V8_NEVER_ADEMAMIX, g["name"]
                if v8:  # bounded slow EMA on rows with a zero gradient: (beta3 / sqrt(beta2))^t -> 0
                    assert cfg.ademamix_beta3 < math.sqrt(g["betas"][1]), \
                        f"{g['name']}: ademamix_beta3 {cfg.ademamix_beta3} >= sqrt(beta2 {g['betas'][1]})"
                g.update(ademamix=True, ademamix_alpha_t=0.0, ademamix_beta3_t=float(g["betas"][0]))
    muon_sets = [("muon", groups["muon_2d"], cfg.ns_steps)]
    if groups["experts"] and expert_opt in EXPERT_MUON_NS_STEPS:
        muon_sets.append(("muon_experts", groups["experts"], EXPERT_MUON_NS_STEPS[expert_opt]))
    w7 = getattr(cfg, "muon_w7_mode", False)
    decoupled = getattr(cfg, "decouple_muon_aspect_wd", False)
    names = {id(p): n for n, p in model.named_parameters()} if w7 else {}
    for prefix, params, ns_steps in muon_sets:
        by_shape: dict[tuple, list] = {}
        for p in params:
            key = tuple(p.shape) + ((muon_w7_role(names[id(p)]),) if w7 else ())  # v8: split by role
            by_shape.setdefault(key, []).append(p)
        lr, wd, extra = cfg.muon_lr, cfg.muon_wd, {}
        if prefix == "muon_experts":  # v5.5 expert Muon options (keys only added when not at the default)
            lr = getattr(cfg, "expert_muon_lr", 0.0) or cfg.muon_lr
            if getattr(cfg, "expert_muon_wd", -1.0) >= 0:
                wd = cfg.expert_muon_wd
                extra["expert_wd_base"] = wd
            if getattr(cfg, "expert_muon_mom", 0.0) > 0:
                extra["fixed_momentum"] = cfg.expert_muon_mom
            if not getattr(cfg, "expert_aspect_scale", True):
                extra["aspect_scale"] = False
            if expert_opt in EXPERT_MUON_GRAM:
                extra["gram_ns"] = True
        if decoupled:  # v8
            extra["wd_lr_decoupled"] = True
        for key in sorted(by_shape):
            shape, more = (key[:-1], {}) if w7 else (key, {})
            name = f"{prefix}_{'x'.join(map(str, shape))}"
            if w7:  # v8 NorMuonW7
                more = dict(w7=True, w7_role="up" if key[-1] == "up" else "std")
                if key[-1] == "q":
                    assert shape[-2] % 2 == 0, "muon_w7_mode: q_proj rows must be even (split-Q)"
                    more["q_split"] = True
                name += "" if key[-1] == "std" else f"_{key[-1]}"
            pg.append(dict(kind="muon", name=name, params=by_shape[key],
                           lr=lr, initial_lr=lr, momentum=extra.get("fixed_momentum", cfg.mom_peak),
                           ns_steps=ns_steps, beta2=cfg.muon_beta2, weight_decay=wd, initial_weight_decay=wd, **extra,
                           **more))
    return MuonAdamW(pg, distributed=distributed)


def muon_w7_role(name: str) -> str:
    """v8 NorMuonW7 role of a Muon parameter: 'q' (attention q_proj: split-Q), 'up' (shared_up / routed w_up:
    second moment per input column) or 'std' (per output row)."""
    if name.endswith(".attn.q_proj.weight"):
        return "q"
    if name.endswith((".moe.shared_up.weight", ".w_up")):
        return "up"
    return "std"


# -----------------------------------------------------------------------------
# Schedules


class ScheduleController:
    """Fractional schedules for a run of `total_steps` optimizer steps (step index 0..total_steps-1).

    lr_schedule='cosine': linear warmup over warmup_frac, then cosine to min_lr_frac
      (identical to baseline/train.py `lr_at` with warmup_frac=0.02, min_lr_frac=0.1).
    lr_schedule='wsd' (alias 'wsd_linear'): linear warmup, constant, then linear decay over the last warmdown_frac,
      reaching min_lr_frac on the last step.
    lr_schedule='wsd_1sqrt': same, with the cooldown 1 - sqrt(progress) (min_lr_frac + (1 - min_lr_frac) * that).
    Muon momentum: mom_start -> mom_peak over mom_warmup_frac, flat, then -> mom_end over the last warmdown_frac.
    Muon weight decay: 'constant' or 'cosine' (cosine decay from muon_wd to 0 over the run). v5.5: Muon groups with
    'expert_wd_base' decay with that base and the same schedule shape; groups with 'fixed_momentum' keep it.
    v7 AdEMAMix groups ('ademamix'): r = min(1, (step + 1) / t_warm), t_warm = max(1, round(total *
    ademamix_warmup_frac)); ademamix_alpha_t = ademamix_alpha * r, ademamix_beta3_t = ademamix_beta3(beta1, beta3, r).
    """

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, cfg):
        assert total_steps > 0
        self.opt, self.total, self.cfg = optimizer, total_steps, cfg
        self.warmup = max(round(total_steps * cfg.warmup_frac), 1) if cfg.warmup_frac > 0 else 0
        self.warmdown = round(total_steps * cfg.warmdown_frac)
        self.mom_warmup = round(total_steps * cfg.mom_warmup_frac)
        self.ademamix_warmup = max(1, round(total_steps * getattr(cfg, "ademamix_warmup_frac", 0.0)))
        if cfg.lr_schedule not in ("cosine", "wsd", "wsd_linear", "wsd_1sqrt"):
            raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
        if cfg.lr_schedule != "cosine":
            assert self.warmup + self.warmdown <= total_steps, "warmup + warmdown longer than the run"

    def lr_mult(self, step: int) -> float:
        c, n = self.cfg, self.total
        if step < self.warmup:
            return (step + 1) / self.warmup
        if c.lr_schedule == "cosine":
            t = (step - self.warmup) / max(n - self.warmup - 1, 1)
            return c.min_lr_frac + (1 - c.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
        start = n - self.warmdown
        if step < start or self.warmdown == 0:
            return 1.0
        progress = min((step - start + 1) / self.warmdown, 1.0)
        if c.lr_schedule == "wsd_1sqrt":
            return c.min_lr_frac + (1.0 - c.min_lr_frac) * (1.0 - math.sqrt(progress))
        return 1.0 - (1.0 - c.min_lr_frac) * progress

    def cooldown_progress(self, step: int) -> float:
        """v7: progress through the wsd warmdown at `step` (0 before it, (step - start + 1) / warmdown, 1 at the end)."""
        start = self.total - self.warmdown
        if self.warmdown == 0 or step < start:
            return 0.0
        return min((step - start + 1) / self.warmdown, 1.0)

    def momentum(self, step: int) -> float:
        c, n = self.cfg, self.total
        if step < self.mom_warmup:
            return c.mom_start + (c.mom_peak - c.mom_start) * step / self.mom_warmup
        start = n - self.warmdown
        if self.warmdown > 0 and step >= start:
            progress = min((step - start + 1) / self.warmdown, 1.0)
            return c.mom_peak + (c.mom_end - c.mom_peak) * progress
        return c.mom_peak

    def muon_wd(self, step: int, base: float | None = None) -> float:
        c = self.cfg
        base = c.muon_wd if base is None else base
        if c.muon_wd_schedule == "constant":
            return base
        if c.muon_wd_schedule == "cosine":
            return base * 0.5 * (1 + math.cos(math.pi * step / self.total))
        raise ValueError(f"unknown muon_wd_schedule {c.muon_wd_schedule!r}")

    def apply(self, step: int) -> dict:
        lr_mult, mom, wd = self.lr_mult(step), self.momentum(step), self.muon_wd(step)
        for g in self.opt.param_groups:
            g["lr"] = g["initial_lr"] * lr_mult
            if g.get("kind") == "muon":
                g["momentum"] = g.get("fixed_momentum", mom)
                g["weight_decay"] = self.muon_wd(step, g["expert_wd_base"]) if "expert_wd_base" in g else wd
            elif g.get("ademamix"):  # v7
                r = min(1.0, (step + 1) / self.ademamix_warmup)
                g["ademamix_alpha_t"] = self.cfg.ademamix_alpha * r
                g["ademamix_beta3_t"] = ademamix_beta3(g["betas"][0], self.cfg.ademamix_beta3, r)
        return {"lr_mult": lr_mult, "muon_momentum": mom, "muon_wd": wd}


# -----------------------------------------------------------------------------
# EMA


class ModelEMA:
    """fp32 shadow copy of the trainable parameters: shadow <- d * shadow + (1 - d) * param.

    The effective decay is min(decay, (1 + n) / (10 + n)) after n updates, so early shadows are not
    dominated by the initialisation (`warmup=False` uses `decay` from the first update, e.g. for a tail EMA
    started from the current weights). `applied(model)` swaps the shadow in (e.g. for checkpoint export)
    and restores the training weights on exit.
    v8: w7_warmup uses the #212 rate max(1 / n, 1 - decay) (train_w7.py) in place of the (1 + n) / (10 + n) cap;
    buffers (names) also tracks those float buffers (e.g. the routers' expert_bias), after the parameters.
    """

    def __init__(self, model: torch.nn.Module, decay: float, warmup: bool = True, w7_warmup: bool = False,
                 buffers: tuple = ()):
        assert 0.0 < decay < 1.0
        self.decay = decay
        self.warmup = warmup
        self.w7_warmup = w7_warmup
        self.updates = 0
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.buffer_names = list(buffers)
        self.shadow = [t.detach().float().clone() for t in self._params(model)]

    def _params(self, model):
        named = dict(model.named_parameters())
        if self.buffer_names:  # v8
            named.update(model.named_buffers())
        return [named[n] for n in self.names + self.buffer_names]

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        if self.w7_warmup:  # v8 (#212): alpha = max(1 / n, 1 - decay)
            d = 1.0 - max(1.0 / self.updates, 1.0 - self.decay)
        else:
            d = min(self.decay, (1 + self.updates) / (10 + self.updates)) if self.warmup else self.decay
        params = [p.detach().float() for p in self._params(model)]
        torch._foreach_lerp_(self.shadow, params, 1.0 - d)

    @contextmanager
    def applied(self, model: torch.nn.Module):
        params = self._params(model)
        backup = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, s in zip(params, self.shadow):
                p.copy_(s)
        try:
            yield model
        finally:
            with torch.no_grad():
                for p, b in zip(params, backup):
                    p.copy_(b)

    def state_dict(self) -> dict:
        out = {"decay": self.decay, "updates": self.updates, "names": self.names, "shadow": self.shadow}
        if self.buffer_names:  # v8 (key only present when buffers are tracked)
            out["buffer_names"] = self.buffer_names
        return out

    def load_state_dict(self, state: dict) -> None:
        assert state["names"] == self.names, "EMA parameter names differ from the model"
        assert state.get("buffer_names", []) == self.buffer_names, "EMA buffer names differ"
        self.decay, self.updates = state["decay"], state["updates"]
        for s, v in zip(self.shadow, state["shadow"]):
            s.copy_(v)
