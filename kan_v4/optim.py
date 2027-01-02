"""Headwise-64 QKV NorMuon (NS=3) + per-group fast-warmup AdamW for KAN v4."""

import math
import torch

NS = 3
QKV_ROWS = 64
PEAK = 0.014
CLIP = 1.0


def polar(g, use_bf16=True):
    x = g.bfloat16() if use_bf16 else g.float()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.float().norm(dim=(-2, -1), keepdim=True) + 1e-7).to(x.dtype)
    for _ in range(NS):
        a = x @ x.mT
        b = -4.775 * a + 2.0315 * (a @ a)
        x = 3.4445 * x + b @ x
    return x.mT if transpose else x


def schedule(i, total, warm=75):
    w = max(1, min(warm, total))
    progress = max(0.0, min(1.0, (total - i) / (0.6 * total)))
    return min(1.0, i / w, 0.015 + 0.985 * progress)


class KANv4Optim:
    def __init__(self, net, peak=PEAK, read_betas=(0.8, 0.999), use_bf16_polar=True):
        self.peak = peak
        self.read_betas = read_betas
        self.use_bf16_polar = use_bf16_polar
        self.groups = []
        self.variance = []
        mat_ids = set()
        for name in ("qkv", "out", "up", "down"):
            params = [getattr(b, name).weight for b in net.blocks]
            for p in params:
                mat_ids.add(id(p))
            self.groups.append((params, torch.zeros_like(torch.stack(params)).detach()))
            self.variance.append(params[0].new_zeros(len(params), params[0].shape[0], 1))

        pair_p = [net.pairs.weight]
        read_p = [net.readout.weight]
        emb_p = [net.emb.weight]
        spl_p = (
            [b.coeff for b in net.blocks]
            + [b.coupling for b in net.blocks]
            + [b.scale for b in net.blocks]
            + [net.kan_read, net.kan_evidence]
        )
        aux_p = (
            [
                net.lex.weight,
                net.pointer.weight,
                *net.gate.parameters(),
                *net.router.parameters(),
                net.temp,
                net.proj_lex_gate,
                net.proj_cache,
                net.proj_evidence,
            ]
            + [b.gate_proj for b in net.blocks]
            + [r.proj.weight for r in net.reads]
        )
        scalar_p = (
            [net.final.weight, net.collapse, net.aux_suffix, net.aux_cache, net.aux_vote]
            + [b.local for b in net.blocks]
            + [b.skip for b in net.blocks]
            + [b.mix for b in net.blocks[1:]]
            + [b.gain for b in net.blocks]
            + [b.aux_cos_q for b in net.blocks]
            + [b.aux_cos_k for b in net.blocks]
            + [r.bias for r in net.reads]
            + [r.alpha for r in net.reads]
        )

        all_adam = pair_p + read_p + emb_p + spl_p + aux_p + scalar_p
        assert len(all_adam) == len({id(p) for p in all_adam})
        assert (mat_ids | {id(p) for p in all_adam}) == {id(p) for p in net.parameters()}

        self.adam = torch.optim.AdamW(
            [
                {"name": "pair", "warm": 20, "params": pair_p, "peak": 0.003, "weight_decay": 0.05},
                {"name": "aux", "warm": 16, "params": aux_p, "peak": 0.002, "weight_decay": 0.05},
                {"name": "read", "warm": 10, "params": read_p, "peak": 0.003, "weight_decay": 0.05, "betas": read_betas},
                {"name": "emb", "warm": 16, "params": emb_p, "peak": 0.008, "weight_decay": 0.05},
                {"name": "spl", "warm": 25, "params": spl_p, "peak": 0.003, "weight_decay": 0.0},
                {"name": "scalar", "warm": 25, "params": scalar_p, "peak": 0.008, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            fused=(net.emb.weight.device.type == "cuda"),
        )

    @property
    def param_groups(self):
        return list(self.adam.param_groups) + [{"params": params} for params, _ in self.groups]

    def state_dict(self):
        return {
            "matrix_momentum": [buf.detach() for _, buf in self.groups],
            "matrix_variance": [v.detach() for v in self.variance],
            "adam": self.adam.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, saved):
        self.adam.load_state_dict(saved["adam"])
        for (_, buf), old in zip(self.groups, saved["matrix_momentum"]):
            buf.copy_(old)
        for v, old in zip(self.variance, saved["matrix_variance"]):
            v.copy_(old)

    @torch.no_grad()
    def step(self, i, total):
        scale = schedule(i, total, warm=75)
        momentum = 0.85 + 0.1 * min(1.0, i / 400.0)
        for j, (params, buf) in enumerate(self.groups):
            grad = torch.stack([p.grad for p in params])
            buf.lerp_(grad, 1.0 - momentum)
            raw = grad.lerp_(buf, momentum)
            split = raw.reshape(-1, QKV_ROWS, raw.size(-1)) if j == 0 else raw
            u = polar(split, use_bf16=self.use_bf16_polar).float()
            v = self.variance[j].view(*u.shape[:2], 1)
            energy = u.square().mean(-1, keepdim=True)
            v.lerp_(energy, 0.05)
            u.mul_((v + 1e-12).rsqrt())
            u.mul_(
                (
                    energy.sum(-2, keepdim=True)
                    / (u.square().mean(-1, keepdim=True).sum(-2, keepdim=True) + 1e-12)
                ).sqrt()
            )
            lr = self.peak * scale * math.sqrt(max(1.0, u.size(-2) / u.size(-1)))
            w = torch.stack(params)
            update = u.view_as(w)
            update.add_(torch.where(w * update > 0, w, 0.0), alpha=0.05)
            torch._foreach_add_(params, list(update.unbind()), alpha=-lr)
        for group in self.adam.param_groups:
            group["lr"] = schedule(i, total, group["warm"]) * group["peak"]
        self.adam.step()
