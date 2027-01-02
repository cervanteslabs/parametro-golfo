"""Muon por grupos y AdamW para los embeddings, el enrutado y las cabezas."""
import torch
from budget import NS, STEPS, muon_flops


def schedule(step):
    u = step/(STEPS-1)
    return min(.08 + .92*u/.035, 1., .035 + .965*(1-u)/.48)


def polar(g, dtype):
    x = g.to(dtype)
    if g.size(-2) > g.size(-1):
        x = x.mT
    x = x/(x.float().norm(dim=(-2, -1), keepdim=True)+1e-7).to(dtype)
    for _ in range(NS):
        a = x @ x.mT
        b = torch.baddbmm(a, a, a, alpha=2.0315, beta=-4.775)
        x = torch.baddbmm(x, b, x, beta=3.4445)
    return x.mT if g.size(-2) > g.size(-1) else x


class Optim:
    def __init__(self, model):
        self.groups = {}
        adam = {}
        gpu = next(model.parameters()).is_cuda
        for name, p in model.named_parameters():
            if name.startswith(("inner.", "encoder.", "decoder.")) and p.ndim == 2:
                self.groups.setdefault(tuple(p.shape), []).append(p)
                continue
            rate = .004 if p.ndim < 2 or name in ("tokens.weight", "pairs.weight") else .0018
            if name == "head.weight":
                rate = .0025
            adam.setdefault((rate, .08 if p.ndim == 2 else 0.), []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd),g in adam.items()],
                                       lr=1e-3, betas=(.9, .95), eps=1e-8, fused=gpu)
        self.momentum = [ps[0].new_zeros(len(ps), *shape) for shape,ps in self.groups.items()]
        self.dtype = torch.bfloat16 if gpu else torch.float32
        self.flops = muon_flops([p.shape for ps in self.groups.values() for p in ps])

    @torch.no_grad()
    def step(self, step):
        scale = schedule(step)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"]*scale
        self.adam.step()
        beta = min(.95, .85+.1*step/250)
        lr = .016*scale
        for buf, ((m,n), ps) in zip(self.momentum, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1-beta)
            u = polar(grad.lerp_(buf, beta), self.dtype)
            torch._foreach_mul_(ps, 1-lr*.02)
            torch._foreach_add_(ps, list(u.float().unbind()), alpha=-lr*max(1., (m/n)**.5))
        return lr

    def state(self):
        return self.adam.state_dict(), self.momentum

    def load(self, state):
        self.adam.load_state_dict(state[0])
        for a,b in zip(self.momentum, state[1], strict=True):
            a.copy_(b)
