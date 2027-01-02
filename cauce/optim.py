"""Muon por grupos de igual forma y AdamW para embeddings, escalas y copia."""
import torch

NS = 5


class Optim:
    def __init__(self, model):
        self.groups, adam = {}, {}
        for name, p in model.named_parameters():
            if p.ndim == 2 and name.startswith(("layers.", "read.")):
                self.groups.setdefault(tuple(p.shape), []).append(p)
            else:
                lr = .008 if p.ndim != 2 else .0025 if name == "tokens.weight" else .0015
                adam.setdefault((lr, .1 if p.ndim == 2 else 0.), []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
                                      betas=(.9, .96), fused=next(model.parameters()).is_cuda)
        self.buffers = [ps[0].new_zeros(len(ps), *shape) for shape, ps in self.groups.items()]

    def flops(self):
        # Por iteración se calcula XXᵀ, su cuadrado y otro producto por X.
        return 2*NS*sum(len(g)*min(m, n)**2*(2*max(m, n) + min(m, n)) for (m, n), g in self.groups.items())

    @torch.no_grad()
    def step(self, i, steps):
        scale = min((i+1)/100, 1., .03 + .97*(1-i/(steps-1))/.45)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        beta, lr = min(.95, .85 + i/3000), .014 * scale
        for buf, ((m, n), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1-beta)
            grad.lerp_(buf, beta)
            x = grad / (grad.norm(dim=(-2, -1), keepdim=True) + 1e-7)
            if x.is_cuda:
                x = x.bfloat16()
            if m > n:
                x = x.mT
            for _ in range(NS):
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
                x = torch.baddbmm(x, b, x, beta=3.4445)
            update = (x.mT if m > n else x).float()
            torch._foreach_mul_(ps, 1 - .02*lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr*max(1., (m/n)**.5))
        return lr
