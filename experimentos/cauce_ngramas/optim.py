"""Muon por grupos de igual forma y AdamW para embeddings, n-gramas, escalas y copia."""
import torch

NS = 5


class Optim:
    def __init__(self, model, batch=25):
        self.groups, adam = {}, {}
        for name, p in model.named_parameters():
            if p.ndim == 2 and not name.endswith("router.weight") and name.startswith(("layers.", "read.")):
                self.groups.setdefault(tuple(p.shape), []).append(p)
            else:
                emb, head = 0.007, 0.0014
                if name.startswith("ngram_mem."):
                    rates = (0.006, 0.08)
                elif p.ndim != 2:
                    rates = (0.008, 0.0)
                elif name == "tokens.weight":
                    rates = (emb, 0.1)
                else:
                    rates = (head, 0.1)
                adam.setdefault(rates, []).append(p)
        self.adam = torch.optim.AdamW(
            [dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
            betas=(0.9, 0.96 ** (batch / 100)),
            fused=next(model.parameters()).is_cuda,
        )
        self.buffers = [ps[0].new_zeros(len(ps), *shape) for shape, ps in self.groups.items()]

    def flops(self):
        return 2 * NS * sum(
            len(g) * min(m, n) ** 2 * (2 * max(m, n) + min(m, n))
            for (m, n), g in self.groups.items()
        )

    @torch.no_grad()
    def step(self, i, steps):
        warm, ramp = 30, 1000
        scale = min((i + 1) / warm, 1.0, 0.03 + 0.97 * (1 - i / max(1, steps - 1)) / 0.45)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        beta, lr = min(0.95, 0.85 + i / ramp), 0.010 * scale
        for buf, ((m, n), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1 - beta)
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
            torch._foreach_mul_(ps, 1 - 0.02 * lr)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr * max(1.0, (m / n) ** 0.5))
        return lr
