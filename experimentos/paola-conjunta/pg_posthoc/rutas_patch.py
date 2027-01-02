"""Per-call route selection, including todas@0.5 (#320), without shared mutable model state."""
from contextvars import ContextVar

import torch
import torch.nn.functional as F

ROUTES = {
    "none": (("normal", 1.),),
    "rutas3": (("normal", .5), ("swap", .25), ("plus1", .25)),
    "rutas6": (("normal", .5), ("swap", .1), ("margin", .1), ("plus1", .1), ("plus2", .1), ("minus1", .1)),
}
ROUTE = ContextVar("posthoc_route", default="normal")


def route_pick(logits: torch.Tensor, bias: torch.Tensor, k: int, raw: bool, route: str) -> tuple:
    scores = logits.sigmoid()
    selection = (logits if raw else scores) + bias
    if route in ("swap", "margin"):
        vals, order = selection.topk(k + 1, dim=-1)
        idx = order[:, :k].clone()
        change = (vals[:, k - 1] - vals[:, k]) < (.5 if route == "margin" else float("inf"))
        idx[:, -1] = torch.where(change, order[:, k], idx[:, -1])
    else:
        n = k + {"plus1": 1, "plus2": 2, "minus1": -1}[route]
        idx = selection.topk(n, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    return scores, idx, w / w.sum(-1, keepdim=True).clamp_min(1e-6)


def expert_tiles(xs: torch.Tensor, counts: torch.Tensor, up: torch.Tensor, down: torch.Tensor,
                 align: int, act) -> torch.Tensor:
    """Fixed-width FP32 bmm tiles replace thousands of small CUDA launches per layer."""
    blocks = (counts + align - 1) // align
    expert = torch.repeat_interleave(blocks)
    skip = (blocks.cumsum(0) * align - counts.cumsum(0))
    start = F.pad(skip[:-1], (1, 0))
    dest = torch.arange(len(xs), device=xs.device) + torch.repeat_interleave(start, counts)
    padded = xs.new_zeros(len(expert) * align, xs.size(1)).index_copy_(0, dest, xs)
    outputs = []
    for x, e in zip(padded.view(len(expert), align, -1).split(512), expert.split(512)):
        h = torch.bmm(x, up[e].transpose(1, 2))
        if callable(act):
            h = act(h)
        else:
            h = h.relu().square() if act == "relu2" else F.silu(h)
        outputs.append(torch.bmm(h, down[e].transpose(1, 2)))
    return torch.cat(outputs).flatten(0, 1)[dest]
