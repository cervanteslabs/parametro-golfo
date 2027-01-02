"""Boundary-safe causal n-gram feature feeder for Picaro V6 joint training.

Crediting `moe128-memoria-conjunta` (pablosanchezcontento-afk, PR #267/#268, Apache-2.0).
Supports arbitrary batch/micro sizes (including `B=48, micro=48`) by cleanly splitting any rare
microbatch that straddles a 62,400-row chunk boundary or the 500,000-row epoch wrap so NO row
ever queries a table containing itself or unseen future rows.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch

from modeling_picaro_v6 import ng_feats_v6

TRAMO = 62_400
N_MAX = 500_000


def table_name_for_row(g: int) -> str | None:
    ep, r = divmod(g, N_MAX)
    ch = r // TRAMO
    if ep == 0:
        return None if ch == 0 else f"S{ch}"
    return f"L{ch}"


class TablasV6:
    def __init__(self, root: Path, orders: list[int], device: str, max_gpu: int = 2):
        self.root = Path(root)
        self.orders = list(orders)
        self.device = device
        self.max_gpu = max_gpu
        self.gpu: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

    def _get(self, name: str) -> dict[str, torch.Tensor]:
        if name in self.gpu:
            self.gpu.move_to_end(name)
            return self.gpu[name]
        while len(self.gpu) >= self.max_gpu:
            self.gpu.popitem(last=False)
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
        d = torch.load(self.root / f"{name}.pt", map_location="cpu", weights_only=True)
        d = {k: v.to(self.device, non_blocking=True) for k, v in d.items()}
        self.gpu[name] = d
        print(f"[joint-mem] loaded table {name} onto {self.device}", flush=True)
        return d

    def _feats_contiguous(self, name: str | None, ids: torch.Tensor, y: torch.Tensor):
        b, t = ids.shape
        k = len(self.orders)
        if name is None:
            z = torch.zeros((b, t, k), device=ids.device, dtype=torch.float32)
            return z.bool(), z + 1.0, z.clone(), z.clone(), z.clone()
        (f, B, S, M, A), _ = ng_feats_v6(self._get(name), self.orders, ids, y)
        return f, B, S, M, A

    @torch.no_grad()
    def feats(self, ids: torch.Tensor, y: torch.Tensor, g0: int):
        n = ids.size(0)
        n0 = table_name_for_row(g0)
        n1 = table_name_for_row(g0 + n - 1)
        if n0 == n1:
            return self._feats_contiguous(n0, ids, y)
        # Rare straddling microbatch (e.g. wrap at row 500,000): split into contiguous runs
        parts = []
        i = 0
        while i < n:
            cur = table_name_for_row(g0 + i)
            j = i + 1
            while j < n and table_name_for_row(g0 + j) == cur:
                j += 1
            parts.append(self._feats_contiguous(cur, ids[i:j], y[i:j]))
            i = j
        return tuple(torch.cat([p[idx] for p in parts], dim=0) for idx in range(5))
