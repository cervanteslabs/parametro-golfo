"""Diagnostico: cuantas elecciones de expertos (top-k del router) cambian al evaluar dos filas juntas o por separado,
y lo cerca que estaban del empate. Sin tocar el modelo: solo se recalcula el router antes de cada capa MoE."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ck = sys.argv[1]
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).cuda().eval()
mod = sys.modules[type(m).__module__]
cache = Path(os.environ.get("MINIGOLFO_CACHE", "resultados/joint-ns5-s101/datos"))
tok = np.memmap(cache / "shard_0_tokens.uint16", dtype=np.uint16, mode="r").reshape(-1, 1001)
x = torch.from_numpy(np.asarray(tok[[123, 45678]], dtype=np.int64)).cuda()[:, :1000]
capas = [l for l in m.layers]
Cls = type(capas[0])
orig = Cls._route_moe
rec = []


def parche(self, z, tok_bal_w, use_grouped_mm):
    xx = z.flatten(0, 1).float()
    sel = F.linear(xx, self.router.weight.float()) + self.router_bias.float()
    v, i = sel.topk(self.moe_topk + 1, dim=-1)
    rec.append((i[:, :-1].sort(-1).values.view(z.shape[0], z.shape[1], -1), (v[:, -2] - v[:, -1]).view(z.shape[0], z.shape[1]),
                sel.abs().max().item(), self.router_bias.float().abs().max().item()))
    return orig(self, z, tok_bal_w, use_grouped_mm)


Cls._route_moe = parche
with torch.no_grad():
    rec.clear(); mod.w7_dist_full(m, x); junto = list(rec)
    rec.clear(); mod.w7_dist_full(m, x[:1]); s0 = list(rec)
    rec.clear(); mod.w7_dist_full(m, x[1:]); s1 = list(rec)
tot = 0
for li, (a, b0, b1) in enumerate(zip(junto, s0, s1)):
    ia, gap, smax, bmax = a
    ib = torch.cat([b0[0], b1[0]])
    cambia = (ia != ib).any(-1)
    n = int(cambia.sum())
    tot += n
    g = gap[cambia]
    print(f"capa {li:2d}: elecciones distintas en {n:4d} de {cambia.numel()} posiciones | hueco k/k+1 mediano en ellas "
          f"{(g.median().item() if n else float('nan')):.2e} | hueco mínimo global {gap.min().item():.2e} | "
          f"|score| máx. {smax:.1f} | |sesgo router| máx. {bmax:.3f}")
print("total de elecciones distintas:", tot)
