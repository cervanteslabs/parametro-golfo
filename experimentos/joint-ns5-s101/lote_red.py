"""Invariancia al lote: compara evaluar dos filas juntas o por separado, con la red sola y con la memoria."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ck = sys.argv[1]
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).cuda().eval()
mod = sys.modules[type(m).__module__]
cache = Path(os.environ.get("MINIGOLFO_CACHE", "resultados/joint-ns5-s101/datos"))
tok = np.memmap(cache / "shard_0_tokens.uint16", dtype=np.uint16, mode="r").reshape(-1, 1001)
x = torch.from_numpy(np.asarray(tok[[123, 45678]], dtype=np.int64)).cuda()[:, :1000]
y = x[:, 1:]


def informe(nom, fn):
    a = fn(x).float()
    s = torch.cat([fn(x[:1]).float(), fn(x[1:]).float()])
    d = (a - s).abs()
    pa = a.exp()
    tv = 0.5 * (pa - s.exp()).abs().sum(-1)  # distancia de variacion total por posicion
    nb = -a[:, :-1].gather(-1, y[..., None]).squeeze(-1)
    ns = -s[:, :-1].gather(-1, y[..., None]).squeeze(-1)
    print(f"{nom}: dif. máx. log-p {d.max().item():.3g} | posiciones con dif. > 1e-3: {(d.amax(-1) > 1e-3).sum().item()} "
          f"de {d.shape[0] * d.shape[1]} | variación total máx. {tv.max().item():.3g} | nll del token correcto: "
          f"junto {nb.mean().item():.6f}, separado {ns.mean().item():.6f}, dif. máx. por token {(nb - ns).abs().max().item():.3g}",
          flush=True)


with torch.no_grad():
    informe("red sola", lambda z: mod.w7_dist_full(m, z)[0])
    informe("con memoria", lambda z: m(z).logits)
