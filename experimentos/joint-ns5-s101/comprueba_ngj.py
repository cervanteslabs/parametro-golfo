"""Comprobaciones de un checkpoint empaquetado del entreno conjunto, en filas de entreno (nunca el examen):
causalidad, invariancia al lote, suma 1 y que con la compuerta toda en la red la salida es la de moe128."""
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
V = m.config.vocab_size
with torch.no_grad():
    a = m(x).logits
    x2 = x.clone()
    x2[:, 250] = (x2[:, 250] + 7) % V
    b = m(x2).logits
    print("causalidad: dif. máx. antes del token 250 =", (a[:, :250] - b[:, :250]).abs().max().item(),
          "| en 250 y después =", (a[:, 250:] - b[:, 250:]).abs().max().item())
    c0, c1 = m(x[:1]).logits, m(x[1:]).logits
    print("lote: dif. máx. =", max((a[:1] - c0).abs().max().item(), (a[1:] - c1).abs().max().item()))
    print("suma 1: |logsumexp| máx. =", a.logsumexp(-1).abs().max().item())
    red = mod.w7_dist_full(m, x)[0].float()
    m.ng_g2.bias.data[0] = 1e4
    m.ng_gh.weight.data.zero_()
    d = m(x).logits
    print("compuerta toda en la red: dif. máx. con la red sola =", (d - red).abs().max().item())
    y = x[:, 1:]
    nll = lambda lp: -lp[:, :-1].gather(-1, y[..., None]).mean().item()
    print(f"nll en estas filas: con memoria {nll(a):.4f}, red sola {nll(red):.4f}")
