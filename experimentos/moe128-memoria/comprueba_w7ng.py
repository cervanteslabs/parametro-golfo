"""Comprobaciones del checkpoint con memoria (en CPU, filas de entreno): causalidad, invariancia al lote, suma 1 y que
con la compuerta toda en la red la salida es la de moe128.

Uso: python comprueba_w7ng.py CK_MEMORIA CK_MOE128 [FILA]
"""
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

torch.set_num_threads(6)
ck, base = sys.argv[1], sys.argv[2]
fila = int(sys.argv[3]) if len(sys.argv) > 3 else 499_990
tok = np.load(os.environ.get("GOLFO_TOKENS", r"C:\llm7\golfo\cache\tokens.npy"), mmap_mode="r")
x = torch.tensor(np.array(tok[fila:fila + 2, :400]).astype(np.int64))

m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).eval()
with torch.no_grad():
    a = m(x[:1]).logits[0]
    b = m(x[1:2]).logits[0]
    ab = m(x).logits
    print("suma 1: max |logsumexp|", float(a.logsumexp(-1).abs().max()))
    print("lote: max dif fila 0", float((ab[0] - a).abs().max()), " fila 1", float((ab[1] - b).abs().max()))
    y = x[:1].clone()
    y[0, 250] = (y[0, 250] + 7) % 16384
    c = m(y).logits[0]
    print("causalidad: max dif antes de t=250", float((c[:250] - a[:250]).abs().max()),
          " despues", float((c[250:] - a[250:]).abs().max()))
    # compuerta toda en la red
    m.ng_g2.weight.zero_()
    m.ng_g2.bias.fill_(-1e4)
    m.ng_g2.bias[0] = 1e4
    if hasattr(m, "ng_gh"):
        m.ng_gh.weight.zero_()
    d = m(x[:1]).logits[0]
del m
r = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, dtype=torch.float32).eval()
with torch.no_grad():
    e = r(x[:1]).logits[0].float()
print("memoria apagada vs moe128: max dif", float((d - e).abs().max()))
y0 = x[0, 1:]
print("nll fila con memoria", float(-a[:-1].gather(-1, y0[:, None]).mean()), " moe128", float(-e[:-1].gather(-1, y0[:, None]).mean()))
