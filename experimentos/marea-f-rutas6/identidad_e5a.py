"""Salida de un corte en tokens sintéticos: randint(2, 16384, (2, 1000)) y (4, 128), semilla 123.

Uso: python identidad_e5a.py CORTE SALIDA.pt
"""
import sys

import torch
from transformers import AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
g = torch.Generator().manual_seed(123)
a = torch.randint(2, 16384, (2, 1000), generator=g)
b = torch.randint(2, 16384, (4, 128), generator=g)
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True, dtype=torch.float32).cuda().eval()
with torch.no_grad():
    la = m(a.cuda()).logits.float().cpu()
    lb = m(b.cuda()).logits.float().cpu()
torch.save({"a": la, "b": lb}, sys.argv[2])
print("GUARDADO", sys.argv[1], tuple(la.shape), tuple(lb.shape), float(la.logsumexp(-1).abs().max()))
