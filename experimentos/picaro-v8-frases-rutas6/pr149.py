"""Comprobación de la PR #149 en GPU FP32 sobre un checkpoint HF (igual que _run_quick_pr149_check de alberti-v4).

Uso: python pr149.py RUTA_CK SALIDA.json
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

ck, salida = sys.argv[1], sys.argv[2]
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
torch.manual_seed(123)
x = torch.randint(2, 16384, (4, 128), device="cuda")
x_fut = x.clone()
x_fut[:, 64:] = torch.randint(2, 16384, (4, 64), device="cuda")
with torch.no_grad():
    l4 = m(x).logits
    l1 = m(x[:1]).logits
    lf = m(x_fut).logits
res = {
    "future_diff": float((l4[:, :64] - lf[:, :64]).abs().max().item()),
    "batch_diff": float((l4[:1] - l1).abs().max().item()),
    "logsumexp_err": float(l4.logsumexp(dim=-1).abs().max().item()),
    "resolve_max_length": getattr(m.config, "max_position_embeddings", None),
}
res["ok"] = res["future_diff"] < 1e-5 and res["batch_diff"] < 5e-5 and res["logsumexp_err"] < 1e-5
open(salida, "w").write(json.dumps(res, indent=2) + "\n")
print("PR149", json.dumps(res))
