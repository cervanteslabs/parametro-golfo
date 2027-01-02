"""Comprobacion rapida de un checkpoint empaquetado: carga como en el examen (trust_remote_code, float32),
mira que las probabilidades sumen 1 y compara la nll con y sin memoria en unas filas de entreno."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ck_mem, ck_red = Path(sys.argv[1]), Path(sys.argv[2])
filas = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1000,250000,499990").split(",")]
cache = Path(os.environ.get("MINIGOLFO_CACHE", "resultados/joint-ns5-s101/datos"))
tok = np.memmap(cache / "shard_0_tokens.uint16", dtype=np.uint16, mode="r").reshape(-1, 1001)
x = torch.from_numpy(np.asarray(tok[filas], dtype=np.int64)).cuda()
ids, y = x[:, :-1], x[:, 1:]
res = {}
for nom, ck in (("memoria", ck_mem), ("red", ck_red)):
    m = AutoModelForCausalLM.from_pretrained(str(ck), trust_remote_code=True, dtype=torch.float32).cuda().eval()
    with torch.no_grad():
        lp = m(ids).logits.float()
    s = lp.exp().sum(-1)
    nll = -lp.gather(-1, y[..., None]).squeeze(-1)
    res[nom] = nll
    print(f"{nom}: suma p en [{s.min().item():.6f}, {s.max().item():.6f}]  nll media {nll.mean().item():.4f}  "
          f"tablas: {sorted(k for k, _ in m.named_buffers() if k.startswith('ng_'))[:3]}", flush=True)
    del m
    torch.cuda.empty_cache()
print("mejora media nll (red - memoria):", (res["red"] - res["memoria"]).mean().item())
