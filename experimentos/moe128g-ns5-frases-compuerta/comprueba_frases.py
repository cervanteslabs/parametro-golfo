"""Causalidad y normalización del corte con frases en filas de ENTRENO (las primeras del índice: hay coincidencias).

Uso: python comprueba_frases.py RUTA_CK SALIDA.json
Se cambian los tokens desde la posición 300 y se mide cuánto cambian los logits anteriores (debe ser ~0),
la suma de probabilidades (logsumexp ~0) y la coherencia entre lote de 2 y lote de 1.
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

ck, salida = sys.argv[1], sys.argv[2]
shard = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                        revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
rows = pq.ParquetFile(shard).read_row_group(0, columns=["tokens"]).slice(0, 2)["tokens"].to_pylist()
x = torch.tensor(np.stack(rows)[:, :600], dtype=torch.long, device="cuda")
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
g = torch.Generator(device="cuda").manual_seed(123)
x_fut = x.clone()
x_fut[:, 300:] = torch.randint(2, 16384, (2, 300), device="cuda", generator=g)
with torch.no_grad():
    l2 = m(input_ids=x).logits
    l1 = m(input_ids=x[:1]).logits
    lf = m(input_ids=x_fut).logits
    nll = torch.nn.functional.cross_entropy(l2[:, :-1].reshape(-1, l2.size(-1)), x[:, 1:].reshape(-1)).item()
res = {"future_diff": float((l2[:, :300] - lf[:, :300]).abs().max()),
       "batch_diff": float((l2[:1] - l1).abs().max()),
       "logsumexp_err": float(l2.logsumexp(-1).abs().max()),
       "nll_filas_entreno": nll}
res["ok"] = res["future_diff"] < 1e-5 and res["batch_diff"] < 5e-5 and res["logsumexp_err"] < 1e-4
open(salida, "w").write(json.dumps(res, indent=2) + "\n")
print("COMPRUEBA", json.dumps(res))
