"""FLOPs de las comprobaciones de E3, medidos con torch.utils.flop_counter.FlopCounterMode, como mide picaro-v8.

Se mide en CPU (en FP32 el código de V8 hace las mismas operaciones en CPU y en GPU: sus ramas `is_cuda` solo
desactivan autocast) y con las mismas entradas de cada comprobación:
- identidad_e3.py: las filas de entreno 258.400 y 258.401, una a una, de 1.000 tokens;
- pr149.py y diag149.py: semilla 123 en CUDA, x (4×128), x[:1] (1×128) y x_fut (4×128).
La construcción del índice de frases (hash, ordenación y comparaciones con enteros) no son FLOPs y no se cuenta.

Uso: python flops_e3.py CORTE SALIDA.json
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

torch.set_num_threads(16)
ck, salida = sys.argv[1], sys.argv[2]
torch.manual_seed(123)
x = torch.randint(2, 16384, (4, 128), device="cuda")
x_fut = x.clone()
x_fut[:, 64:] = torch.randint(2, 16384, (4, 64), device="cuda")
x, x_fut = x.cpu(), x_fut.cpu()
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
rg = pq.ParquetFile(p).read_row_group(25, columns=["tokens"])  # filas [250.000, 260.000)
filas = torch.from_numpy(rg.column(0).combine_chunks().values.to_numpy().reshape(-1, 1001)[8400:8402, :1000]
                         .astype(np.int64))
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).eval()


def flops(inp):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(input_ids=inp)
    return int(fc.get_total_flops())


with torch.no_grad():
    m(input_ids=x[:1, :16])  # en E3 construye aquí el índice de frases, fuera de la medida
res = {"ck": ck, "x_4x128": flops(x), "x1_1x128": flops(x[:1]), "xfut_4x128": flops(x_fut),
       "fila_258400": flops(filas[0:1]), "fila_258401": flops(filas[1:2])}
open(salida, "w").write(json.dumps(res, indent=1) + "\n")
print("FLOPS", json.dumps(res), flush=True)
