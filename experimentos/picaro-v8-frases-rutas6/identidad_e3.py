# Salida de un corte en 2 filas de entreno del tramo de calibración de V8 ([258.400, 262.400), ya declarado por V8):
#   python identidad_e3.py CORTE SALIDA.pt
# Con el parche apagado (e3_inner6 = false, e3_frases_slots = 0) la salida debe ser idéntica a la de picaro-v8.
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
rg = pq.ParquetFile(p).read_row_group(25, columns=["tokens"])  # filas [250.000, 260.000)
x = rg.column(0).combine_chunks().values.to_numpy().reshape(-1, 1001)[8400:8402, :1000].astype(np.int64)  # 258.400-1
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
with torch.no_grad():
    lp = torch.cat([m(torch.from_numpy(x[i:i + 1]).cuda()).logits.float().cpu() for i in range(2)])
torch.save(lp, sys.argv[2])
print("GUARDADO", sys.argv[1], tuple(lp.shape), float(lp.logsumexp(-1).abs().max()))
