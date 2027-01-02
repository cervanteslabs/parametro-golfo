"""Prueba el cargador portátil de Hugging Face (prepare_hub.py de la #284) con nuestra red y nuestra compuerta.

Uso: python prueba_hub.py KIT MODELOS HUB CORTE...
Para cada corte monta la carpeta del Hub: config, tokenizador y modeling portátil de prepare_hub.py, más nuestro
model.safetensors enlazado. La carga, que reconstruye el índice en CPU y comprueba su SHA-256, y sus logits deben
coincidir con los de la exportación evaluada de dos ficheros. Se usan 2 filas de ENTRENO, nunca el examen.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

kit, models, hub = map(Path, sys.argv[1:4])
cuts = sys.argv[4:]
if not (hub / cuts[0] / "modeling_w7ngj.py").exists():
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "prepare_hub.py"), "--kit", str(kit),
                    "--out", str(hub)], check=True)
shard = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                        revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
rows = pq.ParquetFile(shard).read_row_group(0, columns=["tokens"]).slice(0, 2)["tokens"].to_pylist()
x = torch.tensor(np.stack(rows)[:, :600], dtype=torch.long, device="cuda")
out = {}
for cut in cuts:
    dst = hub / cut / "model.safetensors"
    if not dst.exists():
        os.link(models / cut / "model-00001-of-00002.safetensors", dst)
    t = time.time()
    with torch.no_grad():
        a = AutoModelForCausalLM.from_pretrained(str(hub / cut), trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
        la = a(input_ids=x).logits
        t_hub = time.time() - t
        del a
        torch.cuda.empty_cache()
        b = AutoModelForCausalLM.from_pretrained(str(models / cut), trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
        lb = b(input_ids=x).logits
        del b
        torch.cuda.empty_cache()
    out[cut] = {"max_abs_diff_logits": float((la - lb).abs().max()), "segundos_hub": round(t_hub, 1)}
    print("HUB", cut, json.dumps(out[cut]), flush=True)
json.dump(out, open(hub / "prueba_hub.json", "w"), indent=2)
print("PRUEBA_HUB_OK" if all(v["max_abs_diff_logits"] < 1e-4 for v in out.values()) else "PRUEBA_HUB_DIFIERE")
