"""FLOPs por fila de un corte de Marea, medidos con torch.utils.flop_counter.FlopCounterMode en GPU FP32.

Marea rellena cada fila a 1.000 tokens en cada ruta (FocusMixin.forward), así que el coste de una llamada es
(filas) × (coste de una fila), sea cual sea la longitud. Se mide una fila sintética de 1.000 tokens, después de una
llamada de calentamiento (una fila más, que también se cuenta en las cuentas).

Uso: python flops_e5a.py CORTE SALIDA.json
"""
import json
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ck, salida = sys.argv[1], sys.argv[2]
g = torch.Generator().manual_seed(7)
x = torch.randint(2, 16384, (1, 1000), generator=g).cuda()
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).cuda().eval()
with torch.no_grad():
    m(x[:, :16])  # calentamiento (una fila rellenada a 1.000 tokens en cada ruta)
    with FlopCounterMode(display=False) as fc:
        m(x)
res = {"ck": ck, "rutas": len(getattr(m.config, "e5_rutas", None) or [0, 1, 2]), "fila": int(fc.get_total_flops())}
open(salida, "w").write(json.dumps(res, indent=1) + "\n")
print("FLOPS", json.dumps(res), flush=True)
