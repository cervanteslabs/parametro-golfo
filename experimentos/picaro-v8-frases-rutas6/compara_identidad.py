# Compara la salida del parche apagado con la de V8, tomando como referencia el ruido de V8 contra sí mismo
# (dos ejecuciones del mismo corte: las sumas atómicas de la GPU no son deterministas).
#   python compara_identidad.py V8.pt V8_BIS.pt APAGADO.pt
import json
import sys

import torch

a, a2, b = (torch.load(p) for p in sys.argv[1:4])
dif = lambda x, y: (float((x - y).abs().max()), float((x.exp() - y.exp()).abs().max()))
ruido, parche = dif(a, a2), dif(a, b)
ok = parche[0] <= max(1e-5, 4 * ruido[0]) and parche[1] <= max(1e-6, 4 * ruido[1])
print(json.dumps({"v8_contra_v8": {"max_dif_logp": ruido[0], "max_dif_p": ruido[1]},
                  "apagado_contra_v8": {"max_dif_logp": parche[0], "max_dif_p": parche[1]}, "ok": ok}))
sys.exit(0 if ok else 1)
