"""Identidad del parche apagado frente al ck_100 publicado. Se exige 0,0 exacto; si no, como mucho 4 veces el
ruido del publicado contra sí mismo, y ≤ 1e-5 en log-p y ≤ 1e-6 en p.

Uso: python compara_identidad_e5a.py PUBLICADO.pt PUBLICADO_BIS.pt APAGADO.pt
"""
import json
import sys

import torch

a, a2, b = (torch.load(p) for p in sys.argv[1:4])


def dif(x, y):
    lp = max(float((x[k] - y[k]).abs().max()) for k in ("a", "b"))
    p = max(float((x[k].exp() - y[k].exp()).abs().max()) for k in ("a", "b"))
    return lp, p


ruido, parche = dif(a, a2), dif(a, b)
exacto = parche == (0.0, 0.0)
ok = exacto or (parche[0] <= min(1e-5, max(4 * ruido[0], 0.0)) and parche[1] <= min(1e-6, max(4 * ruido[1], 0.0)))
print(json.dumps({"publicado_contra_publicado": {"max_dif_logp": ruido[0], "max_dif_p": ruido[1]},
                  "apagado_contra_publicado": {"max_dif_logp": parche[0], "max_dif_p": parche[1]},
                  "exacto": exacto, "ok": ok}))
sys.exit(0 if ok else 1)
