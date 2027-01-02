"""Criterio de la prueba de la PR #149 para E5-A, referido al ck_100 publicado en la misma prueba (semilla 123, 4×128):
futuro ≤ max(1e-5, 2 × el del publicado), lote < 5e-5 y logsumexp < 1e-5.

Uso: python compara_pr149_e5a.py PR149_E5A.json PR149_PUBLICADO.json
"""
import json
import sys

cand, base = (json.load(open(p)) for p in sys.argv[1:3])
tope = max(1e-5, 2 * base["future_diff"])
ok = cand["future_diff"] <= tope and cand["batch_diff"] < 5e-5 and cand["logsumexp_err"] < 1e-5
print(json.dumps({"e5a": cand, "publicado": base, "tope_futuro": tope, "ok": ok}))
sys.exit(0 if ok else 1)
