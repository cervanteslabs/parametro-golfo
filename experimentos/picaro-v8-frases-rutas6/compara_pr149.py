# Criterio de la prueba de la PR #149 para E3, referido a V8 en la misma prueba (semilla 123, 4×128).
# V8 sin tocar ya mueve el pasado ~1e-5 en log-probabilidad al cambiar el futuro, aunque con la misma entrada da
# exactamente lo mismo: es numérico, del reparto de tokens por experto, no una fuga lógica (ver diag149.py).
#   python compara_pr149.py PR149_E3.json PR149_V8.json
import json
import sys

e3, v8 = (json.load(open(p)) for p in sys.argv[1:3])
tope = max(1e-5, 2 * v8["future_diff"])
ok = e3["future_diff"] <= tope and e3["batch_diff"] < 5e-5 and e3["logsumexp_err"] < 1e-5
print(json.dumps({"e3": e3, "v8": v8, "tope_futuro": tope, "ok": ok}))
sys.exit(0 if ok else 1)
