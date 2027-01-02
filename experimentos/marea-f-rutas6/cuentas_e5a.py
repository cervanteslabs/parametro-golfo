"""Cuentas de E5-A (exactas, con enteros) y parada si lo añadido por las comprobaciones (C) pasa de 8,1e13.

Filas por comprobación (cada fila se rellena a 1.000 tokens en cada ruta):
- identidad: publicado dos veces y apagado una, en (2, 1000) y (4, 128): 3 × 6 filas con 3 rutas;
- verify_hf.py (sintético 4×128): 7 llamadas de 4 filas menos 3 de la de lote (x[:1]) = 25 filas con 6 rutas;
- pr149.py: x (4), x[:1] (1) y x_fut (4) = 9 filas, en E5-A (6 rutas) y en el publicado (3 rutas);
- medida de FLOPs: calentamiento + medida = 2 filas en cada uno.
Uso: python cuentas_e5a.py FLOPS_PUBLICADO.json FLOPS_E5A.json
"""
import json
import sys

f3, f6 = (json.load(open(p))["fila"] for p in sys.argv[1:3])
BASE_FLOPS, PILOTO_304 = 298211452237154574, 168933100000000
filas3 = 3 * 6 + 9 + 2
filas6 = 25 + 9 + 2
C = filas3 * f3 + filas6 * f6
total = BASE_FLOPS + PILOTO_304 + C
res = {"fila_3_rutas": f3, "fila_6_rutas": f6, "filas_3_rutas": filas3, "filas_6_rutas": filas6, "C": C,
       "piloto_304": PILOTO_304, "flops_total": total, "margen_hasta_3e17": 3 * 10**17 - total,
       "tokens": 745536000 + 1156000, "filas_repetidas": 245536 + 1156,
       "ok": C <= 81 * 10**12 and total <= 3 * 10**17}
print(json.dumps(res))
sys.exit(0 if res["ok"] else 1)
