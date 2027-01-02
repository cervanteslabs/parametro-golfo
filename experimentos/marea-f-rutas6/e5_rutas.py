"""E5-A: parchea el modeling_marea.py publicado de ck_100 de Marea F (#325/#326, Apache-2.0) para leer 6 rutas.

Uso: python e5_rutas.py MODELING_PUBLICADO SALIDA_MODELING

Tres sustituciones exactas, cada una con recuento 1, el aviso de modificación de la §4b de Apache-2.0 tras la
línea 1 y compile(). Sin la clave `e5_rutas` en config.json, la salida es la publicada (3 rutas, 0,5/0,25/0,25).
"""
import hashlib
import sys
from pathlib import Path

BASE = "a9e7b2f23efb6620dc62a2fdd57ddbc3e5b0a6fcfa27cb5690c126754bda4206"
src, out = Path(sys.argv[1]), Path(sys.argv[2])
b = src.read_bytes()
assert hashlib.sha256(b).hexdigest() == BASE, "el módulo de partida no es el publicado en b435358c"
s = b.decode("utf-8")


def sub(s, old, new):
    c = s.count(old)
    if c != 1:
        raise SystemExit(f"recuento {c} para {old[:60]!r}")
    return s.replace(old, new)


# Aviso de modificación (Apache-2.0 §4b), justo después de la línea 1.
primera, resto = s.split("\n", 1)
s = primera + ("\n# Modificado por Neorichi el 1-ene-2027 (E5-A): rutas 3, 4 y 5 y la clave de config e5_rutas, "
               "para leer 6 rutas en ck_100. Sin e5_rutas, igual que el original.\n") + resto
# (a) anchura del reparto por ruta (línea 845 del publicado)
s = sub(s, "        k = self.moe_topk + int(route == 2)\n",
           "        k = self.moe_topk + _E5_EXTRA.get(route, 0)\n")
# (b) route_indices: las rutas 0-2 literales; las nuevas 3-5 antes de la guarda original (líneas 2451-2460)
s = sub(s, '''    if route == 0:
        return scores.topk(k, dim=-1).indices
    if route not in (1, 2):
        raise ValueError("Invalid inference route")
''', '''    if route == 0:
        return scores.topk(k, dim=-1).indices
    if route == 3:
        v, top = scores.topk(k + 1, dim=-1)
        last = torch.where(v[..., k-1] - v[..., k] < 0.5, top[..., k], top[..., k-1])
        return torch.cat((top[..., :k-1], last[..., None]), dim=-1)
    if route in (4, 5):
        return scores.topk(k + _E5_EXTRA[route], dim=-1).indices
    if route not in (1, 2):
        raise ValueError("Invalid inference route")
''')
# (c) la mezcla (línea 2470 del publicado)
s = sub(s, "        for route, weight in enumerate((0.5, 0.25, 0.25)):\n",
           "        for route, weight in _e5_rutas(self.config):\n")
s = s.rstrip() + '''


# ---- E5-A (Neorichi): mezcla de 6 rutas. Sin e5_rutas en el config, la mezcla publicada de 3 rutas. ----
# Rutas: 0 top-8; 1 8.º->9.º; 2 top-9; 3 8.º->9.º si sel[8.º] - sel[9.º] < 0,5 (regla de la #304); 4 top-10; 5 top-7.
_E5_EXTRA = {2: 1, 4: 2, 5: -1}


def _e5_rutas(config):
    r = getattr(config, "e5_rutas", None)
    if r is None:
        return tuple(enumerate((0.5, 0.25, 0.25)))
    r = tuple((int(a), float(w)) for a, w in r)
    if abs(sum(w for _, w in r) - 1.0) > 1e-12 or any(a not in range(6) for a, _ in r):
        raise ValueError("Invalid e5_rutas")
    return r
'''
compile(s, "modeling_marea.py", "exec")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(s, encoding="utf-8")
print("PARCHE_OK", hashlib.sha256(s.encode()).hexdigest(), "líneas", s.count("\n"))
