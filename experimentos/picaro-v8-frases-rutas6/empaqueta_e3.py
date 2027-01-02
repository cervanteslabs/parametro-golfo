# Construye un corte ck_100 de E3 a partir del ck_100 de picaro-v8 sin tocar sus pesos:
#   python empaqueta_e3.py ORIGEN DESTINO --inner6 0|1 --huecos N [--una-pasada] [--copiar] [--sin-parche]
# Los shards, el índice de safetensors y el tokenizador se enlazan (o se copian con --copiar); solo cambian config.json
# (claves e3_*, y use_inner_route_blend con --una-pasada) y modeling_picaro_v8.py (el original + frases32 + e3_parche).
import argparse
import hashlib
import json
import shutil
from pathlib import Path

AQUI = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("origen", type=Path)
ap.add_argument("destino", type=Path)
ap.add_argument("--inner6", type=int, default=1)
ap.add_argument("--huecos", type=int, default=96)
ap.add_argument("--una-pasada", action="store_true")
ap.add_argument("--copiar", action="store_true")
ap.add_argument("--sin-parche", action="store_true", help="deja el modeling de V8 intacto (reproducciones)")
a = ap.parse_args()

a.destino.mkdir(parents=True, exist_ok=True)
for f in sorted(a.origen.iterdir()):
    if f.name in ("config.json", "modeling_picaro_v8.py") or f.name.startswith("."):
        continue
    d = a.destino / f.name
    if d.exists() or d.is_symlink():
        d.unlink()
    if a.copiar:
        shutil.copy2(f, d)
    else:
        d.symlink_to(f.resolve())

cfg = json.loads((a.origen / "config.json").read_text(encoding="utf-8"))
if a.una_pasada:
    cfg["use_inner_route_blend"] = False
mod = (a.origen / "modeling_picaro_v8.py").read_text(encoding="utf-8")
if not a.sin_parche:
    cfg["e3_inner6"] = bool(a.inner6)
    cfg["e3_frases_slots"] = int(a.huecos)
    cfg["e3_receta"] = (
        "picaro-v8 (ArthurOstapenko #315/#316) sin reentrenar; Inner6 'todas@0,5' (VictorUceda #304/#306) si e3_inner6; "
        "capa de frases de CalvoSeko (#283/#284) en modo fijo, profundidad 32, con e3_frases_slots huecos si > 0"
    )
    extra = (AQUI / "frases32.py").read_text(encoding="utf-8") + (AQUI / "e3_parche.py").read_text(encoding="utf-8")
    mod = mod.rstrip("\n") + "\n\n\n# " + "=" * 117 + "\n# frases32.py (módulo compartido con el piloto)\n" + extra
(a.destino / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
(a.destino / "modeling_picaro_v8.py").write_text(mod, encoding="utf-8")
print("EMPAQUETADO", a.destino, {k: cfg.get(k) for k in ("e3_inner6", "e3_frases_slots", "use_inner_route_blend")},
      hashlib.sha256(mod.encode()).hexdigest()[:16])
