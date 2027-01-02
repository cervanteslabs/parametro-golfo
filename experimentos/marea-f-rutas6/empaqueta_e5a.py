"""Monta una variante de ck_100 de Marea F: enlaces a los shards, al índice y a los tokenizadores, el
modeling_marea.py parcheado y un config.json (el publicado, más e5_rutas y e5_receta con --rutas).

Uso: python empaqueta_e5a.py ORIGEN_CK100 DESTINO MODELING [--rutas]
"""
import json
import shutil
import sys
from pathlib import Path

orig, dst, mod = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rutas = "--rutas" in sys.argv[4:]
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for f in sorted(orig.iterdir()):
    if f.name in ("config.json", "modeling_marea.py") or f.name.startswith("."):
        continue
    (dst / f.name).symlink_to(f.resolve())
shutil.copyfile(mod, dst / "modeling_marea.py")
cfg = json.loads((orig / "config.json").read_text(encoding="utf-8"))
if rutas:
    cfg["e5_rutas"] = [[0, 0.5], [1, 0.1], [3, 0.1], [2, 0.1], [4, 0.1], [5, 0.1]]
    cfg["e5_receta"] = ("E5-A (Neorichi): 0,5·top-8 + 0,1·(8.º→9.º) + 0,1·(8.º→9.º si el margen < 0,5) + 0,1·top-9 "
                        "+ 0,1·top-10 + 0,1·top-7, receta «todas@0,5» del piloto de la #304 (VictorUceda)")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("EMPAQUETADO", dst, "rutas" if rutas else "apagado", sorted(p.name for p in dst.iterdir()))
