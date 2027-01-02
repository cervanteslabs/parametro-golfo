"""Receta final de ck_100 (congelada a priori, antes de examinar): la salida del paquete ck_100 del A (ajuste de Iker
con --ng-joint, rutas6) se mezcla en probabilidad 0,95/0,05 con la del paquete ck_075 del mismo entreno y después se
restan ln 256 nats a <bos>/<eos> (ids 0 y 1) y se renormaliza.
Usa sin cambios los módulos de Neorichi (#355, Apache-2.0): la penalización es la de la #325 (FranciscoAndreo) y la
mezcla con el corte anterior la de la #329 (Greg3001; idea de CalvoSeko, #288/#289).
Carpeta plana: prev__model.safetensors es el model.safetensors del paquete ck_075, byte a byte, y su config.json va
dentro del nuestro, en e7_prev_config.
Uso: python montar_final.py PAQ_CK100 PAQ_CK075 DESTINO DIR_MODULOS_NEORICHI"""
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

o100, o075, dst, mods = (Path(a) for a in sys.argv[1:5])
MODS = {"modeling_fin_texto.py": "965e0790c3d57fddce6dd5fca40d0b788251add000c4de58c990686fe9bf1176",
        "modeling_fin_texto_mezcla.py": "028e35af2a2f5fa8c4896f062a6924635a8eed86014da3d08ba56c82f31928ea"}


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link(src, d):
    try:
        os.link(src, d)
    except OSError:
        shutil.copyfile(src, d)


assert not dst.exists(), dst
dst.mkdir(parents=True)
for f in sorted(o100.iterdir()):
    if f.is_file() and f.name != "config.json" and not f.name.startswith("."):
        link(f, dst / f.name)
for name, digest in MODS.items():
    shutil.copyfile(mods / name, dst / name)
    assert sha256(dst / name) == digest, name
for name in ("modeling_golfo_ultra.py", "configuration_golfo_ultra.py"):
    assert sha256(o100 / name) == sha256(o075 / name), f"{name} distinto en ck_075"
link(o075 / "model.safetensors", dst / "prev__model.safetensors")
c075 = json.loads((o075 / "config.json").read_text(encoding="utf-8"))
cfg = json.loads((o100 / "config.json").read_text(encoding="utf-8"))
assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_golfo_ultra.GolfoUltraForCausalLM", cfg["auto_map"]
assert cfg["posthoc_rutas_mode"] == "rutas6" and c075["posthoc_rutas_mode"] == "none"
assert cfg["bos_token_id"] == 0 and cfg["eos_token_id"] == 1
diff = sorted(k for k in set(cfg) | set(c075) if cfg.get(k) != c075.get(k))
print("claves distintas ck_100/ck_075:", diff, flush=True)
cfg["auto_map"]["AutoModelForCausalLM"] = "modeling_fin_texto_mezcla.GolfoUltraFinTextoMezcla"
cfg["architectures"] = ["GolfoUltraFinTextoMezcla"]
cfg["e7_pen_especiales"] = math.log(256)
cfg["e7_mezcla_prev"] = 0.05
cfg["e7_prev_config"] = c075
cfg["e7_receta"] = ("Paola: 0,95*p100 + 0,05*p075 en probabilidad (p100 = paquete ck_100 del A con rutas6; p075 = su "
                    "ck_075, ruta única), como la #329 (Greg3001); después ln 256 a <bos>/<eos> y renormalización, la "
                    "penalización de la #325 (FranciscoAndreo). Módulos de Neorichi (#355) sin cambios.")
(dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("MONTADO", dst, sorted(p.name for p in dst.iterdir()), flush=True)
