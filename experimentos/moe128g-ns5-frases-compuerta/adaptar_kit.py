#!/usr/bin/env python3
"""Adapta el kit de frases-compuerta-s101 (CalvoSeko, PR #283/#284, Apache-2.0) a nuestra red.

  python adaptar_kit.py KIT_ORIGINAL VERIFY_RELEASE_ORIGINAL KIT_NUEVO VERIFY_RELEASE_NUEVO

Lo único que cambia es la red: el primer fichero de cada corte (model-00001-of-00002.safetensors)
pasa a ser nuestro model.safetensors, del repo interpolado
neorichi/minigolfo-moe128g-ns5-memoria-conjunta-interp-s101 en la revisión 762ded1. En ese repo,
ck_010..ck_075 son los de moe128g-ns5-memoria-conjunta (#286) y ck_100 es el interpolado de la #287.
El índice de frases (model-00002) solo depende de las filas, así que se exige que salga idéntico al suyo.
Los config.json se quedan, de momento, con su compuerta; fijar_compuerta.py pone la nuestra después.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "neorichi/minigolfo-moe128g-ns5-memoria-conjunta-interp-s101"
REV = "762ded1ce1502b49b72dba50b32995317ac9e29b"
NEURAL = "model-00001-of-00002.safetensors"
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    src, vr_src, dst, vr_dst = map(Path, sys.argv[1:5])
    assert not dst.exists()
    shutil.copytree(src, dst)
    info = HfApi().model_info(REPO, revision=REV, files_metadata=True)
    ours = {s.rfilename.split("/")[0]: s.lfs.sha256 for s in info.siblings if s.rfilename.endswith("/model.safetensors")}
    assert sorted(ours) == list(CUTS), ours
    # rebuild.py: nuestra red como origen del primer fichero; enlace duro en lugar de copia para no duplicar 25 GB.
    rb = dst / "rebuild.py"
    code = rb.read_text(encoding="utf-8")
    for old, new in (('BASE="Pablosc528/minigolfo-moe128-memoria-conjunta-s101"', f'BASE="{REPO}"'),
                     ('REV="b5e20944bd8478e69000e213cde74d63394693f4"', f'REV="{REV}"'),
                     ("                shutil.copyfile(source,dest)\n            elif k==M:\n",
                      "                try:\n                    os.link(source,dest)\n"
                      "                except OSError:\n                    shutil.copyfile(source,dest)\n"
                      "            elif k==M:\n")):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    rb.write_text(code, encoding="utf-8")
    pins = {}
    for cut in CUTS:
        hp = dst / "assets" / cut / "hashes.json"
        h = json.loads(hp.read_text(encoding="utf-8"))
        h[NEURAL] = ours[cut]
        hp.write_text(json.dumps(h, indent=2) + "\n", encoding="utf-8")
        pins[cut] = sha(hp)
    checks = json.loads((dst / "checks.json").read_text(encoding="utf-8"))
    for rel in list(checks):
        checks[rel] = sha(dst / rel)
    (dst / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    # verify_release.py: PINS con nuestros hashes.json; el JSON de lm-eval aún no existe (ceros).
    vr = vr_src.read_text(encoding="utf-8")
    block = "PINS = {\n" + "".join(f'    "{c}": ("{pins[c]}",\n               "{"0" * 64}"),\n' for c in CUTS) + "}\n"
    vr, n = re.subn(r"PINS = \{\n.*?\n\}\n", block, vr, count=1, flags=re.S)
    assert n == 1
    vr_dst.write_text(vr, encoding="utf-8")
    print("kit adaptado:", dst, "| red:", {c: ours[c][:12] for c in CUTS})


if __name__ == "__main__":
    main()
