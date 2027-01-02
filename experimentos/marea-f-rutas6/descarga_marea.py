"""Descarga los cortes pedidos de Marea F (FranJAndreo/iberia-marea-rutas-foco-plus-f-s102@b435358c) y comprueba
el tamaño y el SHA-256 LFS de cada safetensors contra el Hub, y el SHA-256 de los módulos publicados.

Uso: python descarga_marea.py DESTINO ck_100 [ck_075 ...]
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO, REV = "FranJAndreo/iberia-marea-rutas-foco-plus-f-s102", "b435358c420ada878e314948208da28d922bf8e0"
MODULOS = {"ck_100/modeling_marea.py": "a9e7b2f23efb6620dc62a2fdd57ddbc3e5b0a6fcfa27cb5690c126754bda4206"}
dst, cortes = Path(sys.argv[1]), sys.argv[2:]
snapshot_download(REPO, revision=REV, local_dir=dst, token=False, max_workers=8,
                  allow_patterns=[f"{c}/*" for c in cortes] + ["LICENSE", "NOTICE*", "README.md"])
info = HfApi().model_info(REPO, revision=REV, files_metadata=True, token=False)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


malos = 0
for s in info.siblings:
    if not any(s.rfilename.startswith(c + "/") for c in cortes):
        continue
    p = dst / s.rfilename
    if s.rfilename.endswith(".safetensors"):
        ok = s.lfs is not None and p.stat().st_size == s.size and sha(p) == s.lfs.sha256
    elif s.rfilename in MODULOS:
        ok = sha(p) == MODULOS[s.rfilename]
    else:  # ficheros sin LFS: el SHA-1 de blob de git debe ser el del Hub
        data = p.read_bytes()
        ok = len(data) == s.size and hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == s.blob_id
    malos += not ok
    print(s.rfilename, s.size, "ok" if ok else "DISTINTO", flush=True)
if malos:
    sys.exit(f"{malos} ficheros distintos")
print("DESCARGA_COMPLETA", REV)
