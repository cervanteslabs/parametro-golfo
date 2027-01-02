# Descarga Mindcraft/picaro-v8 en la revisión fijada y comprueba el SHA-256 de cada safetensors contra el del Hub;
# deja también en la caché el fichero de entreno fijado (revisión y SHA-256) que usan el piloto y frases32.
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO, REV = "Mindcraft/picaro-v8", "ae0d9b433b184d23a78885e857457b1af3abc0a6"
dst = Path(sys.argv[1])
snapshot_download(REPO, revision=REV, local_dir=dst, token=False, max_workers=8)
info = HfApi().model_info(REPO, revision=REV, files_metadata=True, token=False)
malos = 0
for s in info.siblings:
    if s.rfilename.endswith(".safetensors"):
        h = hashlib.sha256()
        with open(dst / s.rfilename, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        ok = s.lfs is not None and h.hexdigest() == s.lfs.sha256
        malos += not ok
        print(s.rfilename, h.hexdigest()[:16], "ok" if ok else "DISTINTO", flush=True)
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", repo_type="dataset", token=False)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
assert h == "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766", h
print("entreno ok", flush=True)
if malos:
    sys.exit(f"{malos} safetensors con SHA-256 distinto")
print("DESCARGA_COMPLETA", sum(1 for s in info.siblings), "ficheros")
