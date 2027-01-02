import base64
import hashlib
import io
import json
import os
import pathlib
import sys
import time
import urllib.request
import zipfile

rev = "910664b16bc0a6fc16741aa61326f7d9acf93e90"
p = pathlib.Path("/tmp/parametro-golfo")
p.mkdir(exist_ok=True)
os.chdir(p)
for i in range(3):
    try:
        raw = urllib.request.urlopen(
            "https://codeload.github.com/cervanteslabs/parametro-golfo/zip/" + rev,
            timeout=30,
        ).read()
        break
    except Exception:
        if i == 2:
            raise
        time.sleep(2**i)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    prefix = z.namelist()[0].split("/")[0] + "/"
    for item in z.namelist():
        rel = item[len(prefix) :]
        if os.environ["PILOT"] == "1" and rel.startswith("evals/"):
            continue
        if item.endswith("/") or not rel.startswith(
            ("evals/bpb_heldout/", "tokenizer/spanislm-16k-baseline/")
        ):
            continue
        dest = pathlib.Path(rel)
        if not dest.resolve().is_relative_to(p):
            raise ValueError("path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(item))
with zipfile.ZipFile(io.BytesIO(base64.b64decode(os.environ.pop("PAYLOAD")))) as zip2:
    zip2.extractall()

for file, expected in json.loads(pathlib.Path("required.json").read_text()).items():
    assert hashlib.sha256(pathlib.Path(file).read_bytes()).hexdigest() == expected, file
os.execv(sys.executable, [sys.executable, "-u", "server.py"])
