"""Recreate the exact final evaluation layout from versioned public sources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def assemble(out):
    shutil.copytree(HERE/"receta",out)
    folder=out/"assets/ck_100"
    hashes=read(folder/"hashes.json")
    raw=HERE.parents[1]/"tokenizer/spanislm-16k-baseline/tokenizer.json"
    shutil.copyfile(raw,out/"assets/tokenizer.json")
    if read(folder/"config.json")["readout_weights"] != read(HERE/"gate-ck_050.json")["ema"]:
        raise ValueError("Gate EMA mismatch")
    if hashes["model-00001-of-00002.safetensors"] != read(HERE/"origen.json")["ck_100/model.safetensors"]:
        raise ValueError("NS5 weight mismatch")
    for name in ("config.json","modeling_w7ngj.py","model.safetensors.index.json","tokenizer_config.json","tokenizer.json"):
        if digest((out/"assets" if name=="tokenizer.json" else folder)/name)!=hashes[name]:
            raise ValueError(name)
    for k in ("NOTICE","LICENSE"):
        shutil.copyfile(HERE/k,out/k)
    files={p.relative_to(out).as_posix():digest(p) for p in out.rglob("*") if p.is_file()}
    (out/"checks.json").write_text(json.dumps(files,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    assemble(parser.parse_args().out)
    print("Configuración, código y tokenizador verificados")
