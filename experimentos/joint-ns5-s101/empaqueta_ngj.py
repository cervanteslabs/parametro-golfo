"""Mete en un checkpoint del entreno conjunto las tablas de la memoria que le tocan (Paola-Golfo, Apache-2.0).

ck_010 -> S1, ck_025 -> S3, ck_050 -> S6 (solo filas que la red ya habia visto en ese corte), ck_075/ck_100 -> R.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

TABLA_CORTE = {"ck_010": "S1", "ck_025": "S3", "ck_050": "S6", "ck_075": "R", "ck_100": "R"}


def empaqueta(ck: Path, tablas: Path, dst: Path, nom: str):
    dst.mkdir(parents=True, exist_ok=True)
    for f in ck.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copyfile(f, dst / f.name)
    sd = load_file(str(ck / "model.safetensors"))
    tabs = torch.load(tablas / f"{nom}.pt", map_location="cpu", weights_only=True)
    info = json.loads((tablas / f"{nom}.json").read_text())
    sd.update({k: v.contiguous() for k, v in tabs.items()})
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((ck / "config.json").read_text(encoding="utf-8"))
    cfg["ngram_sizes"] = info["sizes"]
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (dst / "memoria.json").write_text(json.dumps({"tabla": nom, **info}, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tablas", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cortes", default="ck_010,ck_025,ck_050,ck_075,ck_100")
    ap.add_argument("--tabla", default="", help="forzar una tabla (pruebas)")
    a = ap.parse_args()
    for c in a.cortes.split(","):
        nom = a.tabla or TABLA_CORTE[c]
        empaqueta(a.run / c, a.tablas, a.salida / c, nom)
        print(c, "<-", nom, flush=True)


if __name__ == "__main__":
    main()
