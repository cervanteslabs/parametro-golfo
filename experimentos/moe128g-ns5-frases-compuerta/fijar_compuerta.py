#!/usr/bin/env python3
"""Pone en el kit y en las exportaciones la compuerta reajustada con fit_gate.py sobre nuestra red.

  python fijar_compuerta.py KIT FITS MODELOS

Como en la PR #284, la media móvil tras el primer tramo (gate-ck_025.json) es la compuerta de ck_050,
y la del final del segundo tramo (gate-ck_050.json), la de ck_075 y ck_100. ck_010 y ck_025 usan la
regla fija y su compuerta no interviene. Se actualizan los hashes del kit, sus PINS y los config.json de MODELOS.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
DESTINO = {"ck_050": "ck_025", "ck_075": "ck_050", "ck_100": "ck_050"}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    kit, fits, models = map(Path, sys.argv[1:4])
    for cut, fit in DESTINO.items():
        log = json.loads((fits / f"gate-{fit}.json").read_text(encoding="utf-8"))
        assert log["cut"] == fit and log["rows"] == 1024 and log["params"] == 483 and log["seed"] == 101
        cp = kit / "assets" / cut / "config.json"
        cfg = json.loads(cp.read_text(encoding="utf-8"))
        assert cfg["readout_mode"] == "full" and cfg["pair_penalty"] == 7.0
        assert cfg["readout_weights"].keys() == log["ema"].keys()
        cfg["readout_weights"] = log["ema"]
        cp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    pins = {}
    for cut in CUTS:
        hp = kit / "assets" / cut / "hashes.json"
        h = json.loads(hp.read_text(encoding="utf-8"))
        h["config.json"] = sha(kit / "assets" / cut / "config.json")
        hp.write_text(json.dumps(h, indent=2) + "\n", encoding="utf-8")
        pins[cut] = sha(hp)
        if models.exists():
            d = models / cut / "config.json"
            d.unlink(missing_ok=True)
            shutil.copyfile(kit / "assets" / cut / "config.json", d)
    checks = json.loads((kit / "checks.json").read_text(encoding="utf-8"))
    for rel in list(checks):
        checks[rel] = sha(kit / rel)
    (kit / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    vr_path = Path(__file__).resolve().parent / "verify_release.py"
    vr = vr_path.read_text(encoding="utf-8")
    for cut in CUTS:
        vr, n = re.subn(rf'("{cut}": \(")[0-9a-f]{{64}}(")', rf"\g<1>{pins[cut]}\g<2>", vr, count=1)
        assert n == 1, cut
    vr_path.write_text(vr, encoding="utf-8")
    print("compuerta fijada:", {c: sha(kit / "assets" / c / "config.json")[:12] for c in CUTS})


if __name__ == "__main__":
    main()
