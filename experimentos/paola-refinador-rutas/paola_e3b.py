"""E3 de Paola (versión final sin C1): E2 con más candidatos por cubo en el índice de frases de C2.

Parte de la exportación de E2 (C2 + índice en la CPU + mezcla final con ck_075 en ck_100) y solo cambia
los parámetros de búsqueda del índice (candidatos por cubo y profundidad) y, si se pide, el peso de ck_075.
Elegidos en desarrollo con filas de entrenamiento no vistas por ck_050 (>= 383.488).
"""
import argparse, json, os
from pathlib import Path

E2 = Path(r"C:\llm7\golfo\paola_casa\e2")
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")


def sustituye(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dest", type=Path, required=True)
    a.add_argument("--candidatos", type=int, default=1536)
    a.add_argument("--profundidad", type=int, default=32)
    a.add_argument("--peso-anterior", type=float, default=0.05)
    a.add_argument("--cortes", default=",".join(CUTS))
    x = a.parse_args()
    x.dest.mkdir(parents=True, exist_ok=True)
    for cut in x.cortes.split(","):
        src, o = E2 / cut, x.dest / cut
        o.mkdir(exist_ok=False)
        for f in src.iterdir():
            if f.name not in ("modeling_w7ngj.py", "config.json"):
                os.link(f, o / f.name)
        code = (src / "modeling_w7ngj.py").read_text(encoding="utf8")
        code = sustituye(code, "def lookup(ids,stream,offset,position,slots=96,depth=32):",
                         f"def lookup(ids,stream,offset,position,slots={x.candidatos},depth={x.profundidad}):"
                         "  # Paola: 96 y 32 en #284")
        if cut == "ck_100":
            code = sustituye(code, "    PESO_ANTERIOR = 0.05\n", f"    PESO_ANTERIOR = {x.peso_anterior!r}\n")
        compile(code, "modeling_w7ngj.py", "exec")
        (o / "modeling_w7ngj.py").write_text(code, encoding="utf8", newline="\n")
        cfg = json.loads((src / "config.json").read_text(encoding="utf8"))
        cfg["paola_candidatos"] = x.candidatos
        cfg["paola_profundidad"] = x.profundidad
        (o / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
        print("E3_OK", cut, flush=True)


if __name__ == "__main__":
    main()
