"""Monta y verifica el kit a partir de receta/ (adaptado de assemble.py de CalvoSeko, PR #283/#284, Apache-2.0).

Uso: python montar_kit.py --out KIT
Copia receta/ y el tokenizador oficial del repo. Comprueba cada fichero con checks.json, los cinco manifiestos de
modelo con la tabla PINS de verify_release.py y la compuerta con los registros del ajuste (gate-ck_025/050.json).
Los manifiestos se guardan como receta/scores/manifest-ck_NNN.json, como en la #283, porque el leaderboard toma
cualquier ck_NNN.json como resultado de lm-eval. No descarga nada.
"""
import argparse
import shutil
from pathlib import Path

from verify_release import PINS, check_fits, check_model, check_package, read, require, sha

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Carpeta nueva para el kit")
    args = parser.parse_args()
    src, dst = HERE / "receta", args.out
    dst.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(src / "checks.json", dst / "checks.json")
    for rel, expected in read(src / "checks.json").items():
        dest = dst / rel
        require(dest.resolve().is_relative_to(dst.resolve()), "Invalid output path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == "assets/tokenizer.json":
            path = HERE.parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
        elif rel in {f"scores/{cut}.json" for cut in PINS}:
            path = src / "scores" / ("manifest-" + Path(rel).name)
        else:
            path = src / rel
        require(sha(path) == expected, f"Source mismatch for {rel}")
        shutil.copyfile(path, dest)
    check_package(dst)
    for cut in PINS:
        check_model(dst, cut)
    check_fits(dst, HERE)
    print("Kit montado: receta, tokenizador, cinco manifiestos de modelo y compuerta verificados.")


if __name__ == "__main__":
    main()
