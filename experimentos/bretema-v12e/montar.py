"""Monta el lector final sin ejecutar código del modelo ni modificar los pesos."""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def montar(actual, previo, salida):
    salida.mkdir(parents=True, exist_ok=False)
    datos = {}
    for carpeta, prefijo in [(actual, ""), (previo, "anterior.")]:
        mapa = json.loads((carpeta / "model.safetensors.index.json").read_text())["weight_map"]
        for nombre in sorted(set(mapa.values())):
            bloque = load_file(carpeta / nombre)
            if set(bloque) != {k for k, v in mapa.items() if v == nombre}:
                raise ValueError(nombre)
            for k, valor in bloque.items():
                if prefijo + k in datos:
                    raise ValueError(k)
                datos[prefijo + k] = valor
    save_file(datos, salida / "model.safetensors", metadata={"format": "pt"})
    print("Elementos serializados", sum(v.numel() for v in datos.values()))
    for nombre in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(actual / nombre, salida / nombre)
    for nombre in ("config.json", "modeling_marea.py", "LICENSE", "NOTICE"):
        shutil.copyfile(Path(__file__).parent / nombre, salida / nombre)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("actual", "previo", "salida"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    montar(args.actual, args.previo, args.salida)
