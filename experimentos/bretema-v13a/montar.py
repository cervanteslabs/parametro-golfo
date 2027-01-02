"""Monta el lector v13a a partir del corte original descargado localmente."""
import argparse
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent


def montar(base, salida):
    salida.mkdir(parents=True, exist_ok=False)
    unchanged = (
        'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
        'special_tokens_map.json',
    )
    for nombre in unchanged:
        origen = base / nombre
        destino = salida / nombre
        try:
            destino.hardlink_to(origen)
        except OSError:
            shutil.copyfile(origen, destino)
    for nombre in ('config.json', 'modeling_golfo_ultra.py', 'configuration_golfo_ultra.py'):
        shutil.copyfile(base / nombre, salida / nombre)
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(HERE / 'lector.patch')],
                   cwd=salida, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('salida', type=Path)
    args = parser.parse_args()
    montar(args.base, args.salida)
