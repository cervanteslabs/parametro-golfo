"""Exporta el lector 8k sobre los tensores de Pícaro sin ejecutar código descargado."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
TOKENIZADOR = RAIZ / "tokenizer/spanislm-16k-baseline/tokenizer.json"
ORIGEN = "Mindcraft/picaro-minigolfo-s101"
REVISION = "8c7d3943719edc44598d0414ba0fd42aed7cffb4"
PESOS = {
    "ck_010": "9b010742647046e1a94419a2378cb67acfdf1fd1ad4561594959bfd0ad587673",
    "ck_025": "073516e19ca716a35a9cf20da0d3839bae8ce3e79bdb1a8319aa321869e6d47a",
    "ck_050": "a1ca9df6080676b80d1ad8146c4343c6aa2b580196e538c1f04429e68b77aea5",
    "ck_075": "b820e87df5298b4a2c15d7db369f3208f290e219b76a686a4ea8f90dd3b44fa7",
    "ck_100": "8995f332c28aa4ad869e6eef7587e1ffd6978a67be72839d75270ca4c7c1bf21",
}
SHA_TOKENIZADOR = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SHA_CONFIG = "c58ce73ad251334da9490287307f46059f09dbedc3bc1d8d3e0ac56864f0de8c"
MODULO = "modeling_golfo_frontier.py"
CONFIG_TOKENIZADOR = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "clean_up_tokenization_spaces": False,
}


def comprobar(ruta, esperado):
    with ruta.open("rb") as f:
        obtenido = hashlib.file_digest(f, "sha256").hexdigest()
    if obtenido != esperado:
        raise ValueError(f"SHA-256 inesperado para {ruta.name} ({obtenido})")


def configuracion(original):
    """Solo acepta la configuración de los cinco cortes publicados en la revisión fijada."""
    serializado = json.dumps(original, sort_keys=True).encode()
    if hashlib.sha256(serializado).hexdigest() != SHA_CONFIG:
        raise ValueError("Configuración distinta de la de Pícaro s101")
    return dict(original, max_position_embeddings=8192, attention_window=1000, copy_window=0)


def guardar_json(ruta, datos):
    ruta.write_text(json.dumps(datos, indent=2) + "\n", encoding="utf-8", newline="\n")


def exportar(corte, salida, solo_cache=False):
    from huggingface_hub import hf_hub_download

    destino = salida / corte
    if destino.exists() or destino.is_symlink():
        raise FileExistsError(f"Usa otra salida. Ya existe {destino}")
    comprobar(TOKENIZADOR, SHA_TOKENIZADOR)

    def obtener(nombre):
        return Path(hf_hub_download(
            ORIGEN, f"{corte}/{nombre}", revision=REVISION, local_files_only=solo_cache, token=False,
        ))

    config = configuracion(json.loads(obtener("config.json").read_text(encoding="utf-8")))
    pesos = obtener("model.safetensors")
    comprobar(pesos, PESOS[corte])
    salida.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=salida, prefix=".exportacion-") as temporal:
        carpeta = Path(temporal) / corte
        carpeta.mkdir()
        guardar_json(carpeta / "config.json", config)
        guardar_json(carpeta / "tokenizer_config.json", CONFIG_TOKENIZADOR)
        codigo = (AQUI / MODULO).read_text(encoding="utf-8")
        (carpeta / MODULO).write_text(codigo, encoding="utf-8", newline="\n")
        shutil.copyfile(TOKENIZADOR, carpeta / "tokenizer.json")
        shutil.copyfile(pesos, carpeta / "model.safetensors")
        comprobar(carpeta / "model.safetensors", PESOS[corte])
        comprobar(carpeta / "tokenizer.json", SHA_TOKENIZADOR)
        carpeta.rename(destino)
    return destino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("resultados/picaro-8192-s101"))
    parser.add_argument("--cortes", choices=PESOS, nargs="+", default=list(PESOS))
    parser.add_argument("--solo-cache", action="store_true", help="usa solo la caché local de Hugging Face")
    args = parser.parse_args()
    for corte in dict.fromkeys(args.cortes):
        print(exportar(corte, args.salida, args.solo_cache), flush=True)


if __name__ == "__main__":
    main()
