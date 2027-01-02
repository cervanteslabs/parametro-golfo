"""Monta la carpeta ck_100 de llull-mezcla a partir de dos cortes ya publicados.

Uso:
  python montar_mezcla.py --final DIR_CK100 --prev DIR_CK075 --out DIR_SALIDA [--alpha 0.05] [--link]

La salida es plana, como exigen evaluar_ejecucion.py y verificar.py (pesos y config en la raíz):
  DIR_SALIDA/config.json              (LlullMezclaConfig; lleva dentro los config.json de los dos modelos)
  DIR_SALIDA/modeling_llull_mezcla.py
  DIR_SALIDA/tokenizer.json, tokenizer_config.json (copiados de --final)
  DIR_SALIDA/final__<archivo>          (pesos, índice y .py de --final)
  DIR_SALIDA/prev__<archivo>           (pesos, índice y .py de --prev)
Con --link se usan enlaces duros en lugar de copias (mismo disco).
Autor: Greg3001. Licencia: Apache-2.0.
"""
import argparse
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def _place(src, dst, link):
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


SKIP = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def _copy_flat(src, out, prefix, link):
    for name in sorted(os.listdir(src)):
        s = os.path.join(src, name)
        if os.path.isfile(s) and name not in SKIP and not name.endswith(".md"):
            _place(s, os.path.join(out, prefix + name), link)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--online", action="store_true", help="mezclador en línea (fixed share); apagado por defecto")
    ap.add_argument("--estilo-rutas", default="picaro", choices=["picaro", "marea"])
    ap.add_argument("--rutas-prev", default=None, help='receta JSON [[top_k|null, peso], ...] para el previo')
    ap.add_argument("--rutas", default=None, help='receta JSON de rutas, p. ej. [[null,null,0.5],["swap67",null,0.125]]')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    _copy_flat(a.final, a.out, "final__", a.link)
    _copy_flat(a.prev, a.out, "prev__", a.link)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        s = os.path.join(a.final, name)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(a.out, name))
    shutil.copy2(os.path.join(HERE, "modeling_llull_mezcla.py"), os.path.join(a.out, "modeling_llull_mezcla.py"))

    with open(os.path.join(a.final, "config.json"), encoding="utf-8") as fh:
        fcfg = json.load(fh)
    with open(os.path.join(a.prev, "config.json"), encoding="utf-8") as fh:
        pcfg = json.load(fh)
    cfg = {
        "architectures": ["LlullMezclaForCausalLM"],
        "auto_map": {
            "AutoConfig": "modeling_llull_mezcla.LlullMezclaConfig",
            "AutoModelForCausalLM": "modeling_llull_mezcla.LlullMezclaForCausalLM",
        },
        "model_type": "llull_mezcla",
        "alpha": a.alpha,
        "final_prefix": "final__",
        "prev_prefix": "prev__",
        "final_config": fcfg,
        "prev_config": pcfg,
        "vocab_size": fcfg.get("vocab_size", 16384),
        # lm-eval toma de aquí la longitud máxima de ventana; sin ella usa 2048 y el modelo final solo admite 1000.
        "max_position_embeddings": min(fcfg.get("max_position_embeddings", 1000), pcfg.get("max_position_embeddings", 1000)),
        "bos_token_id": fcfg.get("bos_token_id", 1),
        "eos_token_id": fcfg.get("eos_token_id", 1),
        "torch_dtype": "float32",
    }
    if a.estilo_rutas != "picaro":
        cfg["route_style"] = a.estilo_rutas
    if a.rutas_prev:
        cfg["prev_route_mix"] = json.loads(a.rutas_prev)
        cfg["prev_chunk"] = 4
    if a.rutas:
        cfg["route_mix"] = json.loads(a.rutas)
    if a.online:
        cfg.update({"online": True, "online_temps": [0.9, 1.1], "online_w0": [0.91, 0.05, 0.02, 0.02],
                    "online_eta": 1.0, "online_gamma": 0.001, "online_reset_id": 1})
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    print("OK", a.out, "alpha", a.alpha, "online", a.online)


if __name__ == "__main__":
    main()
