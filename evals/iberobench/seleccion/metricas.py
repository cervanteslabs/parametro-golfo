"""Saca de los samples de lm-eval varias métricas por tarea y ejecución.

Uso: python metricas.py res/NOMBRE [res/NOMBRE2 ...] > metricas.jsonl

Por cada samples_*.jsonl de opción múltiple calcula, con las log-probabilidades
que guarda lm-eval:
  acc       argmax de la log-prob de cada opción
  acc_char  log-prob dividida entre caracteres de la opción (acc_norm de lm-eval)
  acc_byte  log-prob dividida entre bytes UTF-8 de la opción
  bpb_ok    bits por byte de la opción correcta (Signal and Noise, arXiv 2508.13144)
y la tasa de azar (1 / número de opciones).
"""
import glob
import json
import math
import os
import sys


def argumentos(s):
    a = s["arguments"]
    if isinstance(a, dict):
        return [(v["arg_0"], v["arg_1"]) for _, v in sorted(a.items(), key=lambda kv: int(kv[0].split("_")[-1]))]
    return [tuple(x) for x in a]


def objetivo(s, conts):
    t = s["target"]
    if isinstance(t, list):
        t = t[0]
    if isinstance(t, str):
        if t.isdigit():
            t = int(t)
        else:
            iguales = [i for i, c in enumerate(conts) if c.strip() == t.strip()]
            if len(iguales) != 1:
                raise ValueError(f"objetivo {t!r} no coincide con una sola opción en doc {s['doc_id']}")
            t = iguales[0]
    if not isinstance(t, int) or not 0 <= t < len(conts):
        raise ValueError(f"objetivo raro en doc {s['doc_id']}: {s['target']!r}")
    return t


def por_fichero(ruta):
    with open(ruta, encoding="utf-8") as f:
        filas = [json.loads(l) for l in f]
    tarea = os.path.basename(ruta)[len("samples_"):].rsplit("_", 1)[0]
    if not filas or "filtered_resps" not in filas[0]:
        return None
    aciertos = {"acc": [], "acc_char": [], "acc_byte": []}
    bpb, azar = [], []
    for s in filas:
        args = argumentos(s)
        resps = s["filtered_resps"]
        if len(args) == 1:
            # Una sola continuación (LAMBADA): acierta si es la greedy.
            ll, greedy = float(resps[0][0]), resps[0][1] in (True, "True")
            for nombre in aciertos:
                aciertos[nombre].append(int(greedy))
            bpb.append(-ll / (math.log(2) * len(args[0][1].encode())))
            azar.append(0.0)
            continue
        lls = [float(r[0]) for r in resps]
        if len(lls) != len(args):
            raise ValueError(f"{ruta}: {len(lls)} respuestas para {len(args)} opciones")
        conts = [c for _, c in args]
        t = objetivo(s, conts)
        for nombre, norma in (("acc", lambda c: 1), ("acc_char", len), ("acc_byte", lambda c: len(c.encode()))):
            punt = [ll / max(norma(c), 1) for ll, c in zip(lls, conts)]
            aciertos[nombre].append(int(max(range(len(punt)), key=punt.__getitem__) == t))
        bpb.append(-lls[t] / (math.log(2) * len(conts[t].encode())))
        azar.append(1 / len(lls))
    n = len(filas)
    out = {"tarea": tarea, "n": n, "azar": sum(azar) / n, "bpb_ok": sum(bpb) / n}
    for k, v in aciertos.items():
        out[k] = sum(v) / n
        out[k + "_items"] = v
    out["bpb_ok_items"] = bpb
    return out


def main():
    for carpeta in sys.argv[1:]:
        ficheros = sorted(glob.glob(os.path.join(carpeta, "**", "samples_*.jsonl"), recursive=True))
        if not ficheros:
            raise SystemExit(f"sin samples en {carpeta}")
        for f in ficheros:
            m = por_fichero(f)
            if m is not None:
                m["ejecucion"] = os.path.basename(os.path.normpath(carpeta))
                print(json.dumps(m))


if __name__ == "__main__":
    main()
