"""Criterios de señal temprana por tarea y métrica.

Uso: python analisis.py metricas.jsonl modelos.tsv > informe.md

Para cada tarea y métrica (acc, acc_char, bpb_ok) sobre los ck_100 de todos los modelos:
  sobre_azar   modelos cuyo intervalo de Wilson al 95 % queda por encima del azar
  mono         Spearman medio entre checkpoint y puntuación (FineWeb2, arXiv 2506.20920)
  orden        Kendall entre el orden de modelos en ck_050→ck_075 y ck_075→ck_100 (FineWeb2, arXiv 2506.20920)
  pares        fracción de pares de modelos con diferencia pareada significativa (|z| > 1,96)
  snr          dispersión relativa entre modelos / error típico relativo por ítems
  tau_bpb      Kendall entre la métrica y el BPB del examen (positivo = mismo orden)
"""
import json
import math
import sys
from collections import defaultdict
from itertools import combinations

from scipy.stats import kendalltau, spearmanr

MAYOR_ES_MEJOR = {"acc": True, "acc_char": True, "bpb_ok": False}


def wilson_inf(p, n, z=1.96):
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / (1 + z * z / n)


def z_pareado(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    return 0.0 if var == 0 else m / math.sqrt(var / n)


def main():
    filas = [json.loads(l) for l in open(sys.argv[1])]
    bpb_examen = {}
    for l in open(sys.argv[2]).read().strip().split("\n")[1:]:
        c = l.split("\t")
        bpb_examen[c[1]] = float(c[4])

    datos = defaultdict(dict)  # (tarea) -> {(modelo, ck): fila}
    for f in filas:
        modelo, ck = f["ejecucion"].rsplit("_ck_", 1)
        datos[f["tarea"]][(modelo, int(ck))] = f

    salida = []
    for tarea, por_ej in sorted(datos.items()):
        finales = {m: f for (m, ck), f in por_ej.items() if ck == 100}
        if len(finales) < 3:
            continue
        modelos = sorted(finales)
        n = next(iter(finales.values()))["n"]
        azar = next(iter(finales.values()))["azar"]
        for met, mayor in MAYOR_ES_MEJOR.items():
            vals = {m: finales[m][met] for m in modelos}
            signo = 1 if mayor else -1
            fila = {"tarea": tarea, "metrica": met, "n": n, "azar": azar,
                    "min": min(vals.values()), "max": max(vals.values()), "modelos": len(modelos)}
            if met != "bpb_ok":
                fila["sobre_azar"] = sum(wilson_inf(v, n) > azar for v in vals.values())
            monos = []
            for m in modelos:
                serie = sorted((ck, f[met]) for (mm, ck), f in por_ej.items() if mm == m)
                if len(serie) >= 4:
                    monos.append(signo * spearmanr([c for c, _ in serie], [v for _, v in serie]).statistic)
            fila["mono"] = sum(monos) / len(monos) if monos else float("nan")
            fila["mono_n"] = len(monos)
            # Consistencia del orden (FineWeb2): Kendall entre el orden de modelos en checkpoints seguidos
            # de la segunda mitad del entrenamiento, con los modelos que tienen los tres.
            taus = []
            for c1, c2 in ((50, 75), (75, 100)):
                comunes = [m for m in modelos if (m, c1) in por_ej and (m, c2) in por_ej]
                if len(comunes) >= 4:
                    taus.append(kendalltau([por_ej[(m, c1)][met] for m in comunes],
                                           [por_ej[(m, c2)][met] for m in comunes]).statistic)
            fila["orden"] = sum(taus) / len(taus) if taus else float("nan")
            items = {m: finales[m][met + "_items"] for m in modelos}
            zs = [abs(z_pareado(items[a], items[b])) for a, b in combinations(modelos, 2)]
            fila["pares"] = sum(z > 1.96 for z in zs) / len(zs)
            media = sum(vals.values()) / len(vals)
            se = []
            for m in modelos:
                x = items[m]
                mu = sum(x) / len(x)
                se.append(math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1) / len(x)))
            fila["snr"] = ((max(vals.values()) - min(vals.values())) / abs(media)) / ((sum(se) / len(se)) / abs(media))
            con_bpb = [m for m in modelos if m in bpb_examen]
            fila["tau_bpb"] = kendalltau([signo * vals[m] for m in con_bpb], [-bpb_examen[m] for m in con_bpb]).statistic
            salida.append(fila)

    print("| Tarea | Métrica | n | Azar | Mín | Máx | Sobre azar | Mono | Orden | Pares | SNR | τ BPB |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for f in sorted(salida, key=lambda f: (f["metrica"], -f["pares"])):
        sa = f"{f['sobre_azar']}/{f['modelos']}" if "sobre_azar" in f else "—"
        print(f"| {f['tarea']} | {f['metrica']} | {f['n']} | {f['azar']:.3f} | {f['min']:.3f} | {f['max']:.3f} | {sa} | "
              f"{f['mono']:.2f} ({f['mono_n']}) | {f['orden']:.2f} | {f['pares']:.2f} | {f['snr']:.1f} | {f['tau_bpb']:.2f} |")
    json.dump(salida, open(sys.argv[1].replace(".jsonl", "_analisis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
