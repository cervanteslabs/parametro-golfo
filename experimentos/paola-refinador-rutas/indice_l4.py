"""Índice de frases y excepciones BPE sin el tramo 4 [249.600, 312.000), para calibrar en ck_100.

1. Reconstruye el índice completo (filas 0–499.999) con el mismo código que _rebuild_index de E3, pero leyendo
   cache/tokens.npy, y comprueba que su digest es el _INDEX_DIGEST del paquete (mismas filas y mismo índice).
2. Construye el índice con las 437.600 filas restantes y la matriz de pares BPE penalizados sin las excepciones
   observadas solo en el tramo 4. Lo guarda para cache_cal100.py.
Solo CPU. No usa nada del examen.
"""
import importlib.util, sys, time
from pathlib import Path
import numpy as np
import torch

E3 = Path(r"C:\llm7\golfo\paola_casa\e3\ck_100")
TOK = r"C:\llm7\golfo\cache\tokens.npy"
SALIDA = Path(r"C:\llm7\golfo\paola_casa\tablas_l4\indice_l4.pt")
TRAMO4 = (249_600, 312_000)


def modulo_e3():
    spec = importlib.util.spec_from_file_location("paola_e3_modeling", E3 / "modeling_w7ngj.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["paola_e3_modeling"] = mod
    spec.loader.exec_module(mod)
    return mod


def indice(mod, rangos):
    tok = np.load(TOK, mmap_mode="r")
    n = sum(b - a for a, b in rangos)
    arr = torch.empty((n, 1001), dtype=torch.int16)
    i = 0
    for a, b in rangos:
        for r0 in range(a, b, 20_000):
            r1 = min(b, r0 + 20_000)
            arr[i:i + r1 - r0].numpy()[:] = np.asarray(tok[r0:r1], dtype=np.int16)
            i += r1 - r0
    assert i == n
    keys = torch.empty((n, 997), dtype=torch.int32)
    for j in range(0, n, 4096):
        x = arr[j:j + 4096]
        keys[j:j + len(x)] = mod.hash4(x[:, :997], x[:, 1:998], x[:, 2:999], x[:, 3:1000])
    values, order = keys.flatten().sort(stable=True)
    del keys
    bins = torch.arange((1 << 25) + 1, dtype=torch.int32)
    offset = torch.searchsorted(values, bins, out_int32=True)
    del values, bins
    pos = torch.empty(len(order), dtype=torch.int32)
    for j in range(0, len(pos), 4_000_000):
        v = order[j:j + 4_000_000].int()
        pos[j:j + len(v)] = v + 4 * (v // 997) + 3
    del order
    invalid = torch.from_numpy(mod.conflicts(E3 / "tokenizer.json"))
    return dict(corpus=arr.flatten(), offset=offset, position=pos, invalid_bpe=invalid)


def main():
    torch.set_num_threads(10)
    mod = modulo_e3()
    t0 = time.time()
    full = indice(mod, [(0, 500_000)])
    dig = mod._index_digest(full)
    print(f"digest del índice completo {dig} (paquete {mod._INDEX_DIGEST}) {time.time() - t0:.0f} s", flush=True)
    if dig != mod._INDEX_DIGEST:
        sys.exit("DIGEST_DISTINTO")
    del full
    t0 = time.time()
    red = indice(mod, [(0, TRAMO4[0]), (TRAMO4[1], 500_000)])
    adm = mod.clear_observed(red["invalid_bpe"], red["corpus"])
    print(f"índice sin tramo 4: {red['corpus'].numel() // 1001} filas, {red['position'].numel()} posiciones; "
          f"pares penalizados {int(adm.sum())} ({time.time() - t0:.0f} s)", flush=True)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"corpus": red["corpus"], "offset": red["offset"], "position": red["position"],
                "invalid_bpe": red["invalid_bpe"], "admissible": adm, "excluye": TRAMO4}, SALIDA)
    print("INDICE_OK", flush=True)


if __name__ == "__main__":
    main()
