"""Memoria de n-gramas de Paola-Golfo: tablas de conteo de las filas de entreno ya vistas. Codigo original.

Para cada longitud de contexto c guarda, ordenadas:
  ctx_c.npy  / ctxn_c.npy : clave del contexto (c tokens) y veces que aparece seguido de un token
  ctxs_c.npy             : suma de las apariciones de sus siguientes guardados (solo contextos con S > 0, ver abajo)
  par_c.npy  / parn_c.npy : clave (contexto, siguiente) y sus apariciones
Solo se guardan las entradas vistas al menos MINC veces. Las tablas ctx con S se guardan filtradas (S > 0) en
ctxf_c / ctxfn_c / ctxs_c, que son las que usan el entreno y el modelo.
Clave: hash de 64 bits del contexto con los 14 bits bajos sustituidos por el siguiente token (vocabulario 16.384).

Uso: python ngram_tablas.py --rangos 0:62400 --salida C:/llm7/golfo/ngram/S1 [--cmin 3 --cmax 7]
     python ngram_tablas.py --solo-s --salida C:/llm7/golfo/ngram/R499200   (anade S a unas tablas ya hechas)
"""
import argparse, json, time
from pathlib import Path
import numpy as np

P = np.uint64(0x9E3779B97F4A7C15)
LOW = np.uint64((1 << 14) - 1)
CMAX = 7
MINC = 2


def mezcla(h: np.ndarray) -> np.ndarray:
    """Mezcla final de splitmix64: todos los bits del hash dependen de todos los tokens."""
    h = h ^ (h >> np.uint64(30))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    h = h ^ (h >> np.uint64(27))
    h = h * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def hash_ctx(x: np.ndarray, c: int) -> np.ndarray:
    """x [filas, L] uint64 -> hash del contexto de c tokens que precede a cada posicion j = c..L-1: [filas, L-c]."""
    L = x.shape[1]
    h = np.full((x.shape[0], L - c), np.uint64(c), dtype=np.uint64)
    for k in range(c):
        h = h * P + x[:, k:L - c + k] + np.uint64(1)
    return mezcla(h) & ~LOW


def uniq(keys: np.ndarray):
    keys.sort()
    b = np.flatnonzero(np.diff(keys)) + 1
    st = np.concatenate([[0], b])
    n = np.diff(np.concatenate([st, [keys.size]]))
    k = keys[st]
    ok = n >= MINC
    return k[ok], n[ok].astype(np.uint32)


def suma_siguientes(ck, cn, pk, pn):
    """S de cada contexto = suma de las cuentas de sus siguientes guardados; devuelve las tablas ctx filtradas a S>0."""
    hi = pk & ~LOW
    st = np.concatenate([[0], np.flatnonzero(np.diff(hi)) + 1])
    uh, us = hi[st], np.add.reduceat(pn.astype(np.int64), st)
    i = np.searchsorted(uh, ck).clip(max=uh.size - 1)
    S = np.where(uh[i] == ck, us[i], 0)
    keep = S > 0
    return ck[keep], cn[keep], np.minimum(S[keep], cn[keep]).astype(np.uint32)


def construye(tok, rangos, cs, salida: Path):
    t0 = time.time()
    n_pos = lambda c: sum(b - a for a, b in rangos) * (tok.shape[1] - c)
    info = dict(rangos=rangos, cs=cs, minc=MINC, P=int(P), entradas={})
    for c in cs:
        res = {}
        for nom in ("ctx", "par"):
            keys = np.empty(n_pos(c), dtype=np.uint64)
            o = 0
            for a, b in rangos:
                for r0 in range(a, b, 25_000):
                    x = np.array(tok[r0:min(b, r0 + 25_000)]).astype(np.uint64)
                    h = hash_ctx(x, c)
                    if nom == "par":
                        h |= x[:, c:]
                    keys[o:o + h.size] = h.ravel()
                    o += h.size
            res[nom] = uniq(keys)
            del keys
        ck, cn = res["ctx"]
        pk, pn = res["par"]
        np.save(salida / f"par_{c}.npy", pk)
        np.save(salida / f"parn_{c}.npy", pn)
        fk, fn, fs = suma_siguientes(ck, cn, pk, pn)
        np.save(salida / f"ctxf_{c}.npy", fk)
        np.save(salida / f"ctxfn_{c}.npy", fn)
        np.save(salida / f"ctxs_{c}.npy", fs)
        info["entradas"][f"ctx_{c}"] = int(fk.size)
        info["entradas"][f"par_{c}"] = int(pk.size)
        print(f"c={c}: contextos {fk.size:,}  pares {pk.size:,}  {round(time.time() - t0)} s", flush=True)
    (salida / "info.json").write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rangos", default=None, help="a:b[,c:d...] filas [a,b) a contar")
    ap.add_argument("--filas", type=int, default=None, help="equivale a --rangos 0:FILAS")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cmin", type=int, default=1)
    ap.add_argument("--cmax", type=int, default=CMAX)
    ap.add_argument("--solo-s", action="store_true")
    ap.add_argument("--tokens", default=r"C:\llm7\golfo\cache\tokens.npy")
    a = ap.parse_args()
    cs = list(range(a.cmin, a.cmax + 1))
    if a.solo_s:
        for c in cs:
            ck, cn = np.load(a.salida / f"ctx_{c}.npy"), np.load(a.salida / f"ctxn_{c}.npy")
            pk, pn = np.load(a.salida / f"par_{c}.npy"), np.load(a.salida / f"parn_{c}.npy")
            fk, fn, fs = suma_siguientes(ck, cn, pk, pn)
            np.save(a.salida / f"ctxf_{c}.npy", fk)
            np.save(a.salida / f"ctxfn_{c}.npy", fn)
            np.save(a.salida / f"ctxs_{c}.npy", fs)
            print(f"c={c}: contextos con S>0 {fk.size:,}", flush=True)
        (a.salida / "s_hecho.txt").write_text("ok")
        return
    if a.filas is not None:
        rangos = [(0, min(a.filas, 500_000))]
    else:
        rangos = [tuple(int(v) for v in r.split(":")) for r in a.rangos.split(",")]
    assert all(0 <= x < y <= 500_000 for x, y in rangos)
    a.salida.mkdir(parents=True, exist_ok=True)
    tok = np.load(a.tokens, mmap_mode="r")
    construye(tok, rangos, cs, a.salida)


if __name__ == "__main__":
    main()
