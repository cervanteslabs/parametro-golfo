"""Tablas de n-gramas de la memoria conjunta en CPU, con el mismo formato y reglas que nube/p2/tablas_gpu.py.

Uso:
  --verifica : reconstruye las tablas R (500.000 filas) del orden 7 y las compara con las guardadas en E3 ck_100.
  --juego L4 : todas las filas menos el tramo 4 [249.600, 312.000), para calibrar en ck_100 sin que la memoria
               contenga las filas de calibración (continuación de la 2.ª época, que cae en el tramo 4).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\llm7\golfo\nube\p2")
from ng_hash_mod import ng_hash, NG_LOW  # noqa: E402

TRAMO, N, MINC = 62_400, 500_000, 2
TOK = r"C:\llm7\golfo\cache\tokens.npy"
JUEGOS = {"R": [(0, N)], "L4": [(0, 4 * TRAMO), (5 * TRAMO, N)]}


def cuenta(keys: np.ndarray):
    keys.sort(kind="stable")
    if keys.size == 0:
        return keys, np.zeros(0, np.int32)
    cut = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate([[0], cut])
    n = np.diff(np.concatenate([starts, [keys.size]]))
    u = keys[starts]
    ok = n >= MINC
    return u[ok], n[ok].astype(np.int32)


def claves(tok, rangos, o, par):
    out = []
    for a, b in rangos:
        for r0 in range(a, b, 20_000):
            x = torch.from_numpy(np.asarray(tok[r0:min(b, r0 + 20_000)], dtype=np.int64))
            ids, y = x[:, :-1], x[:, 1:]
            h = ng_hash(ids, o)[:, o - 1:]
            if par:
                h = h | y[:, o - 1:]
            out.append(h.reshape(-1).numpy())
    return np.concatenate(out)


def construye(tok, rangos, o):
    ck, cb = cuenta(claves(tok, rangos, o, False))
    pk, pa = cuenta(claves(tok, rangos, o, True))
    hi = pk & ~np.int64(NG_LOW)
    cut = np.flatnonzero(hi[1:] != hi[:-1]) + 1
    starts = np.concatenate([[0], cut])
    uh = hi[starts]
    us = np.add.reduceat(pa.astype(np.int64), starts) if pa.size else np.zeros(0, np.int64)
    i = np.minimum(np.searchsorted(uh, ck), max(uh.size - 1, 0))
    S = np.where(uh[i] == ck, us[i], 0)
    keep = S > 0
    ck, cb, S = ck[keep], cb[keep], np.minimum(S[keep], cb[keep].astype(np.int64)).astype(np.int32)
    return {f"ng_ck{o}": ck, f"ng_cb{o}": cb, f"ng_cs{o}": S, f"ng_pk{o}": pk, f"ng_pa{o}": pa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifica", action="store_true")
    ap.add_argument("--juego", default="L4")
    ap.add_argument("--salida", default=r"C:\llm7\golfo\paola_casa\tablas_l4")
    a = ap.parse_args()
    torch.set_num_threads(12)
    tok = np.load(TOK, mmap_mode="r")
    if a.verifica:
        from safetensors import safe_open
        t0 = time.time()
        mine = construye(tok, JUEGOS["R"], 7)
        with safe_open(r"C:\llm7\golfo\paola_casa\e3\ck_100\model.safetensors", "pt") as f:
            for k, v in mine.items():
                ref = f.get_tensor(k).numpy()
                same = ref.shape == v.shape and bool((ref == v).all())
                print(f"{k}: mío {v.shape} guardado {ref.shape} idénticos={same}", flush=True)
                if not same:
                    sys.exit("VERIFICACION_FALLO")
        print(f"VERIFICACION_OK ({time.time() - t0:.0f} s)", flush=True)
        return
    out_dir = Path(a.salida)
    out_dir.mkdir(parents=True, exist_ok=True)
    res, info = {}, {}
    for o in range(3, 8):
        t0 = time.time()
        d = construye(tok, JUEGOS[a.juego], o)
        info[o] = [int(d[f"ng_ck{o}"].size), int(d[f"ng_pk{o}"].size)]
        res.update({k: torch.from_numpy(v) for k, v in d.items()})
        print(f"{a.juego} orden {o}: {info[o]} ({time.time() - t0:.0f} s)", flush=True)
    torch.save(res, out_dir / f"{a.juego}.pt")
    (out_dir / f"{a.juego}.json").write_text(json.dumps({"rangos": JUEGOS[a.juego], "minc": MINC, "sizes": info}))
    print("TABLAS_OK", flush=True)


if __name__ == "__main__":
    main()
