"""Tablas de conteo de n-gramas en GPU para la memoria conjunta (Paola-Golfo, codigo propio, Apache-2.0).

Para cada juego de filas y cada orden c = 3..7 guarda, con los nombres de los buffers del modelo:
  ng_ck{c} (int64, ordenadas) / ng_cb{c} (int32): clave del contexto y veces visto (>= MINC), solo contextos con S > 0
  ng_cs{c} (int32): S = suma de las cuentas de sus siguientes guardados (min(S, B))
  ng_pk{c} (int64, ordenadas) / ng_pa{c} (int32): clave (contexto | siguiente) y veces vista (>= MINC)
La clave es la de ng_hash (ng_joint_addon.py), asi que entreno y examen buscan igual.

Juegos (tramos de 62.400 filas; moe128 lee 765.000 filas en orden y vuelve a la 0 al llegar a la 500.000):
  S1..S8 : filas [0, 62400*k)            -> primera pasada, tramo k (S8 = [0, 499200))
  L0..L4 : todas menos el tramo k        -> segunda pasada, tramo k
  R      : las 500.000 filas             -> examen de ck_075 y ck_100
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ng_hash_mod import ng_hash, NG_LOW  # noqa: E402

TRAMO = 62_400
N = 500_000
MINC = 2


def juegos():
    j = {f"S{k}": [(0, TRAMO * k)] for k in range(1, 9)}
    for k in range(5):
        a, b = TRAMO * k, min(N, TRAMO * (k + 1))
        j[f"L{k}"] = [r for r in ((0, a), (b, N)) if r[1] > r[0]]
    j["R"] = [(0, N)]
    return j


def cuenta(keys: torch.Tensor):
    keys, _ = torch.sort(keys)
    u, n = torch.unique_consecutive(keys, return_counts=True)
    ok = n >= MINC
    return u[ok], n[ok].to(torch.int32)


def construye(tok: np.ndarray, rangos, orders, dev):
    out, info = {}, {}
    for o in orders:
        kc, kp = [], []
        for a, b in rangos:
            for r0 in range(a, b, 25_000):
                x = torch.from_numpy(np.asarray(tok[r0:min(b, r0 + 25_000)], dtype=np.int64)).to(dev)
                ids, y = x[:, :-1], x[:, 1:]
                h = ng_hash(ids, o)[:, o - 1:]
                kc.append(h.reshape(-1))
                kp.append((h | y[:, o - 1:]).reshape(-1))
        ck, cb = cuenta(torch.cat(kc))
        del kc
        pk, pa = cuenta(torch.cat(kp))
        del kp
        hi = pk & ~NG_LOW
        uh, inv = torch.unique_consecutive(hi, return_inverse=True)
        us = torch.zeros(uh.numel(), dtype=torch.int64, device=dev).index_add_(0, inv, pa.long())
        i = torch.searchsorted(uh, ck).clamp_max(uh.numel() - 1)
        S = torch.where(uh[i] == ck, us[i], 0)
        keep = S > 0
        ck, cb, S = ck[keep], cb[keep], torch.minimum(S[keep], cb[keep].long()).to(torch.int32)
        out.update({f"ng_ck{o}": ck.cpu(), f"ng_cb{o}": cb.cpu(), f"ng_cs{o}": S.cpu(),
                    f"ng_pk{o}": pk.cpu(), f"ng_pa{o}": pa.cpu()})
        info[str(o)] = [int(ck.numel()), int(pk.numel())]
        del ck, cb, S, pk, pa, hi, uh, inv, us
        torch.cuda.empty_cache()
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True, help="shard_0_tokens.uint16 de train_w7 (filas de 1.001)")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--juegos", default="", help="p. ej. S1,S3,R (por defecto todos)")
    ap.add_argument("--cmin", type=int, default=3)
    ap.add_argument("--cmax", type=int, default=7)
    a = ap.parse_args()
    n_rows = a.tokens.stat().st_size // (2 * 1001)
    tok = np.memmap(a.tokens, dtype=np.uint16, mode="r", shape=(n_rows, 1001))
    orders = list(range(a.cmin, a.cmax + 1))
    todos = juegos()
    sel = [s for s in a.juegos.split(",") if s] or list(todos)
    a.salida.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    for nom in sel:
        dst = a.salida / f"{nom}.pt"
        if dst.exists():
            continue
        t0 = time.time()
        out, info = construye(tok, todos[nom], orders, dev)
        torch.save(out, a.salida / f"{nom}.tmp")
        (a.salida / f"{nom}.tmp").rename(dst)
        (a.salida / f"{nom}.json").write_text(json.dumps({"rangos": todos[nom], "minc": MINC, "sizes": info}))
        print(f"{nom}: {info}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
