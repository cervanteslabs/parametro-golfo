"""Tablas de conteo de n-gramas del prefijo de entrenamiento de Parámetro minigolfo (solo CPU).

Para cada orden n (contexto de n-1 tokens) guarda, por bucket de contexto hasheado,
los K siguientes tokens más frecuentes y sus conteos, más el total del bucket.

Hash reproducible en torch (int64, sin overflow): h = sum_i ctx[i] * MULT[i]; bucket = h % B.
Se ignoran contextos que contienen <bos>(0) o <eos>(1), para no cruzar documentos.
Solo cuenta filas del prefijo de entrenamiento (por defecto 1.888.000 filas), nunca el examen.

Uso: python -I build_ngram.py --rows 1888000 --workers 48 --out /workspace/ngram
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

CACHE = "/workspace/cache"
ROW = 1001
V = 16384
ROWS_PER_SHARD = 500_000
# Multiplicadores impares fijos < 2^40 → h < 5 * 2^14 * 2^40 < 2^57: cabe en int64 sin overflow.
MULT = [1099511627689, 824633720831, 687194767359, 549755813881, 412316860387]


def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def prime_below(n):
    while not is_prime(n):
        n -= 1
    return n


def shards_for(rows):
    out, left, s = [], rows, 0
    while left > 0:
        take = min(left, ROWS_PER_SHARD)
        out.append((s, take))
        left -= take
        s += 1
    return out


def ctx_hash(tok, L):
    """tok: (R, 1001) int64. Devuelve h (R, 1001-L) para contexto tok[:, j-L:j], target tok[:, j]."""
    T = tok.shape[1]
    h = np.zeros((tok.shape[0], T - L), dtype=np.int64)
    bad = np.zeros((tok.shape[0], T - L), dtype=bool)
    for i in range(L):
        c = tok[:, i : T - L + i]
        h += c * MULT[i]
        bad |= c <= 1
    return h, bad


def worker(job):
    order, L, B, K, part, P, rows, chunk = job
    keys = []
    for s, take in shards_for(rows):
        mm = np.memmap(f"{CACHE}/shard_{s}_tokens.uint16", dtype=np.uint16, mode="r", shape=(ROWS_PER_SHARD, ROW))
        for r0 in range(0, take, chunk):
            tok = np.asarray(mm[r0 : min(take, r0 + chunk)], dtype=np.int64)
            if L == 1:
                b = tok[:, :-1]
                bad = b <= 1
            else:
                h, bad = ctx_hash(tok, L)
                b = h % B
            nxt = tok[:, L:]
            sel = (~bad) & (b % P == part)
            keys.append((b[sel] * V + nxt[sel]).astype(np.uint64))
    keys = np.concatenate(keys)
    uk, cnt = np.unique(keys, return_counts=True)
    bk = (uk // V).astype(np.int64)
    nx = (uk % V).astype(np.uint16)
    # orden por bucket asc y conteo desc → los K primeros de cada bucket
    o = np.lexsort((-cnt, bk))
    bk, nx, cnt = bk[o], nx[o], cnt[o]
    first = np.r_[True, bk[1:] != bk[:-1]]
    start = np.flatnonzero(first)
    rank = np.arange(len(bk)) - np.repeat(start, np.diff(np.r_[start, len(bk)]))
    tot = np.add.reduceat(cnt, start)
    keep = rank < K
    return part, bk[keep], nx[keep], cnt[keep].astype(np.uint32), rank[keep], bk[start], tot.astype(np.uint64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_888_000)
    ap.add_argument("--orders", type=str, default="2,3,4,5,6")
    ap.add_argument("--buckets", type=int, default=1 << 22)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=20_000)
    ap.add_argument("--out", type=str, default="/workspace/ngram")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {"rows": a.rows, "mult": MULT, "topk": a.topk, "vocab": V, "skip_tokens": [0, 1], "orders": {}}
    for order in [int(x) for x in a.orders.split(",")]:
        L = order - 1
        B = V if L == 1 else prime_below(a.buckets)
        t0 = time.time()
        nxt = np.zeros((B, a.topk), dtype=np.uint16)
        cnt = np.zeros((B, a.topk), dtype=np.uint32)
        tot = np.zeros((B,), dtype=np.uint64)
        jobs = [(order, L, B, a.topk, p, a.workers, a.rows, a.chunk) for p in range(a.workers)]
        with Pool(a.workers) as pool:
            for _, bk, nx, c, rk, bks, tt in pool.imap_unordered(worker, jobs):
                nxt[bk, rk] = nx
                cnt[bk, rk] = c
                tot[bks] = tt
        used = int((tot > 0).sum())
        np.savez(f"{a.out}/ngram_o{order}.npz", next=nxt, count=cnt, total=np.minimum(tot, 2**32 - 1).astype(np.uint32))
        meta["orders"][order] = {"ctx_len": L, "buckets": B, "used_buckets": used, "total_events": int(tot.sum()),
                                 "top1_mass": float(cnt[:, 0].sum() / max(1, tot.sum())), "secs": round(time.time() - t0, 1)}
        print(json.dumps({"order": order, **meta["orders"][order]}), flush=True)
        json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=2)
    print("=== NGRAM_DONE ===", flush=True)


if __name__ == "__main__":
    main()
