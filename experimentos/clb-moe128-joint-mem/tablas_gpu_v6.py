"""GPU exact n-gram count table builder for Picaro V6 joint training & inference.

Crediting `moe128-memoria-conjunta` (pablosanchezcontento-afk, PR #267/#268, Apache-2.0) for the
chunked leave-one-out / causal prefix table schedule (`S1..S8`, `L0..L4`, `R`), upgraded with:
  1. Strict intra-document `<eos>` boundary masking (`dlen >= o` and `y != <eos>`).
  2. Per-context unanimity buffer `ng_cm{o}` (`M = max_A` among saved continuations).

For each table set and order c = 3..7, stores sorted int64 keys and int32 counts:
  ng_ck{c}, ng_cb{c} (B), ng_cs{c} (S = sum A), ng_cm{c} (M = max A), ng_pk{c}, ng_pa{c} (A).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TRAMO = 62_400
N_MAX = 500_000
MINC = 2
EOS_ID = 1

_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_SIGN = -(1 << 63)


def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def ng_hash(ids: torch.Tensor, c: int) -> torch.Tensor:
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c)
    for k in range(c):
        h = h * _NG_P + xp[:, k : k + t]
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    h = h ^ _ng_shr(h, 31)
    return (h & ~_NG_LOW) ^ _NG_SIGN


def doc_pos_len(ids: torch.Tensor, eos_id: int = EOS_ID) -> torch.Tensor:
    b, t = ids.shape
    is_eos = ids == eos_id
    pos = torch.arange(t, device=ids.device, dtype=torch.long).view(1, t).expand(b, t)
    last_eos = torch.where(is_eos, pos, torch.full_like(pos, -1)).cummax(dim=1).values
    return pos - last_eos


def table_specs() -> dict[str, list[tuple[int, int]]]:
    specs: dict[str, list[tuple[int, int]]] = {f"S{k}": [(0, TRAMO * k)] for k in range(1, 9)}
    for k in range(5):
        a, b = TRAMO * k, min(N_MAX, TRAMO * (k + 1))
        specs[f"L{k}"] = [r for r in ((0, a), (b, N_MAX)) if r[1] > r[0]]
    specs["R"] = [(0, N_MAX)]
    return specs


def _count_minc(keys: torch.Tensor, minc: int = MINC) -> tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        return keys.new_empty(0, dtype=torch.int64), keys.new_empty(0, dtype=torch.int32)
    keys, _ = torch.sort(keys)
    u, n = torch.unique_consecutive(keys, return_counts=True)
    ok = n >= minc
    return u[ok], n[ok].to(torch.int32)


def _count_minc_bucketed(chunks: list[list[torch.Tensor]], dev: str, minc: int = MINC) -> tuple[torch.Tensor, torch.Tensor]:
    us, ns = [], []
    for b_chunks in chunks:
        if not b_chunks:
            continue
        k = torch.cat(b_chunks).to(dev)
        b_chunks.clear()
        u, n = _count_minc(k, minc=minc)
        del k
        us.append(u)
        ns.append(n)
    if not us:
        return torch.empty(0, dtype=torch.int64, device=dev), torch.empty(0, dtype=torch.int32, device=dev)
    return torch.cat(us), torch.cat(ns)


def build_one_set(tok: np.ndarray, ranges: list[tuple[int, int]], orders: list[int], dev: str):
    out: dict[str, torch.Tensor] = {}
    info: dict[str, list[int]] = {}
    # 8 sorted int64-range buckets keep peak GPU VRAM < 2 GB even while training weights live on GPU.
    n_b = 8
    step_b = 1 << 61
    bounds = [-(1 << 63) + i * step_b for i in range(1, n_b)]
    for o in orders:
        kc_b: list[list[torch.Tensor]] = [[] for _ in range(n_b)]
        kp_b: list[list[torch.Tensor]] = [[] for _ in range(n_b)]
        for a, b in ranges:
            for r0 in range(a, b, 25_000):
                x = torch.from_numpy(np.asarray(tok[r0 : min(b, r0 + 25_000)], dtype=np.int64)).to(dev)
                ids, y = x[:, :-1], x[:, 1:]
                dlen = doc_pos_len(ids, EOS_ID)
                valid = (dlen >= o) & (y != EOS_ID)
                h = ng_hash(ids, o)
                hv = h[valid]
                yv = y[valid]
                pv = hv | yv
                for bi in range(n_b):
                    if bi == 0:
                        bm = hv < bounds[0]
                    elif bi == n_b - 1:
                        bm = hv >= bounds[-1]
                    else:
                        bm = (hv >= bounds[bi - 1]) & (hv < bounds[bi])
                    kc_b[bi].append(hv[bm].cpu())
                    kp_b[bi].append(pv[bm].cpu())
                del x, ids, y, dlen, valid, h, hv, yv, pv
        ck, cb = _count_minc_bucketed(kc_b, dev)
        del kc_b
        pk, pa = _count_minc_bucketed(kp_b, dev)
        del kp_b
        if pk.numel() == 0 or ck.numel() == 0:
            e64 = torch.empty(0, dtype=torch.int64)
            e32 = torch.empty(0, dtype=torch.int32)
            out.update({
                f"ng_ck{o}": e64, f"ng_cb{o}": e32, f"ng_cs{o}": e32, f"ng_cm{o}": e32,
                f"ng_pk{o}": e64, f"ng_pa{o}": e32,
            })
            info[str(o)] = [0, 0]
            continue
        hi = pk & ~_NG_LOW
        uh, inv = torch.unique_consecutive(hi, return_inverse=True)
        us = torch.zeros(uh.numel(), dtype=torch.int64, device=dev).index_add_(0, inv, pa.long())
        um = torch.zeros(uh.numel(), dtype=torch.int64, device=dev).scatter_reduce_(
            0, inv, pa.long(), reduce="amax", include_self=False
        )
        i = torch.searchsorted(uh, ck).clamp_max(uh.numel() - 1)
        hit = uh[i] == ck
        S = torch.where(hit, us[i], 0)
        M = torch.where(hit, um[i], 0)
        keep = S > 0
        ck = ck[keep]
        cb = cb[keep]
        S = torch.minimum(S[keep], cb.long()).to(torch.int32)
        M = torch.minimum(M[keep], S.long()).to(torch.int32)
        out.update({
            f"ng_ck{o}": ck.cpu(),
            f"ng_cb{o}": cb.cpu(),
            f"ng_cs{o}": S.cpu(),
            f"ng_cm{o}": M.cpu(),
            f"ng_pk{o}": pk.cpu(),
            f"ng_pa{o}": pa.cpu(),
        })
        info[str(o)] = [int(ck.numel()), int(pk.numel())]
        del ck, cb, S, M, pk, pa, hi, uh, inv, us, um
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", default="", help="Comma-separated subset (default: all S1..S8,L0..L4,R)")
    ap.add_argument("--cmin", type=int, default=3)
    ap.add_argument("--cmax", type=int, default=7)
    args = ap.parse_args()

    n_rows = args.tokens.stat().st_size // (2 * 1001)
    tok = np.memmap(args.tokens, dtype=np.uint16, mode="r", shape=(n_rows, 1001))
    orders = list(range(args.cmin, args.cmax + 1))
    all_specs = table_specs()
    sel = [s.strip() for s in args.sets.split(",") if s.strip()] or list(all_specs)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for name in sel:
        dst = args.out / f"{name}.pt"
        if dst.is_file() and (args.out / f"{name}.json").is_file():
            print(f"[skip] {name} already built", flush=True)
            continue
        t0 = time.monotonic()
        out, info = build_one_set(tok, all_specs[name], orders, dev)
        tmp = args.out / f"{name}.tmp"
        torch.save(out, tmp)
        tmp.rename(dst)
        (args.out / f"{name}.json").write_text(
            json.dumps({"ranges": all_specs[name], "minc": MINC, "eos_masked": True, "sizes": info}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[built] {name}: {info} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
