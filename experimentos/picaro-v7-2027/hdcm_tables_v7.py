"""GPU builder for Picaro V7 HDCM-Fusion auxiliary exact count tables.

Builds two strictly causal tables on GPU (`hdcm_no_L4.pt` excluding Chunk 4 `[249600, 312000)` for
leakage-free sequential calibration on `[258400, 262400)`, and `hdcm_R.pt` covering full `[0, 500000)`
for zero-loss swap at ck_100 export):
  1. Distinct-document count `ng_df{3..7}` aligned 1-to-1 with existing `L4.pt` / `R.pt` context keys.
  2. Selective raw bigram `r2_sel` (`df >= 4`, `M/B >= 0.25`, `minc = 2`) and raw 8-gram `r8` (`minc = 2`).
  3. Accent- & case-folded canonical backoff orders `c3..c6` (`minc = 2`, `df >= 2` for `c3..c4`),
     predicting exact raw continuation tokens `y` (`y != eos`) with strict `<eos>` masking.

All tables use zero training FLOPs (`0.00 PF`) and strictly obey the <= 500,000-row Minigolfo cap.
"""
from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TRAMO = 62_400
N_MAX = 500_000
EOS_ID = 1
MINC = 2

_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_SIGN = -(1 << 63)


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_hdcm_canon_table(tok_path: Path) -> torch.Tensor:
    """Build accent- and case-folded canonical token ID LUT [16384] (int32) from tokenizer.json."""
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes()
    cmap: dict[str, int] = {}
    nxt = 2
    out = [0] * len(vocab)
    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            out[tid] = tid
            continue
        try:
            raw_b = bytes(u2b[ch] for ch in tok_s)
            decoded = raw_b.decode("utf-8", errors="strict")
            # NFKC + casefold + NFD strip diacritics (combining marks Mn) + lstrip space
            s = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold()
            s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn").strip()
            if not s:
                s = decoded.casefold()
        except (KeyError, UnicodeDecodeError):
            s = f"__raw_frag_{tid}"
        if s not in cmap:
            cmap[s] = nxt
            nxt += 1
        out[tid] = cmap[s]
    return torch.tensor(out, dtype=torch.int32)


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


def _count_minc(keys: torch.Tensor, minc: int = MINC) -> tuple[torch.Tensor, torch.Tensor]:
    if keys.numel() == 0:
        return keys.new_empty(0, dtype=torch.int64), keys.new_empty(0, dtype=torch.int32)
    keys, _ = torch.sort(keys)
    u, n = torch.unique_consecutive(keys, return_counts=True)
    ok = n >= minc
    return u[ok], n[ok].to(torch.int32)


def _dedup_chunk_df(hv: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """Return one copy of h per unique (h, doc_id) inside a chunk with disjoint row IDs."""
    if hv.numel() == 0:
        return hv
    p1 = torch.argsort(dv)
    hv1, dv1 = hv[p1], dv[p1]
    p2 = torch.argsort(hv1, stable=True)
    hv2, dv2 = hv1[p2], dv1[p2]
    if hv2.numel() == 1:
        return hv2
    keep = torch.ones(hv2.numel(), dtype=torch.bool, device=hv.device)
    keep[1:] = (hv2[1:] != hv2[:-1]) | (dv2[1:] != dv2[:-1])
    return hv2[keep]


def compute_df_for_existing(
    tok: np.ndarray,
    ranges: list[tuple[int, int]],
    base_tab: dict[str, torch.Tensor],
    orders: list[int],
    dev: str,
) -> dict[str, torch.Tensor]:
    """Compute exact distinct-document count `ng_df{o}` aligned 1-to-1 with `ng_ck{o}` in base_tab."""
    out: dict[str, torch.Tensor] = {}
    for o in orders:
        t0 = time.monotonic()
        chunk_hs = []
        for a, b in ranges:
            for r0 in range(a, b, 25_000):
                r1 = min(b, r0 + 25_000)
                x = torch.from_numpy(np.asarray(tok[r0:r1], dtype=np.int64)).to(dev)
                ids, y = x[:, :-1], x[:, 1:]
                dlen = doc_pos_len(ids, EOS_ID)
                valid = (dlen >= o) & (y != EOS_ID)
                h = ng_hash(ids, o)
                seg = (ids == EOS_ID).cumsum(dim=1)
                row_ids = torch.arange(r0, r1, device=dev, dtype=torch.int64).unsqueeze(1)
                doc_id = (row_ids << 12) | seg
                chunk_hs.append(_dedup_chunk_df(h[valid], doc_id[valid]))
        all_h = torch.cat(chunk_hs) if chunk_hs else torch.empty(0, dtype=torch.int64, device=dev)
        del chunk_hs
        all_h, _ = torch.sort(all_h)
        u_h, df_c = torch.unique_consecutive(all_h, return_counts=True)
        del all_h

        ck = base_tab[f"ng_ck{o}"].to(dev)
        if ck.numel() == 0:
            out[f"ng_df{o}"] = torch.empty(0, dtype=torch.int32)
        else:
            idx = torch.searchsorted(u_h, ck).clamp_max(u_h.numel() - 1)
            hit = u_h[idx] == ck
            assert bool(hit.all().item()), f"Missing df key match on raw order {o}!"
            df_aligned = torch.minimum(df_c[idx].to(torch.int32), base_tab[f"ng_cb{o}"].to(dev))
            out[f"ng_df{o}"] = df_aligned.cpu()
        print(
            f"[hdcm:df] r{o} aligned={ck.numel():,} mean_df={out[f'ng_df{o}'].float().mean().item():.2f} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        del u_h, df_c, ck
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def build_aux_order(
    tok: np.ndarray,
    ranges: list[tuple[int, int]],
    order: int,
    prefix: str,
    dev: str,
    canon_lut: torch.Tensor | None = None,
    minc: int = MINC,
    min_df: int = 1,
    min_unanimity: float = 0.0,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    """Build one exact (raw or canonical) order with B, df, S, M, pk, pa."""
    t0 = time.monotonic()
    kc, kp, kdf = [], [], []
    lut_dev = canon_lut.to(dev).long() if canon_lut is not None else None

    for a, b in ranges:
        for r0 in range(a, b, 25_000):
            r1 = min(b, r0 + 25_000)
            x = torch.from_numpy(np.asarray(tok[r0:r1], dtype=np.int64)).to(dev)
            ids, y = x[:, :-1], x[:, 1:]
            dlen = doc_pos_len(ids, EOS_ID)
            valid = (dlen >= order) & (y != EOS_ID)
            ctx_ids = lut_dev[ids] if lut_dev is not None else ids
            h = ng_hash(ctx_ids, order)
            hv = h[valid]
            yv = y[valid]
            kc.append(hv)
            kp.append(hv | yv)
            seg = (ids == EOS_ID).cumsum(dim=1)
            row_ids = torch.arange(r0, r1, device=dev, dtype=torch.int64).unsqueeze(1)
            doc_id = (row_ids << 12) | seg
            kdf.append(_dedup_chunk_df(hv, doc_id[valid]))

    ck, cb = _count_minc(torch.cat(kc) if kc else torch.empty(0, dtype=torch.int64, device=dev), minc=minc)
    del kc
    pk, pa = _count_minc(torch.cat(kp) if kp else torch.empty(0, dtype=torch.int64, device=dev), minc=minc)
    del kp
    all_df = torch.cat(kdf) if kdf else torch.empty(0, dtype=torch.int64, device=dev)
    del kdf
    all_df, _ = torch.sort(all_df)
    u_df, c_df = torch.unique_consecutive(all_df, return_counts=True)
    del all_df

    tag = f"{prefix}{order}"
    if pk.numel() == 0 or ck.numel() == 0:
        e64 = torch.empty(0, dtype=torch.int64)
        e32 = torch.empty(0, dtype=torch.int32)
        return (
            {
                f"{tag}_ck": e64, f"{tag}_cb": e32, f"{tag}_df": e32,
                f"{tag}_cs": e32, f"{tag}_cm": e32, f"{tag}_pk": e64, f"{tag}_pa": e32,
            },
            [0, 0],
        )

    hi = pk & ~_NG_LOW
    uh, inv = torch.unique_consecutive(hi, return_inverse=True)
    us = torch.zeros(uh.numel(), dtype=torch.int64, device=dev).index_add_(0, inv, pa.long())
    um = torch.zeros(uh.numel(), dtype=torch.int64, device=dev).scatter_reduce_(
        0, inv, pa.long(), reduce="amax", include_self=False
    )
    i_s = torch.searchsorted(uh, ck).clamp_max(uh.numel() - 1)
    hit_s = uh[i_s] == ck
    S = torch.where(hit_s, us[i_s], 0)
    M = torch.where(hit_s, um[i_s], 0)

    i_d = torch.searchsorted(u_df, ck).clamp_max(u_df.numel() - 1)
    df = torch.where(u_df[i_d] == ck, c_df[i_d], 1)

    keep = (S > 0) & (df >= min_df)
    if min_unanimity > 0.0:
        keep = keep & (M.float() >= min_unanimity * cb.float())

    ck = ck[keep]
    cb = cb[keep]
    df = torch.minimum(df[keep].to(torch.int32), cb)
    S = torch.minimum(S[keep], cb.long()).to(torch.int32)
    M = torch.minimum(M[keep], S.long()).to(torch.int32)

    if ck.numel() > 0:
        ip = torch.searchsorted(ck, hi).clamp_max(ck.numel() - 1)
        p_keep = ck[ip] == hi
        pk = pk[p_keep]
        pa = pa[p_keep]
    else:
        pk = torch.empty(0, dtype=torch.int64, device=dev)
        pa = torch.empty(0, dtype=torch.int32, device=dev)

    res = {
        f"{tag}_ck": ck.cpu(),
        f"{tag}_cb": cb.cpu(),
        f"{tag}_df": df.cpu(),
        f"{tag}_cs": S.cpu(),
        f"{tag}_cm": M.cpu(),
        f"{tag}_pk": pk.cpu(),
        f"{tag}_pa": pa.cpu(),
    }
    info = [int(ck.numel()), int(pk.numel())]
    print(f"[hdcm:aux] {tag}: ctx={info[0]:,} pairs={info[1]:,} ({time.monotonic() - t0:.1f}s)", flush=True)
    del ck, cb, df, S, M, pk, pa, hi, uh, inv, us, um, u_df, c_df
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    return res, info


def build_hdcm_bundle(
    tok_bin: Path,
    tok_json: Path,
    base_tables_dir: Path,
    out_dir: Path,
    which: list[str],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_rows = tok_bin.stat().st_size // (2 * 1001)
    tok = np.memmap(tok_bin, dtype=np.uint16, mode="r", shape=(n_rows, 1001))
    canon_lut = build_hdcm_canon_table(tok_json)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    specs = {
        "no_L4": ("L4", [(0, 4 * TRAMO), (5 * TRAMO, N_MAX)]),
        "R": ("R", [(0, N_MAX)]),
    }
    summary = {}
    for name in which:
        base_name, ranges = specs[name]
        dst = out_dir / f"hdcm_{name}.pt"
        js = out_dir / f"hdcm_{name}.json"
        if dst.is_file() and js.is_file():
            summary[name] = json.loads(js.read_text(encoding="utf-8"))
            print(f"[hdcm] skip existing {dst.name}", flush=True)
            continue
        t_all = time.monotonic()
        base_tab = torch.load(base_tables_dir / f"{base_name}.pt", map_location="cpu", weights_only=True)
        tensors: dict[str, torch.Tensor] = {"hdcm_canon_lut": canon_lut}
        sizes: dict[str, list[int]] = {}

        # 1) Exact df aligned with existing r3..r7 in base_tab
        df_map = compute_df_for_existing(tok, ranges, base_tab, [3, 4, 5, 6, 7], dev)
        tensors.update(df_map)
        del base_tab

        # 2) Auxiliary raw orders: r2_sel (df>=4, M/B>=0.25) and r8 (minc=2)
        d, info = build_aux_order(tok, ranges, 2, "hr", dev, canon_lut=None, minc=2, min_df=4, min_unanimity=0.25)
        tensors.update(d)
        sizes["hr2"] = info
        d, info = build_aux_order(tok, ranges, 8, "hr", dev, canon_lut=None, minc=2, min_df=1, min_unanimity=0.0)
        tensors.update(d)
        sizes["hr8"] = info

        # 3) Canonical accent/case-folded orders: c3..c6 (df>=2 for c3..c4)
        for o, mdf in ((3, 2), (4, 2), (5, 1), (6, 1)):
            d, info = build_aux_order(tok, ranges, o, "hc", dev, canon_lut=canon_lut, minc=2, min_df=mdf)
            tensors.update(d)
            sizes[f"hc{o}"] = info

        tmp = out_dir / f"hdcm_{name}.tmp"
        torch.save(tensors, tmp)
        tmp.rename(dst)
        rec = {
            "name": name,
            "base_table": base_name,
            "ranges": ranges,
            "sizes": sizes,
            "bytes": int(dst.stat().st_size),
            "sec": round(time.monotonic() - t_all, 1),
        }
        js.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        summary[name] = rec
        print(f"[hdcm] saved {dst.name}: {rec['bytes'] / 1e6:.1f} MB in {rec['sec']}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--tok-json", type=Path, required=True)
    ap.add_argument("--base-tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--which", default="no_L4,R")
    args = ap.parse_args()
    which = [w.strip() for w in args.which.split(",") if w.strip()]
    res = build_hdcm_bundle(args.tokens, args.tok_json, args.base_tables, args.out, which)
    print("HDCM_TABLES_DONE:", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
