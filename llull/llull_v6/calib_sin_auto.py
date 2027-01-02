"""Calibración de llull-v6 en filas de entreno SIN auto-aciertos (código propio, Greg3001, Apache-2.0).

Las memorias de picaro-v8 (tablas de conteos ng/hr/hc y memoria de frases br_index) contienen las 500.000 filas
de entreno. Para que una fila de calibración se comporte como un documento no visto, se le quita su aportación:
  - Tablas de conteos (mínimo 2 apariciones): cb -= cuentas de contexto, pa -= cuentas de par, df -= documentos;
    se borra lo que baja de 2 (o del mínimo de df / unanimidad de la tabla) y se recalculan S = suma de pares y
    M = máximo, como al construirlas. Es exacto: un conteo que no llegaba a 2 con la fila no llega sin ella.
  - Frases: es un multiconjunto ordenado de claves (key | siguiente); se quita una copia por cada aparición.
  - br_edges (conjunto léxico sin cuentas) se deja: fuga mínima. La red sí vio las filas (época 1).
Se quitan TODAS las filas de calibración a la vez (un documento no ve a los demás de su lote, igual que en el examen).

Después se pasa el modelo completo (envoltorio llull) por las filas y se guarda, por token, log p del objetivo
con una rejilla de temperatura T y desplazamiento β de la masa fuera del top-48:
    z = lp / T + β · [lp < 48.º valor];  lp' = z - logsumexp(z)
Se excluyen los objetivos <eos> (el examen no los puntúa).
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
LOW = (1 << 14) - 1
EOS = 1
TS = [0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10]
BETAS = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]


def dlen_of(ids):
    b, t = ids.shape
    pos = torch.arange(t, device=ids.device).view(1, t).expand(b, t)
    last = torch.where(ids == EOS, pos, torch.full_like(pos, -1)).cummax(dim=1).values
    return pos - last


def restar_tabla(bufs, pre, hashfn, order, x, canon=None, min_df=1, unan=0.0, prune_pairs=False, style="hdcm"):
    """Resta las filas x (B, 1001) de una tabla de conteos. bufs: dict nombre -> tensor (se modifica)."""
    if style == "v6":
        n = {k: f"ng_{k}{order}" for k in ("ck", "cb", "cs", "cm", "pk", "pa", "df")}
    else:
        n = {k: f"{pre}_{k}" for k in ("ck", "cb", "cs", "cm", "pk", "pa", "df")}
    ck, cb, pk, pa = bufs[n["ck"]], bufs[n["cb"]].long(), bufs[n["pk"]], bufs[n["pa"]].long()
    has_df = n["df"] in bufs
    df = bufs[n["df"]].long() if has_df else None
    cs_old, cm_old = bufs[n["cs"]].long(), bufs[n["cm"]].long()
    ids, y = x[:, :-1], x[:, 1:]
    valid = (dlen_of(ids) >= order) & (y != EOS)
    ctx = canon[ids].long() if canon is not None else ids
    h = hashfn(ctx, order)
    hv, yv = h[valid], y[valid].long()
    # contextos
    uC, nC = torch.unique(hv, return_counts=True)
    i = torch.searchsorted(ck, uC).clamp_max(ck.numel() - 1)
    hit = ck[i] == uC
    cb = cb.clone()
    cb.index_add_(0, i[hit], -nC[hit])
    miss_ctx = int((nC[~hit] >= 2).sum())
    # pares
    uP, nP = torch.unique(hv | yv, return_counts=True)
    j = torch.searchsorted(pk, uP).clamp_max(pk.numel() - 1)
    hitp = pk[j] == uP
    pa = pa.clone()
    pa.index_add_(0, j[hitp], -nP[hitp])
    miss_pair = int((nP[~hitp] >= 2).sum())
    # documentos distintos por contexto
    if has_df:
        seg = (ids == EOS).cumsum(dim=1)
        rid = torch.arange(x.size(0), device=x.device).view(-1, 1).expand_as(seg)
        doc = ((rid << 12) | seg)[valid]
        kk = torch.unique(torch.stack([hv, doc], 1), dim=0)[:, 0]
        uD, nD = torch.unique(kk, return_counts=True)
        k = torch.searchsorted(ck, uD).clamp_max(ck.numel() - 1)
        hk = ck[k] == uD
        df = df.clone()
        df.index_add_(0, k[hk], -nD[hk])
    keep_p = pa >= 2
    pk, pa = pk[keep_p], pa[keep_p]
    hi = pk & ~LOW
    uh, inv = torch.unique_consecutive(hi, return_inverse=True)
    us = torch.zeros(uh.numel(), dtype=torch.long, device=pk.device).index_add_(0, inv, pa)
    um = torch.zeros(uh.numel(), dtype=torch.long, device=pk.device).scatter_reduce_(0, inv, pa, "amax", include_self=False)
    ii = torch.searchsorted(uh, ck).clamp_max(uh.numel() - 1)
    hs = uh[ii] == ck
    S = torch.where(hs, us[ii], 0)
    Mx = torch.where(hs, um[ii], 0)
    # comprobación: en contextos no tocados, S y M recalculados = los guardados
    touched = torch.zeros(ck.numel(), dtype=torch.bool, device=ck.device)
    touched[i[hit]] = True
    Sc, Mc = torch.minimum(S, cb), None
    Mc = torch.minimum(Mx, Sc)
    bad = int(((Sc != cs_old) | (Mc != cm_old))[~touched].sum())
    keep = (cb >= 2) & (S > 0)
    if has_df:
        keep &= df >= min_df
    if unan > 0:
        keep &= Mx.float() >= unan * cb.float()
    out = {n["ck"]: ck[keep], n["cb"]: cb[keep].int(), n["cs"]: Sc[keep].int(), n["cm"]: Mc[keep].int()}
    if has_df:
        out[n["df"]] = torch.minimum(df[keep], cb[keep]).int()
    if prune_pairs:
        ckk = out[n["ck"]]
        ip = torch.searchsorted(ckk, hi).clamp_max(max(ckk.numel() - 1, 0))
        pp = ckk[ip] == hi
        pk, pa = pk[pp], pa[pp]
    out[n["pk"]], out[n["pa"]] = pk, pa.int()
    info = dict(ctx=int(ck.numel()), ctx_after=int(keep.sum()), pairs_removed=int((~keep_p).sum()),
                miss_ctx=miss_ctx, miss_pair=miss_pair, untouched_mismatch=bad)
    return out, info


def poner(model, d):
    for k, v in d.items():
        model._buffers[k] = v.to(model._buffers[k].device)


def restar_frases(model, mod, x_np):
    tab = model.br_index.cpu().numpy().view(np.uint64)
    xx, yy = x_np[:, :-1], x_np[:, 1:]
    key, age = mod._br_marks(xx)
    active = (age >= 4) & (yy > 1)
    packed = (key | yy.astype(np.uint64))[active]
    u, c = np.unique(packed, return_counts=True)
    left = np.searchsorted(tab, u, side="left")
    right = np.searchsorted(tab, u, side="right")
    have = right - left
    short = int((have < c).sum())
    c = np.minimum(c, have)
    drop = np.repeat(left, c) + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c))
    mask = np.ones(tab.size, dtype=bool)
    mask[drop] = False
    new = tab[mask]
    model._buffers["br_index"] = torch.from_numpy(new.view(np.int64).copy())
    model._br_readonly = None
    return dict(records=int(tab.size), removed=int(c.sum()), short=short)


def restar_modelo(model, x, x_np, log):
    mod = sys.modules[type(model).__module__]
    bufs = dict(model.named_buffers())
    for o in range(3, 8):
        if f"ng_ck{o}" in bufs:
            d, info = restar_tabla(bufs, None, mod.ng_hash_v6, o, x, style="v6")
            poner(model, d)
            log(f"  ng{o}: {info}")
    if "hr2_ck" in bufs:
        canon = model.hdcm_canon_lut.long()
        for pre, o, canon_, mdf, un, in (("hr2", 2, None, 4, 0.25), ("hr8", 8, None, 1, 0.0), ("hc3", 3, canon, 2, 0.0),
                                        ("hc4", 4, canon, 2, 0.0), ("hc5", 5, canon, 1, 0.0), ("hc6", 6, canon, 1, 0.0)):
            bufs = dict(model.named_buffers())
            d, info = restar_tabla(bufs, pre, mod._hdcm_hash, o, x, canon=canon_, min_df=mdf, unan=un, prune_pairs=True)
            poner(model, d)
            log(f"  {pre}: {info}")
    if getattr(model, "br_index", None) is not None and model.br_index.numel() > 0:
        log(f"  frases: {restar_frases(model, mod, x_np)}")


def bytes_por_token(tok_json):
    tj = json.load(open(tok_json, encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    nb = np.zeros(max(vocab.values()) + 1, dtype=np.int64)
    for s, i in vocab.items():
        nb[i] = len(s) if all(ch in u2b for ch in s) else len(s.encode("utf-8"))
    for a in tj.get("added_tokens", []):
        nb[a["id"]] = 0
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--r0", type=int, default=262400)
    ap.add_argument("--r1", type=int, default=312000)
    ap.add_argument("--por-idioma", default="es:160,ca:80,gl:80,eu:80")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lote", type=int, default=4)
    a = ap.parse_args()
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)

    t = pq.read_table(a.parquet).slice(a.r0, a.r1 - a.r0)
    langs = np.array(t.column("lang").to_pylist())
    want = {k: int(v) for k, v in (p.split(":") for p in a.por_idioma.split(","))}
    sel = []
    for lg, nmax in want.items():
        idx = np.flatnonzero(langs == lg)
        step = max(1, len(idx) // nmax)
        sel += list(idx[::step][:nmax])
    sel = np.array(sorted(sel))
    rows = np.stack(t.column("tokens").to_numpy(zero_copy_only=False)[sel]).astype(np.int64)
    rlang = langs[sel]
    log(f"filas {len(sel)} de [{a.r0},{a.r1}) por idioma {dict(zip(*np.unique(rlang, return_counts=True)))}")

    from transformers import AutoModelForCausalLM
    M = AutoModelForCausalLM.from_pretrained(a.modelo, trust_remote_code=True, dtype=torch.float32).to("cuda:0").eval()
    x = torch.from_numpy(rows).cuda()
    log("restando filas del modelo final")
    restar_modelo(M.final, x, rows.astype(np.uint16), log)
    if M.prev is not None:
        log("restando filas del modelo previo")
        restar_modelo(M.prev, x, rows.astype(np.uint16), log)
    torch.cuda.empty_cache()

    nb = bytes_por_token(a.tok)
    G = len(TS) * len(BETAS)
    tgt = np.zeros((len(rows), 1000, G), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), a.lote):
            xi = x[i:i + a.lote, :1000]
            yi = x[i:i + a.lote, 1:1001]
            lp = M(input_ids=xi).logits.float()
            kth = lp.topk(48, dim=-1).values[..., -1:]
            out = lp < kth
            lpt = lp.gather(2, yi[..., None])[..., 0]
            ot = out.gather(2, yi[..., None])[..., 0].float()
            g = 0
            for T in TS:
                zT = lp / T
                for b in BETAS:
                    z = zT + b * out
                    tgt[i:i + a.lote, :, g] = (lpt / T + b * ot - z.logsumexp(-1)).cpu().numpy()
                    g += 1
            if i % 40 == 0:
                log(f"  filas {i + a.lote}/{len(rows)}")
    y = rows[:, 1:1001]
    msk = y != EOS
    bytes_ = nb[y] * msk
    res = {}
    for g in range(G):
        bits = -tgt[:, :, g] / math.log(2) * msk
        per = {}
        for lg in PESOS:
            m = rlang == lg
            per[lg] = [float(bits[m & (np.arange(len(rows)) % 2 == h)].sum() / bytes_[m & (np.arange(len(rows)) % 2 == h)].sum())
                       for h in (0, 1)]
        res[g] = per
    base_g = TS.index(1.00) * len(BETAS) + BETAS.index(0.0)
    def pond(per, h):
        return sum(PESOS[k] * per[k][h] for k in PESOS)
    log(f"BPB sin auto-aciertos (T=1, beta=0): mitad A {pond(res[base_g], 0):.5f} mitad B {pond(res[base_g], 1):.5f} "
        f"por idioma {json.dumps({k: round(sum(v) / 2, 5) for k, v in res[base_g].items()})}")
    tabla = []
    g = 0
    for T in TS:
        for b in BETAS:
            dA = 1000 * (pond(res[g], 0) - pond(res[base_g], 0))
            dB = 1000 * (pond(res[g], 1) - pond(res[base_g], 1))
            nl = sum(1 for k in PESOS if sum(res[g][k]) < sum(res[base_g][k]))
            tabla.append((dA, dB, nl, T, b))
            g += 1
    tabla.sort()
    for dA, dB, nl, T, b in tabla[:12]:
        log(f"  T={T:.2f} beta={b:+.1f}: mitad A {dA:+.3f} mBPB | mitad B {dB:+.3f} mBPB | idiomas que mejoran {nl}/4")
    np.savez(a.out, tgt=tgt, rows=rows, langs=rlang, TS=np.array(TS), BETAS=np.array(BETAS))
    json.dump({"tabla": tabla, "base": res[base_g]}, open(a.out + ".json", "w"))
    log("CALIB_OK")


if __name__ == "__main__":
    main()
