"""Prueba, solo con filas de entreno, de dos ampliaciones de la memoria de conteos sobre moe128:
  --estado : la compuerta mira tambien el estado final de la red y los pesos de sus 11 ramas (hs del npz de ng_red_w7h)
  --ens    : npz con la salida de otro corte del mismo entreno (p. ej. ck_075) como componente mas de la mezcla
Ajusta en el 75 % de las filas y mide en el 25 % restante. No escribe nada.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import torch
import torch.nn.functional as F

import modeling_paola_golfo as M
from ngram_empaqueta import bufs_de_tablas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tablas", type=Path, nargs="+", required=True)
    ap.add_argument("--red", type=Path, required=True)
    ap.add_argument("--ens", type=Path, default=None)
    ap.add_argument("--estado", action="store_true")
    ap.add_argument("--rasgos2", action="store_true", help="rasgos tipo infini-gram: continuaciones distintas, orden mas largo")
    ap.add_argument("--kn", action="store_true", help="descuento absoluto aprendido por orden")
    ap.add_argument("--hist", action="store_true", help="cuanto ayudo cada orden antes en la misma fila (causal)")
    ap.add_argument("--cache", default="", help="ordenes de la cache de la propia ventana, p. ej. 1,2,3,4 (causal)")
    ap.add_argument("--cmin", type=int, default=3)
    ap.add_argument("--cmax", type=int, default=7)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(6)
    orders = list(range(a.cmin, a.cmax + 1))
    k = len(orders)
    bufs, sizes = bufs_de_tablas(a.tablas, orders)
    red = np.load(a.red)
    r0 = int(red["fila0"])
    lp, ent, lmax = (torch.from_numpy(red[x]).float() for x in ("lp", "ent", "lmax"))
    n = lp.shape[0]
    hs = torch.from_numpy(red["hs"]) if a.estado else None
    pe = None
    if a.ens:
        e = np.load(a.ens)
        assert int(e["fila0"]) == r0
        pe = torch.from_numpy(e["lp"]).float().exp()
    tok = np.load(r"C:\llm7\golfo\cache\tokens.npy", mmap_mode="r")
    x = torch.from_numpy(np.array(tok[r0:r0 + n]).astype(np.int64))
    ids, y = x[:, :-1], x[:, 1:]
    mini = dict(vocab_size=16384, num_hidden_layers=0, moe_experts=0, hidden_size=64, num_attention_heads=1,
                num_key_value_heads=1, intermediate_size=64, bigram_buckets=7, trigram_buckets=0, cache_dim=8,
                ngram_cmin=a.cmin, ngram_cmax=a.cmax, ngram_sizes=sizes, ngram_gate_hidden=64)
    torch.manual_seed(0)
    m = M.PaolaGolfoForCausalLM(M.PaolaGolfoConfig(**mini))
    for kk, v in bufs.items():
        setattr(m, kk, v)
    ncomp = 1 + k + (1 if pe is not None else 0)
    with torch.no_grad():
        ctxs = m.ng_context(ids)
        q = m.ng_target(ctxs, y)
        miss = torch.stack([1.0 - S / B for h, f, B, S in ctxs], -1)
        tpos = ent.size(-1)
        pos = torch.log1p(torch.arange(tpos, dtype=torch.float32))[None].expand_as(ent)
        fs, masks = [ent, lmax, pos], []
        low = (1 << 14) - 1
        nds, Bs = [], []
        pnet0 = lp.exp()
        for i, (o, (h, f, B, S)) in enumerate(zip(orders, ctxs)):
            ff = f.float()
            fs += [ff, ff * torch.log1p(B), ff * S / B]
            pk = getattr(m, f"ng_pk{o}")
            nd = (torch.searchsorted(pk, h | low, right=True) - torch.searchsorted(pk, h)).float()
            nd = torch.where(f, nd, 0.0)
            nds.append(nd)
            Bs.append(B)
            if a.rasgos2:
                # como infini-gram: cuantas continuaciones distintas guardadas tiene el contexto (1 = estimacion "rala")
                fs += [ff * torch.log1p(nd), ff * (nd == 1).float()]
            if a.hist:
                # cuanto ayudo este orden en los tokens anteriores de la misma fila (solo s < t: causal)
                z = ff * ((q[..., i] + miss[..., i] * pnet0).clamp_min(1e-9) / pnet0.clamp_min(1e-9)).log()
                cz = F.pad(z.cumsum(-1)[:, :-1], (1, 0))
                cf = F.pad(ff.cumsum(-1)[:, :-1], (1, 0))
                fs += [cz / (1.0 + cf), torch.log1p(cf) / 7.0]
            masks.append(f)
        nd_t, B_t = torch.stack(nds, -1), torch.stack(Bs, -1)
        # cache de la propia ventana: para el contexto de c tokens que acaba en t, cuantas veces aparecio antes en la
        # misma entrada (j < t) y cuantas de ellas siguio el token objetivo. Solo usa ids[..t] e y[..t-1] = ids[1..t].
        corders = [int(v) for v in a.cache.split(",") if v]
        cq, cmask = [], []
        tt = ids.size(1)
        tri = torch.ones(tt, tt, dtype=torch.bool).tril(-1)  # j < t
        for c in corders:
            hc = M.ng_hash(ids, c) if hasattr(M, "ng_hash") else None
            if hc is None:
                xp = F.pad(ids + 1, (c - 1, 0))
                hc = torch.full_like(ids, c)
                for kk in range(c):
                    hc = hc * 1000003 + xp[:, kk:kk + tt]
            okc = (torch.arange(tt) >= c - 1)[None]
            Bc = torch.zeros(n, tt)
            Ac = torch.zeros(n, tt)
            for r in range(n):
                eq = (hc[r][:, None] == hc[r][None, :]) & tri & okc[0][None, :]
                Bc[r] = eq.sum(1).float()
                Ac[r] = (eq & (y[r][None, :] == y[r][:, None])).sum(1).float()
            fc = (Bc > 0) & okc
            fs += [fc.float(), fc.float() * torch.log1p(Bc)]
            cq.append(torch.where(fc, Ac / Bc.clamp_min(1.0), 0.0))
            cmask.append(fc)
        ncache = len(corders)
        if a.rasgos2:
            # orden mas largo presente
            lng = torch.zeros_like(ent)
            for o, (h, f, B, S) in zip(orders, ctxs):
                lng = torch.where(f, torch.full_like(ent, float(o)), lng)
            fs += [lng / max(orders)]
        feat = torch.stack(fs, -1)
        mk = [torch.ones_like(masks[0])] + masks + cmask + ([torch.ones_like(masks[0])] if pe is not None else [])
        mask = torch.stack(mk, -1)
        cq_t = torch.stack(cq, -1) if cq else None
    ncomp += ncache
    print("preparado", round(time.time() - t0), "s", "rasgos", feat.shape[-1], flush=True)
    pnet = lp.exp()
    torch.manual_seed(0)
    g1 = torch.nn.Linear(feat.shape[-1], 64)
    g2 = torch.nn.Linear(64, ncomp)
    with torch.no_grad():
        g2.weight.zero_()
        g2.bias.fill_(-2.0)
        g2.bias[0] = 2.0
    gh = torch.nn.Linear(hs.shape[-1], ncomp, bias=False) if hs is not None else None
    if gh is not None:
        torch.nn.init.zeros_(gh.weight)

    kn_th = torch.nn.Parameter(torch.full((k,), -1.1))  # descuento d = 2*sigmoid(th) en (0, 2); inicio ~0,5

    def nll(sl):
        lg = g2(F.gelu(g1(feat[sl])))
        if gh is not None:
            lg = lg + gh(hs[sl].float())
        w = lg.masked_fill(~mask[sl], float("-inf")).softmax(-1)
        qq, mm = q[sl], miss[sl]
        if a.kn:
            # descuento absoluto tipo Kneser-Ney: cada continuacion guardada (A >= 2) cede d; esa masa va a la red
            d = 2.0 * torch.sigmoid(kn_th)
            qq = torch.where(qq > 0, qq - d / B_t[sl], qq)
            mm = mm + d * nd_t[sl] / B_t[sl]
        p = pnet[sl] * (w[..., 0] + (w[..., 1:1 + k] * mm).sum(-1)) + (w[..., 1:1 + k] * qq).sum(-1)
        if cq_t is not None:
            p = p + (w[..., 1 + k:1 + k + ncache] * cq_t[sl]).sum(-1)
        if pe is not None:
            p = p + w[..., -1] * pe[sl]
        return -p.clamp_min(1e-30).log().mean(), w

    cut = int(n * 0.75)
    params = list(g1.parameters()) + list(g2.parameters()) + (list(gh.parameters()) if gh is not None else [])
    if a.kn:
        params.append(kn_th)
    opt = torch.optim.Adam(params, lr=a.lr)
    a0 = -lp[cut:].mean().item()
    for it in range(a.iters):
        opt.zero_grad()
        l, _ = nll(slice(0, cut))
        l.backward()
        opt.step()
        if (it + 1) % 200 == 0:
            with torch.no_grad():
                b0, w = nll(slice(cut, n))
            print(f"it {it+1}: ajuste {l.item():.4f}  prueba red {a0:.4f} -> {b0.item():.4f}  mejora "
                  f"{100*(1-b0.item()/a0):.3f} %  pesos medios {[round(v, 3) for v in w.mean((0, 1)).tolist()]}  "
                  f"({round(time.time()-t0)} s)", flush=True)
    if a.kn:
        print("descuentos d por orden:", [round(v, 3) for v in (2 * torch.sigmoid(kn_th)).tolist()])


if __name__ == "__main__":
    main()
