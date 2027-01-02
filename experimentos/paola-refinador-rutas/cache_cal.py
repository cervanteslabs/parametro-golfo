"""Cache de calibracion para modulos nuevos sobre E3 (sin tocar el examen).

Pasa la tuberia de E3 de un corte (por defecto ck_050: su red, sus tablas n-grama y su indice de frases solo han
visto las filas < 382.464) sobre filas consecutivas del prefijo de 500.000 y guarda, por posicion, lo necesario para
ajustar modulos que se aplican despues de la capa de frases:

  fuentes (en este orden): final (tras penalizacion BPE), gate (tras la capa de frases), ng (tras la memoria
  n-grama), net (red sola) y core (distribucion de la compuerta antes de mezclar las frases).

Por posicion t (objetivo y = fila[t+1]):
  y, lpy[5]                  log-prob del objetivo en cada fuente
  topf[64], tlf[64,5]        top-64 de la final y sus log-probs en cada fuente
  topn[16], tln[16,5]        top-16 de la red sola
  gi[10]                     temp, copy, bias, prior, w (peso de frases), cnt, longitud, Zc, H_core, H_final
  u32[32], c32[32]           continuaciones distintas de la coincidencia mas larga y cuantas posiciones las apoyan
  uc[32], un[32]             log-prob core y ng de esas continuaciones
  adm*                       si el par (token actual, candidato) esta penalizado por BPE
  seen*                      si el candidato ya salio en el documento
  xf[512]                    estado final de la red (fp16)
Zc = sum_v core_v * exp(-pen * adm[x_t, v]) permite renormalizar exactamente si solo cambia el reparto de frases.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

PARQ = Path(r"C:\Users\pablo\.cache\huggingface\hub\datasets--rubenfb23--parametro-golfo-train\snapshots"
            r"\afaac338583a34e7437504a26f2bfb12f7424285\data\train-00000-of-00004.parquet")
TOK = r"C:\llm7\golfo\cache\tokens.npy"
LANGS = ("es", "ca", "gl", "eu")


def lang_code(s):
    s = s.lower()
    for k, pre in (("es", ("es", "spa")), ("ca", ("ca", "cat")), ("gl", ("gl", "glg")), ("eu", ("eu", "eus", "baq"))):
        if s.startswith(pre):
            return k
    raise ValueError(s)


def pipeline(m, mod, ids):
    """Misma cuenta que Gen27W7NGJForCausalLM.forward para una fila, devolviendo las etapas intermedias."""
    lp, x_final, mix = mod.w7_dist_full(m, ids)
    lp = lp.float()
    lp_net = lp
    tabs = m._ng_tabs()
    if tabs:
        (f, B, S, _), hs = mod.ng_feats(tabs, m.ng_orders, ids)
        w = m.ng_gate(f, B, S, x_final, mix)
        b, t, V = lp.shape
        p = lp.exp()
        coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(-1)
        out = p * coef[..., None]
        flat = out.view(b * t, V)
        for i, o in enumerate(m.ng_orders):
            pk, pa = tabs[f"ng_pk{o}"], tabs[f"ng_pa{o}"]
            h, fi = hs[i], f[..., i]
            lo = torch.searchsorted(pk, h)
            hi = torch.searchsorted(pk, h | mod._NG_LOW, right=True)
            n = torch.where(fi, hi - lo, 0).flatten()
            tot = int(n.sum())
            if tot == 0:
                continue
            rows = torch.repeat_interleave(torch.arange(b * t, device=ids.device), n)
            start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            idx = lo.flatten()[rows] + (torch.arange(tot, device=ids.device) - start)
            tok = pk[idx] & mod._NG_LOW
            val = pa[idx].float() * (w[..., 1 + i] / B[..., i]).flatten()[rows]
            flat.index_put_((rows, tok), val, accumulate=True)
        lp = out.clamp_min(1e-30).log()
        lp = lp - lp.logsumexp(dim=-1, keepdim=True)
    lp_ng = lp
    index = dict(position=m.position, offset=m.offset, corpus=m.corpus)
    pack = mod.feature_pack(ids, lp_ng, index)
    features, prior, cnt, tok, freq, seen = pack
    gate = m._readout
    mode = m.config.readout_mode
    assert mode == "full", mode
    temp, copy, bias = gate.controls(pack)
    core = (lp_ng * (1 + temp[..., None]) + copy[..., None] * seen).log_softmax(-1)
    wg = (prior + bias).sigmoid().clamp_max(.91) * (cnt > 0)
    q = core.exp() * (1 - wg[..., None])
    lp_gate = q.scatter_add(2, tok, wg[..., None] * freq).clamp_min(1.e-35).log()
    pen = m.config.pair_penalty * m._admissible[ids].float()
    lp_final = (lp_gate - pen).log_softmax(-1)
    zc = (core.exp() * torch.exp(-pen)).sum(-1)
    return dict(final=lp_final, gate=lp_gate, ng=lp_ng, net=lp_net, core=core, x_final=x_final,
                temp=temp, copy=copy, bias=bias, prior=prior, wg=wg, cnt=cnt, tok=tok, freq=freq, seen=seen,
                zc=zc, pen=pen, longest=features[..., 5] * 10.0)


HALF = True  # cache_050 se guardó en fp16; cache_cal100.py lo pone a False para guardar las fuentes en fp32


def summarize(m, ids, tgt, st, V):
    T = ids.size(1)
    srcs = [st[k][0] for k in ("final", "gate", "ng", "net", "core")]
    stack = torch.stack(srcs, -1)                                  # [T, V, 5]
    g = tgt[:, None, None].expand(T, 1, 5)
    lpy = stack.gather(1, g)[:, 0]                                 # [T, 5]
    tie = torch.arange(V, device=ids.device, dtype=torch.float32) * (-1e-7 / V)
    topf = (st["final"][0] + tie).topk(64, -1).indices             # [T, 64]
    topn = (st["net"][0] + tie).topk(16, -1).indices
    tlf = stack.gather(1, topf[..., None].expand(T, 64, 5))
    tln = stack.gather(1, topn[..., None].expand(T, 16, 5))
    adm = m._admissible[ids[0]]                                    # [T, V] bool (fila = token actual)
    seen = st["seen"][0] > 0.5
    # Continuaciones distintas de la coincidencia mas larga
    tok, freq = st["tok"][0], st["freq"][0]                        # [T, S]
    S = tok.size(-1)
    tk = torch.where(freq > 0, tok, V)
    srt, _ = tk.sort(-1)
    new = torch.ones_like(srt, dtype=torch.bool)
    new[:, 1:] = srt[:, 1:] != srt[:, :-1]
    gid = new.long().cumsum(-1) - 1
    cnts = torch.zeros(T, S, device=ids.device).scatter_add_(1, gid, (srt < V).float())
    vals = torch.full((T, S), V, device=ids.device, dtype=srt.dtype).scatter_(1, gid, srt)
    c32, i32 = cnts.topk(32, -1)
    u32 = torch.where(c32 > 0, vals.gather(1, i32), V)
    ug = u32.clamp_max(V - 1).long()
    uc = st["core"][0].gather(1, ug)
    un = st["ng"][0].gather(1, ug)
    core = st["core"][0]
    hc = -(core.exp() * core).sum(-1)
    fin = st["final"][0]
    hf = -(fin.exp() * fin).sum(-1)
    gi = torch.stack([st["temp"][0], st["copy"][0], st["bias"][0], st["prior"][0], st["wg"][0],
                      st["cnt"][0].float(), st["longest"][0].float(), st["zc"][0], hc, hf], -1)
    return dict(
        y=tgt.short(), lpy=lpy.float(), topf=topf.short(), tlf=tlf.half() if HALF else tlf.float(), topn=topn.short(),
        tln=tln.half() if HALF else tln.float(),
        gi=gi.float(), u32=u32.short(), c32=c32.short(), uc=uc.half(), un=un.half(),
        admf=adm.gather(1, topf), admn=adm.gather(1, topn), adm32=adm.gather(1, ug), admy=adm.gather(1, tgt[:, None])[:, 0],
        seenf=seen.gather(1, topf), seenn=seen.gather(1, topn), seen32=seen.gather(1, ug), seeny=seen.gather(1, tgt[:, None])[:, 0],
        xf=st["x_final"][0].half())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ck", type=Path, default=Path(r"C:\llm7\golfo\paola_casa\e3\ck_050"))
    a.add_argument("--primera", type=int, default=383488)
    a.add_argument("--filas", type=int, default=1400)
    a.add_argument("--salida", type=Path, required=True)
    a.add_argument("--bloque", type=int, default=100)
    x = a.parse_args()
    x.salida.mkdir(parents=True, exist_ok=True)

    tab = pq.read_table(PARQ, columns=["lang", "source"])
    langs = tab.column("lang").to_pylist()
    srcs = tab.column("source").to_pylist()
    tok = np.load(TOK, mmap_mode="r")
    rows = list(range(x.primera, x.primera + x.filas))
    assert rows[-1] < 500000
    q = json.loads((x.ck / "tokenizer.json").read_text(encoding="utf-8"))
    V = len(q["model"]["vocab"])

    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(str(x.ck), trust_remote_code=True, dtype=torch.float32,
                                             device_map={"": "cuda"}).eval()
    mod = sys.modules[type(m).__module__]
    print("cargado", type(m).__name__, round(time.time() - t0), "s", flush=True)
    meta = dict(ck=str(x.ck), primera=x.primera, filas=x.filas, V=V, pair_penalty=float(m.config.pair_penalty),
                fuentes=["final", "gate", "ng", "net", "core"])
    (x.salida / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    buf, first_block = {}, rows[0]
    with torch.no_grad():
        for n, r in enumerate(rows):
            ids_all = torch.tensor(np.asarray(tok[r][:1001], dtype=np.int64), device="cuda")
            ids, tgt = ids_all[None, :1000], ids_all[1:1001]
            if n == 0:
                ref = m(input_ids=ids).logits[0].float()          # inicializa indice, compuerta y pares
            st = pipeline(m, mod, ids)
            if n == 0:
                err = (st["final"][0] - ref).abs().max().item()
                print("comprobacion frente a forward:", err, flush=True)
                assert err < 1e-4, err
                del ref
            s = summarize(m, ids, tgt, st, V)
            s = {k: v.cpu().numpy() for k, v in s.items()}
            s["row"] = np.full(1000, r, np.int32)
            s["lang"] = np.full(1000, LANGS.index(lang_code(langs[r])), np.int8)
            s["wiki"] = np.full(1000, srcs[r] == "wiki", np.bool_)
            s["pos"] = np.arange(1000, dtype=np.int16)
            for k, v in s.items():
                buf.setdefault(k, []).append(v)
            del st
            if (n + 1) % x.bloque == 0 or n + 1 == len(rows):
                np.savez(x.salida / f"bloque_{first_block}.npz", **{k: np.stack(v) for k, v in buf.items()})
                done = n + 1
                el = time.time() - t0
                print(f"{done}/{len(rows)} filas  {el / 60:.1f} min  pico {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                      flush=True)
                buf, first_block = {}, r + 1
    print("FIN", flush=True)


if __name__ == "__main__":
    main()
