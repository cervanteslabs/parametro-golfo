"""Mete la memoria de n-gramas en un checkpoint de Paola-Golfo y ajusta su compuerta. Codigo original.

1. Tablas (ngram_tablas.py) -> buffers: claves con el bit 63 cambiado (int64 ordenado), contexto con B (veces visto) y
   S (suma de los siguientes guardados), solo contextos con algun siguiente guardado.
2. Compuerta: se ajusta en filas de entreno que NO estan en las tablas (las que siguen a las de las tablas), con las
   salidas de la red calculadas aparte (ng_red.py). Nunca se usa el examen.
3. Escribe el checkpoint nuevo: pesos de la red + tablas + compuerta, config con ngram_*.

Uso: python ngram_empaqueta.py --ck RUN/ck_100 --tablas NGRAM/R499200 --red red.npz --salida RUN_NG/ck_100
"""
import argparse, json, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import modeling_paola_golfo as M

LOW = np.uint64((1 << 14) - 1)
SIGN = np.uint64(1 << 63)


def bufs_de_tablas(dirs, orders):
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    out, sizes = {}, {}
    for o in orders:
        d = next(Path(x) for x in dirs if (Path(x) / f"par_{o}.npy").exists())
        pk = np.load(d / f"par_{o}.npy")
        pa = np.load(d / f"parn_{o}.npy")
        if (d / f"ctxs_{o}.npy").exists():  # ya filtradas por ngram_tablas.py
            ck, cb, S = np.load(d / f"ctxf_{o}.npy"), np.load(d / f"ctxfn_{o}.npy"), np.load(d / f"ctxs_{o}.npy")
        else:
            ck = np.load(d / f"ctx_{o}.npy")
            cb = np.load(d / f"ctxn_{o}.npy")
            hi = pk & ~LOW
            st = np.concatenate([[0], np.flatnonzero(np.diff(hi)) + 1])
            uh, us = hi[st], np.add.reduceat(pa.astype(np.int64), st)
            i = np.searchsorted(uh, ck).clip(max=uh.size - 1)
            S = np.where(uh[i] == ck, us[i], 0)
            keep = S > 0
            ck, cb, S = ck[keep], cb[keep], S[keep]
        out[f"ng_ck{o}"] = torch.from_numpy((ck ^ SIGN).view(np.int64).copy())
        out[f"ng_cb{o}"] = torch.from_numpy(cb.astype(np.int32))
        out[f"ng_cs{o}"] = torch.from_numpy(np.minimum(S, cb).astype(np.int32))
        out[f"ng_pk{o}"] = torch.from_numpy((pk ^ SIGN).view(np.int64).copy())
        out[f"ng_pa{o}"] = torch.from_numpy(pa.astype(np.int32))
        sizes[str(o)] = [int(ck.size), int(pk.size)]
        print(f"orden {o}: contextos {ck.size:,}  pares {pk.size:,}", flush=True)
    return out, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck", type=Path, required=True)
    ap.add_argument("--tablas", type=Path, required=True)
    ap.add_argument("--tablas2", type=Path, default=None, help="otro directorio con mas ordenes (p. ej. 8-12)")
    ap.add_argument("--red", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cmin", type=int, default=3)
    ap.add_argument("--cmax", type=int, default=7)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--sin-ajuste", action="store_true", help="modo conjunto: la compuerta ya viene entrenada")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    orders = list(range(a.cmin, a.cmax + 1))
    bufs, sizes = bufs_de_tablas([a.tablas] + ([a.tablas2] if a.tablas2 else []), orders)
    if a.sin_ajuste:
        cfg = json.load(open(a.ck / "config.json"))
        assert cfg.get("ngram_joint") and cfg.get("ngram_cmin") == a.cmin and cfg.get("ngram_cmax") == a.cmax
        cfg["ngram_sizes"] = sizes
        cfg["ngram_tablas"] = a.tablas.name
        a.salida.mkdir(parents=True, exist_ok=True)
        for f in a.ck.iterdir():
            if f.name not in ("model.safetensors", "config.json") and f.is_file():
                shutil.copy2(f, a.salida / f.name)
        shutil.copy2(Path(M.__file__), a.salida / "modeling_paola_golfo.py")
        sd = load_file(str(a.ck / "model.safetensors"))
        sd.update(bufs)
        save_file({k: v.contiguous() for k, v in sd.items()}, str(a.salida / "model.safetensors"), metadata={"format": "pt"})
        json.dump(cfg, open(a.salida / "config.json", "w"), indent=2)
        print("escrito", a.salida, round(time.time() - t0), "s")
        return

    cfg = json.load(open(a.ck / "config.json"))
    cfg.update(ngram_cmin=a.cmin, ngram_cmax=a.cmax, ngram_sizes=sizes, ngram_gate_hidden=64)
    base = {k: v for k, v in cfg.items() if k not in ("auto_map", "architectures", "model_type", "transformers_version")}
    # modelo solo con la memoria (la red no hace falta para ajustar la compuerta): config minima con la misma memoria
    mini = dict(base, num_hidden_layers=0, moe_experts=0, hidden_size=64, num_attention_heads=1, num_key_value_heads=1,
                intermediate_size=64, bigram_buckets=7, trigram_buckets=0, cache_dim=8)
    m = M.PaolaGolfoForCausalLM(M.PaolaGolfoConfig(**mini))
    for k, v in bufs.items():
        setattr(m, k, v)
    # inicio de la compuerta: casi todo a la red
    with torch.no_grad():
        m.ng_g2.weight.zero_()
        m.ng_g2.bias.fill_(-2.0)
        m.ng_g2.bias[0] = 2.0

    red = np.load(a.red)
    r0 = int(red["fila0"])
    lp, ent, lmax = (torch.from_numpy(red[k]).float() for k in ("lp", "ent", "lmax"))
    n = lp.shape[0]
    tok = np.load(r"C:\llm7\golfo\cache\tokens.npy", mmap_mode="r")
    x = torch.from_numpy(np.array(tok[r0:r0 + n]).astype(np.int64))
    ids, y = x[:, :-1], x[:, 1:]
    with torch.no_grad():
        ctxs = m.ng_context(ids)
        q = m.ng_target(ctxs, y)  # [n, t, k]
        miss = torch.stack([1.0 - S / B for h, f, B, S in ctxs], -1)
        fpres = torch.stack([f for h, f, B, S in ctxs], -1)
    print("tablas consultadas", round(time.time() - t0), "s; posiciones con algun orden:",
          round(fpres.any(-1).float().mean().item(), 3), flush=True)
    pnet = lp.exp()

    def nll(sl):
        w = m.ng_weights([(h[sl], f[sl], B[sl], S[sl]) for h, f, B, S in ctxs], ent[sl], lmax[sl])
        p = pnet[sl] * (w[..., 0] + (w[..., 1:] * miss[sl]).sum(-1)) + (w[..., 1:] * q[sl]).sum(-1)
        return -p.clamp_min(1e-30).log().mean()

    params = list(m.ng_g1.parameters()) + list(m.ng_g2.parameters())
    init = [p.detach().clone() for p in params]
    cut = int(n * 0.75)
    for fase, sl_fit in (("prueba", slice(0, cut)), ("final", slice(0, n))):
        with torch.no_grad():
            for p, p0 in zip(params, init):
                p.copy_(p0)
        opt = torch.optim.Adam(params, lr=3e-3)
        for it in range(a.iters):
            opt.zero_grad()
            l = nll(sl_fit)
            l.backward()
            opt.step()
        with torch.no_grad():
            if fase == "prueba":
                a0, b0 = -lp[cut:].mean().item(), nll(slice(cut, n)).item()
                print(f"filas no usadas para ajustar: nll red {a0:.4f} -> con memoria {b0:.4f}  mejora {100*(1-b0/a0):.2f} %")
            else:
                print(f"ajuste final (todas): nll {l.item():.4f}  (red {-lp.mean().item():.4f})")
    with torch.no_grad():
        w = m.ng_weights(ctxs, ent, lmax)
        print("peso medio por componente (red, ordenes):", [round(v, 3) for v in w.mean((0, 1)).tolist()])

    # checkpoint nuevo
    a.salida.mkdir(parents=True, exist_ok=True)
    for f in a.ck.iterdir():
        if f.name not in ("model.safetensors", "config.json") and f.is_file():
            shutil.copy2(f, a.salida / f.name)
    shutil.copy2(Path(M.__file__), a.salida / "modeling_paola_golfo.py")
    sd = load_file(str(a.ck / "model.safetensors"))
    sd.update(bufs)
    for k in ("ng_g1.weight", "ng_g1.bias", "ng_g2.weight", "ng_g2.bias"):
        sd[k] = m.state_dict()[k].detach().clone().contiguous()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(a.salida / "model.safetensors"), metadata={"format": "pt"})
    json.dump(cfg, open(a.salida / "config.json", "w"), indent=2)
    print("escrito", a.salida, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
