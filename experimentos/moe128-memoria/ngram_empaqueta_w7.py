"""Mete la memoria de conteos de n-gramas en un checkpoint de alberti-v4 / moe128 y ajusta su compuerta.

Igual que ngram_empaqueta.py (Paola-Golfo), pero el checkpoint es el de Iznardo/Neorichi (Gen27W7ForCausalLM): la red
no se toca; se anaden las tablas como buffers y una compuerta pequena ajustada en filas de entreno que no estan en las
tablas, con las salidas de la red calculadas aparte (ng_red_w7.py). Nunca se usa el examen.

Uso: python ngram_empaqueta_w7.py --ck CK --tablas NGRAM/R499200 --red red.npz --salida OUT/ck_100
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import torch
from safetensors.torch import load_file, save_file

import modeling_paola_golfo as M
from ngram_empaqueta import bufs_de_tablas
from ng_red_w7 import construye_modeling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck", type=Path, required=True)
    ap.add_argument("--tablas", type=Path, nargs="+", required=True)
    ap.add_argument("--red", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--cmin", type=int, default=3)
    ap.add_argument("--cmax", type=int, default=7)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--estado", action="store_true", help="la compuerta mira el estado final de la red (hs del npz)")
    ap.add_argument("--prueba", action="store_true", help="ajuste previo en el 75 %% y medida en el 25 %% (gasta mas)")
    ap.add_argument("--tokens", type=Path, default=Path(r"C:\llm7\golfo\cache\tokens.npy"))
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    torch.manual_seed(a.semilla)
    orders = list(range(a.cmin, a.cmax + 1))
    bufs, sizes = bufs_de_tablas(a.tablas, orders)

    mini = dict(vocab_size=16384, num_hidden_layers=0, moe_experts=0, hidden_size=64, num_attention_heads=1,
                num_key_value_heads=1, intermediate_size=64, bigram_buckets=7, trigram_buckets=0, cache_dim=8,
                ngram_cmin=a.cmin, ngram_cmax=a.cmax, ngram_sizes=sizes, ngram_gate_hidden=64)
    m = M.PaolaGolfoForCausalLM(M.PaolaGolfoConfig(**mini))
    for k, v in bufs.items():
        setattr(m, k, v)
    with torch.no_grad():
        m.ng_g2.weight.zero_()
        m.ng_g2.bias.fill_(-2.0)
        m.ng_g2.bias[0] = 2.0

    red = np.load(a.red)
    r0 = int(red["fila0"])
    lp, ent, lmax = (torch.from_numpy(red[k]).float() for k in ("lp", "ent", "lmax"))
    n = lp.shape[0]
    hs = None
    if a.estado:
        hs = torch.from_numpy(red["hs"])
        m.ng_gh = torch.nn.Linear(hs.shape[-1], 1 + len(orders), bias=False)
        torch.nn.init.zeros_(m.ng_gh.weight)
    tok = np.load(a.tokens, mmap_mode="r")
    x = torch.from_numpy(np.array(tok[r0:r0 + n]).astype(np.int64))
    ids, y = x[:, :-1], x[:, 1:]
    with torch.no_grad():
        ctxs = m.ng_context(ids)
        q = m.ng_target(ctxs, y)
        miss = torch.stack([1.0 - S / B for h, f, B, S in ctxs], -1)
        fpres = torch.stack([f for h, f, B, S in ctxs], -1)
    print("tablas consultadas", round(time.time() - t0), "s; posiciones con algun orden:",
          round(fpres.any(-1).float().mean().item(), 3), flush=True)
    pnet = lp.exp()

    def pesos(sl):
        # igual que ng_weights del modelo (ng_addon_w7.py), con el termino del estado si lo hay
        ce, cl = ent[sl], lmax[sl]
        t = ce.size(-1)
        pos = torch.log1p(torch.arange(t, dtype=torch.float32))[None].expand_as(ce)
        fs, masks = [ce, cl, pos], []
        for h, f, B, S in ctxs:
            fb, BB, SS = f[sl], B[sl], S[sl]
            ff = fb.float()
            fs += [ff, ff * torch.log1p(BB), ff * SS / BB]
            masks.append(fb)
        lg = m.ng_g2(torch.nn.functional.gelu(m.ng_g1(torch.stack(fs, -1)))).float()
        if hs is not None:
            lg = lg + m.ng_gh(hs[sl].float()).float()
        mk = torch.stack([torch.ones_like(masks[0])] + masks, -1)
        return lg.masked_fill(~mk, float("-inf")).softmax(-1)

    def nll(sl):
        w = pesos(sl)
        p = pnet[sl] * (w[..., 0] + (w[..., 1:] * miss[sl]).sum(-1)) + (w[..., 1:] * q[sl]).sum(-1)
        return -p.clamp_min(1e-30).log().mean()

    params = list(m.ng_g1.parameters()) + list(m.ng_g2.parameters())
    if hs is not None:
        params += list(m.ng_gh.parameters())
    init = [p.detach().clone() for p in params]
    cut = int(n * 0.75)
    res = {}
    fases = (("prueba", slice(0, cut)),) if a.prueba else ()
    for fase, sl_fit in fases + (("final", slice(0, n)),):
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
                res = dict(nll_red=a0, nll_mezcla=b0, mejora_pct=100 * (1 - b0 / a0))
                print(f"filas no usadas para ajustar: nll red {a0:.4f} -> con memoria {b0:.4f}  mejora {100*(1-b0/a0):.2f} %",
                      flush=True)
            else:
                print(f"ajuste final (todas): nll {l.item():.4f}  (red {-lp.mean().item():.4f})", flush=True)
    with torch.no_grad():
        w = pesos(slice(0, n))
        print("peso medio por componente (red, ordenes):", [round(v, 3) for v in w.mean((0, 1)).tolist()])
        res.update(nll_red_todas=-lp.mean().item(), nll_mezcla_todas=l.item(), iters=a.iters, filas=[r0, r0 + n],
                   ordenes=orders, estado=bool(a.estado), semilla=a.semilla)

    a.salida.mkdir(parents=True, exist_ok=True)
    for f in a.ck.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", "config.json", "modeling_w7.py"):
            shutil.copy2(f, a.salida / f.name)
    shutil.copy2(construye_modeling(a.ck), a.salida / "modeling_w7ng.py")
    sd = load_file(str(a.ck / "model.safetensors"))
    sd.update(bufs)
    claves = ["ng_g1.weight", "ng_g1.bias", "ng_g2.weight", "ng_g2.bias"] + (["ng_gh.weight"] if hs is not None else [])
    msd = m.state_dict()
    for k in claves:
        sd[k] = msd[k].detach().clone().float().contiguous()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(a.salida / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(a.ck / "config.json", encoding="utf-8"))
    cfg.update(ngram_cmin=a.cmin, ngram_cmax=a.cmax, ngram_sizes=sizes, ngram_gate_hidden=64,
               ngram_gate_state=bool(a.estado),
               ngram_tablas=[t.name for t in a.tablas], ngram_filas_ajuste=[r0, r0 + n],
               model_type="gen27_w7_golfo_ng", architectures=["Gen27W7NGForCausalLM"],
               auto_map={"AutoConfig": "modeling_w7ng.Gen27W7NGConfig",
                         "AutoModelForCausalLM": "modeling_w7ng.Gen27W7NGForCausalLM"})
    json.dump(cfg, open(a.salida / "config.json", "w", encoding="utf-8"), indent=2)
    json.dump(res, open(a.salida / "ajuste_compuerta.json", "w", encoding="utf-8"), indent=2)
    print("escrito", a.salida, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
