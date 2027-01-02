"""Salidas de la red de alberti-v4/moe128 (sin memoria) en filas de entreno para ajustar la compuerta: lp, entropia, lmax.

Uso: python ng_red_w7.py CHECKPOINT FILA0 NFILAS SALIDA.npz
Escribe tambien modeling_w7ng.py (modeling_w7.py original + memoria de conteos) junto a este script.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def construye_modeling(ck: Path) -> Path:
    """modeling_w7ng.py = modeling_w7.py del checkpoint (sin tocar) + ng_addon_w7.py."""
    dst = HERE / "modeling_w7ng.py"
    txt = (ck / "modeling_w7.py").read_text(encoding="utf-8") + (HERE / "ng_addon_w7.py").read_text(encoding="utf-8")
    dst.write_text(txt, encoding="utf-8")
    return dst


def carga_red(ck: Path):
    construye_modeling(ck)
    sys.path.insert(0, str(HERE))
    import modeling_w7ng as W
    from safetensors.torch import load_file
    cfg = json.load(open(ck / "config.json", encoding="utf-8"))
    for k in ("auto_map", "architectures", "model_type", "transformers_version", "dtype"):
        cfg.pop(k, None)
    for k in [k for k in cfg if k.startswith("ngram_")]:
        cfg.pop(k)
    m = W.Gen27W7ForCausalLM(W.Gen27W7Config(**cfg))
    sd = load_file(str(ck / "model.safetensors"))
    sd = {k: v for k, v in sd.items() if not k.startswith("ng_")}
    r = m.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys
    falta = [k for k in r.missing_keys if k not in ("cos", "sin", "tri", "dist_buckets", "router_bias_init")]
    assert not falta, falta
    return m


def main():
    ck, r0, n, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    m = carga_red(ck).cuda().eval()
    tok = np.load(os.environ.get("GOLFO_TOKENS", r"C:\llm7\golfo\cache\tokens.npy"), mmap_mode="r")
    x = torch.tensor(np.array(tok[r0:r0 + n]).astype(np.int64))
    lp, ent, lmax = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            ids = x[i:i + 1].cuda()
            lo = m(ids[:, :-1]).logits[0].float()  # log p normalizado, [1000, V]
            y = ids[0, 1:]
            lp.append(lo.gather(-1, y[:, None])[:, 0].cpu())
            ent.append((-(lo.exp() * lo).sum(-1)).cpu())
            lmax.append(lo.amax(-1).cpu())
            if i % 50 == 0:
                print(i, round(time.time() - t0), "s", "nll", round(-torch.stack(lp).mean().item(), 4), flush=True)
    np.savez(out, lp=torch.stack(lp).numpy(), ent=torch.stack(ent).numpy(), lmax=torch.stack(lmax).numpy(), fila0=r0)
    print("nll red", -torch.stack(lp).mean().item(), "tiempo", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
