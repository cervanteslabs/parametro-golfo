"""Como ng_red_w7.py, pero guarda tambien el estado que mira la compuerta: estado final de la red (normalizado) y los
pesos de sus 11 ramas de salida, en float16. Filas de entreno solamente.

Uso: python ng_red_w7h.py CHECKPOINT FILA0 NFILAS SALIDA.npz
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ng_red_w7 import carga_red


def main():
    ck, r0, n, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    m = carga_red(ck).cuda().eval()
    import modeling_w7ng as W
    tok = np.load(os.environ.get("GOLFO_TOKENS", r"C:\llm7\golfo\cache\tokens.npy"), mmap_mode="r")
    x = torch.tensor(np.array(tok[r0:r0 + n]).astype(np.int64))
    lp, ent, lmax, hs = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            ids = x[i:i + 1].cuda()
            lo, xf, mix = W.w7_dist_full(m, ids[:, :-1])
            if i == 0:  # misma cuenta que el forward original
                ref = m(ids[:, :-1]).logits
                print("dif con forward original", float((ref - lo).abs().max()), flush=True)
            lo = lo[0].float()
            y = ids[0, 1:]
            lp.append(lo.gather(-1, y[:, None])[:, 0].cpu())
            ent.append((-(lo.exp() * lo).sum(-1)).cpu())
            lmax.append(lo.amax(-1).cpu())
            hs.append(torch.cat([W.rms_norm_ng(xf[0].float()), mix[0].float()], -1).half().cpu())
            if i % 50 == 0:
                print(i, round(time.time() - t0), "s", "nll", round(-torch.stack(lp).mean().item(), 4), flush=True)
    np.savez(out, lp=torch.stack(lp).numpy(), ent=torch.stack(ent).numpy(), lmax=torch.stack(lmax).numpy(),
             hs=torch.stack(hs).numpy(), fila0=r0)
    print("nll red", -torch.stack(lp).mean().item(), "tiempo", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
