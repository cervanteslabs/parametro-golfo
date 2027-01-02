"""Prueba de kNN-LM sobre moe128, solo con filas de entreno: almacen = estado final normalizado de la red (512) en unas
filas, con el token siguiente como valor; consultas = otras filas. Mide cuanto baja el nll de la red al mezclar
p = (1 - lam) p_red + lam p_knn, eligiendo lam y la temperatura en la primera mitad de las consultas y midiendo en
la segunda. No escribe nada.

Uso: python prueba_knn_w7.py red.npz N_ALMACEN N_CONSULTA [K] [HUECO]  (consultas tras HUECO filas: las filas seguidas son el mismo texto)
"""
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(14)
red = np.load(sys.argv[1])
na, nq = int(sys.argv[2]), int(sys.argv[3])
K = int(sys.argv[4]) if len(sys.argv) > 4 else 64
gap = int(sys.argv[5]) if len(sys.argv) > 5 else 100
r0 = int(red["fila0"])
tok = np.load(os.environ.get("GOLFO_TOKENS", r"C:\llm7\golfo\cache\tokens.npy"), mmap_mode="r")
y = torch.from_numpy(np.array(tok[r0:r0 + na + gap + nq, 1:]).astype(np.int64))
hs = red["hs"]
t0 = time.time()
keys = torch.from_numpy(hs[:na, :, :512].reshape(-1, 512)).float()
vals = y[:na].reshape(-1)
q = torch.from_numpy(hs[na + gap:na + gap + nq, :, :512].reshape(-1, 512)).float()
yq = y[na + gap:na + gap + nq].reshape(-1)
lp = torch.from_numpy(red["lp"][na + gap:na + gap + nq].reshape(-1)).float()
print("almacen", keys.shape, "consultas", q.shape, round(time.time() - t0), "s", flush=True)
sims, idx = [], []
for i in range(0, q.size(0), 4096):
    s = q[i:i + 4096] @ keys.T
    v, j = s.topk(K, dim=-1)
    sims.append(v)
    idx.append(j)
    if i % (4096 * 10) == 0:
        print(i, round(time.time() - t0), "s", flush=True)
sims, idx = torch.cat(sims), torch.cat(idx)
hit = (vals[idx] == yq[:, None]).float()
print("vecinos listos", round(time.time() - t0), "s; acierto del 1er vecino", round(hit[:, 0].mean().item(), 3), flush=True)
pnet = lp.exp()
half = q.size(0) // 2
best = None
for T in (2.0, 4.0, 8.0, 16.0, 32.0):
    w = ((sims - sims[:, :1]) / T).softmax(-1)
    pk = (w * hit).sum(-1)
    for lam in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
        p = (1 - lam) * pnet + lam * pk
        l1 = -p[:half].clamp_min(1e-30).log().mean().item()
        if best is None or l1 < best[0]:
            best = (l1, T, lam)
l0a, l0b = -lp[:half].mean().item(), -lp[half:].mean().item()
_, T, lam = best
w = ((sims - sims[:, :1]) / T).softmax(-1)
pk = (w * hit).sum(-1)
p = (1 - lam) * pnet + lam * pk
l1b = -p[half:].clamp_min(1e-30).log().mean().item()
print(f"elegido T={T} lam={lam} (en la 1a mitad: {l0a:.4f} -> {best[0]:.4f})")
print(f"2a mitad: red {l0b:.4f} -> kNN {l1b:.4f}  mejora {100 * (1 - l1b / l0b):.3f} %")
