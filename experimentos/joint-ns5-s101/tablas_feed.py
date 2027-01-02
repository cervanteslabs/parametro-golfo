"""Alimenta el entreno con los rasgos de la memoria de n-gramas (Paola-Golfo, codigo propio, Apache-2.0).

Cada micro-lote usa solo tablas de filas que la red ya vio y que no incluyen las filas del propio micro-lote:
  primera pasada, tramo k (filas [62400k, 62400(k+1))): S_k = filas [0, 62400k)   (tramo 0: sin memoria)
  segunda pasada, tramo k: L_k = las 500.000 filas menos el tramo k
Los tramos y la vuelta a la fila 0 caen siempre en bordes de micro-lote de 32 filas (62.400 = 1.950 x 32 y
500.000 = 15.625 x 32), y se comprueba.
"""
from collections import OrderedDict
from pathlib import Path

import torch

from modeling_w7ngj import ng_feats

TRAMO = 62_400
N = 500_000


def nombre_tabla(g: int):
    ep, r = divmod(g, N)
    ch = r // TRAMO
    if ep == 0:
        return None if ch == 0 else f"S{ch}"
    return f"L{ch}"


class Tablas:
    def __init__(self, root: Path, orders, device: str, desplaza: int = 0, max_gpu: int = 2):
        self.root, self.orders, self.device = Path(root), list(orders), device
        self.desplaza = desplaza  # solo para pruebas cortas
        self.max_gpu = max_gpu
        self.gpu: OrderedDict = OrderedDict()

    def _get(self, nom: str) -> dict:
        if nom in self.gpu:
            self.gpu.move_to_end(nom)
            return self.gpu[nom]
        while len(self.gpu) >= self.max_gpu:
            self.gpu.popitem(last=False)
            torch.cuda.empty_cache()
        d = torch.load(self.root / f"{nom}.pt", map_location="cpu", weights_only=True)
        d = {k: v.to(self.device, non_blocking=True) for k, v in d.items()}
        self.gpu[nom] = d
        print(f"[memoria] tabla {nom} cargada", flush=True)
        return d

    @torch.no_grad()
    def feats(self, ids: torch.Tensor, y: torch.Tensor, g0: int):
        n = ids.size(0)
        g0 = g0 + self.desplaza
        nom = nombre_tabla(g0)
        assert nombre_tabla(g0 + n - 1) == nom, f"el micro-lote {g0}..{g0 + n - 1} cruza un borde de tramo"
        b, t = ids.shape
        k = len(self.orders)
        if nom is None:
            z = torch.zeros((b, t, k), device=ids.device)
            return z.bool(), z + 1.0, z.clone(), z.clone()
        f, B, S, A = ng_feats(self._get(nom), self.orders, ids, y)[0]
        return f, B, S, A
