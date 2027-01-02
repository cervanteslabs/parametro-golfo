"""Memoria temática causal de inferencia. Se añade al módulo original de Marea F."""
import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


_VT = 16384
# Coeficientes fijados antes del piloto en Marea. Ver el origen en README.md.
_BETA_TEMA = (0.0008302954168038112, -0.012292161852607487, 0.022894703015764576,
              0.196258461763299, 0.03691461340262873)
_ALPHA_TEMA = .01


class IndiceTema:
    """Índice inmutable. El estado de consulta dura como máximo una fila."""

    def __init__(self, pares, fin, post, freq):
        self.pares, self.fin, self.post = pares, fin, post
        self.freq = freq.astype(np.float64) / int(freq.sum())
        self.n = len(pares)
        self.df = np.diff(fin)
        self.idf = np.log(np.float32(self.n+1) / (self.df+1).astype(np.float32))
        a = np.arange(16, dtype=np.float32)
        self.tf = (2*a)/(1+a)

    def buscar(self, prefijo):
        # IDF y frecuencias proceden únicamente del corte de entrenamiento.
        w, c = np.unique(prefijo, return_counts=True)
        a = self.tf[np.minimum(c, 15)] * self.idf[w] * self.idf[w]
        orden = np.lexsort((-w, -a))
        orden = orden[self.df[w[orden]] > 0][:64]
        if not len(orden):
            return None
        score = np.zeros(self.n, np.float32)
        norma = np.float32(0.)
        for j in orden:
            v = w[j]
            z = self.post[self.fin[v]:self.fin[v+1]]
            score[z >> 4] += a[j] * self.tf[z & 15]
            norma += a[j]
        umbral = np.partition(score, self.n-32)[-32]
        if umbral <= 0:
            return None
        ids = np.flatnonzero(score > umbral)
        ids = np.concatenate((ids, np.flatnonzero(score == umbral)[:32-len(ids)]))
        ids = ids[np.lexsort((ids, -score[ids]))]
        margen = score[ids[0]]/norma - score[ids[-1]]/norma
        return ids, min(float(margen), 1.)

    def ajustes(self, x, top):
        # Una consulta al token 32 y después cada 64. Las posiciones de un
        # tramo comparten vecinos, nunca los tokens aún no leídos del tramo.
        t = len(x)
        delta = np.zeros(top.shape, np.float32)
        qpos, qids, qval = [], [], []
        b0, b1, b2, b3, b4 = _BETA_TEMA
        cortes = np.r_[-1, np.flatnonzero(x <= 1), t]
        for izq, fin in zip(cortes[:-1]+1, cortes[1:]):
            if fin-izq < 32:
                continue
            primero = np.full(_VT, t, dtype=np.int32)
            np.minimum.at(primero, x[izq:fin], np.arange(izq, fin, dtype=np.int32))
            for a in range(izq+31, fin, 64):
                resultado = self.buscar(x[izq:a+1])
                if resultado is None:
                    continue
                rows, margen = resultado
                b = min(a+64, fin)
                ids = top[a:b]
                pares = self.pares[rows]
                palabras = pares >> 14

                def lograzon(n):
                    h = np.bincount(palabras[:n].ravel(), minlength=_VT)
                    h[:2] = 0
                    return np.log((h[ids]+.5)/(self.freq[ids]*h.sum()+.5)).clip(-4, 4)

                z4, z32 = lograzon(4), lograzon(32)
                nuevo = primero[ids] > np.arange(a, b)[:, None]
                keys = pares[(pares & (_VT-1)) > 1]
                keys.sort()
                cur = x[a:b] << 14
                consultadas = cur[:, None] + ids
                c = keys.searchsorted(consultadas, side="right") - keys.searchsorted(consultadas)
                delta[a:b] = (z4*(b0+b3*margen) + z32*(b1+b4*nuevo) + b2*np.log1p(c)).clip(-2, 2)
                # Fuera de las 96 primeras, solo continuaciones documentadas.
                ini, end = keys.searchsorted(cur), keys.searchsorted(cur+_VT)
                for j in np.flatnonzero(end > ini):
                    v, cnt = np.unique(keys[ini[j]:end[j]]-cur[j], return_counts=True)
                    ok = ~np.isin(v, ids[j], assume_unique=True, kind="sort")
                    if ok.any():
                        qids.append(v[ok])
                        qval.append(cnt[ok] / cnt[ok].sum())
                        qpos.append(np.full(int(ok.sum()), a+j, dtype=np.int32))
        if not qids:
            return delta, None
        return delta, (np.concatenate(qpos), np.concatenate(qids),
                       np.concatenate(qval).astype(np.float32))


class TemaMixin:
    def __init__(self, config):
        super().__init__(config)
        if config.vocab_size != _VT or config.memory_rows != config.tema_filas:
            raise ValueError("El índice temático debe coincidir con el corte")
        self.register_buffer("tema_pares", torch.empty(config.tema_filas, 1001, dtype=torch.int32))
        self.register_buffer("tema_fin", torch.empty(_VT+1, dtype=torch.int32))
        self.register_buffer("tema_post", torch.empty(config.tema_nnz, dtype=torch.int32))
        self.register_buffer("tema_freq", torch.empty(_VT, dtype=torch.int64))
        self._indice_tema = None

    def _indice(self):
        if self._indice_tema is None:
            self._indice_tema = IndiceTema(*(x.detach().cpu().numpy() for x in
                (self.tema_pares, self.tema_fin, self.tema_post, self.tema_freq)))
        return self._indice_tema

    def _tematizar(self, tokens, lp, cabeza):
        # Las dos masas 1..32 y 33..V se conservan de forma independiente.
        # La distribución condicional de la cola se mezcla en log-espacio.
        if tokens.numel() < 32:
            return lp
        lp = lp.float()
        raw, ids = lp.topk(96, dim=-1)
        delta, q = self._indice().ajustes(tokens.int().cpu().numpy(), ids.int().cpu().numpy())
        if not delta.any() and q is None:
            return lp
        tilt = raw + torch.from_numpy(delta).to(lp.device)
        tail = lp.exp().scatter_(1, ids, 0.).sum(1, keepdim=True)
        escala = (raw[:, 32:].exp().sum(1, keepdim=True)+tail).log()
        escala -= (tilt[:, 32:].exp().sum(1, keepdim=True)+tail).log()
        out = lp + escala
        cambia = torch.from_numpy(delta.any(axis=1)).to(lp.device)
        if q is not None:
            f, v, prob = (torch.from_numpy(a).to(lp.device) for a in q)
            f, v = f.long(), v.long()
            cambia[f] = True
            activo = torch.zeros_like(tail)
            activo[f, 0] = _ALPHA_TEMA
            out += torch.log1p(-activo)
            extra = (tail[:, 0][f] * _ALPHA_TEMA * prob).log() + escala[:, 0][f]
            out[f, v] = torch.logaddexp(out[f, v], extra)
        head = raw[:, :32]
        if cabeza:
            head = tilt[:, :32].log_softmax(1) + head.logsumexp(1, keepdim=True)
        out.scatter_(1, ids, torch.cat([head, tilt[:, 32:] + escala], 1))
        return torch.where(cambia[:, None], out, lp)

    def forward(self, input_ids, labels=None, neural_only=False, **kwargs):
        if self.training:
            raise RuntimeError("La memoria temática se usa solo en inferencia")
        base = super().forward(input_ids, neural_only=neural_only, **kwargs).logits
        lp = base if neural_only else torch.stack([
            self._tematizar(x, r, self.config.tema_cabeza) for x, r in zip(input_ids, base)])
        loss = None if labels is None else F.nll_loss(
            lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)
