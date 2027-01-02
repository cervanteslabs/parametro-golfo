"""Pruebas de CPU con entradas sintéticas. No descargan pesos ni datos."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from construir import V, indice
from piloto import N, estimar, favorable
from tema import IndiceTema, TemaMixin, _ALPHA_TEMA, _BETA_TEMA


class Lector:
    _tematizar = TemaMixin._tematizar

    def __init__(self, cache):
        self.cache = cache

    def _indice(self):
        return self.cache


class TestTema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(128)
        cls.train = rng.integers(2, V, (320, 1001), dtype=np.uint16)
        cls.train[:, 55] = 1
        cls.train[::11, :24] = 33
        cls.index = indice(cls.train)
        cls.cache = IndiceTema(*cls.index.values())
        cls.lector = Lector(cls.cache)
        cls.x = torch.tensor(rng.integers(2, V, 169, dtype=np.int64))
        cls.x[85] = 1
        gen = torch.Generator().manual_seed(151)
        cls.raw = (torch.randn(len(cls.x), V, generator=gen)*2).log_softmax(-1)

    def test_histograma_y_enlaces(self):
        hist = np.bincount(self.train.ravel(), minlength=V)
        hist[:2] = 0
        np.testing.assert_array_equal(hist, self.index["tema_freq"])
        for t in (0, 1, 33, *self.train[12, :50].tolist()):
            ini, fin = self.cache.fin[t:t+2]
            post = self.cache.post[ini:fin]
            cuenta = (self.train == t).sum(axis=1)
            rows = np.flatnonzero(cuenta)
            if t < 2 or len(rows) > len(self.train)//12:
                self.assertEqual(len(post), 0)
            else:
                np.testing.assert_array_equal(post >> 4, rows)
                np.testing.assert_array_equal(post & 15, np.minimum(cuenta[rows], 15))
        for i in (0, 2, 19, 110, 319):
            x = self.train[i].astype(np.int32)
            x[x <= 1] = 0
            p = np.where(x, (x << 14) + np.r_[x[1:], 0], 0)
            np.testing.assert_array_equal(np.sort(p), self.cache.pares[i])

    def test_causal_y_local(self):
        aplicar = self.lector._tematizar
        x, lp = self.x.clone(), self.raw
        r = aplicar(x, lp, True)
        self.assertTrue(torch.equal(r[:31], lp[:31]))
        self.assertTrue(torch.equal(r[85:117], lp[85:117]))
        self.assertGreater(float((r-lp).abs().max()), 1e-4)
        self.assertTrue(torch.equal(r[:70], aplicar(x[:70], lp[:70], True)))
        x[70:84] = 2
        self.assertTrue(torch.equal(r[:70], aplicar(x, lp, True)[:70]))
        x[:85] = 7
        self.assertTrue(torch.equal(r[85:], aplicar(x, lp, True)[85:]))
        self.assertTrue(torch.equal(r, aplicar(self.x, lp, True)))
        self.assertTrue(torch.equal(lp, aplicar(torch.ones_like(x), lp, True)))

    def test_grupos_y_condicional(self):
        x, lp = self.x, self.raw
        ids = lp.topk(96, dim=-1).indices
        head = ids[:, :32]
        solo = self.lector._tematizar(x, lp, False)
        self.assertTrue(torch.equal(solo.gather(1,head), lp.gather(1,head)))
        r = self.lector._tematizar(x, lp, True)
        self.assertTrue(torch.isfinite(r).all())
        self.assertLess(float(r.logsumexp(1).abs().max()), 2e-5)
        masa = lambda l: l.gather(1,head).exp().sum(1)
        torch.testing.assert_close(masa(r), masa(lp), rtol=0, atol=2e-6)
        _, q = self.cache.ajustes(x.int().numpy(), ids.int().numpy())
        self.assertIsNotNone(q)
        f, v, prob = q
        for i in np.unique(f)[:8]:
            at = f == i
            self.assertTrue(np.all(v[at] >= 2))
            self.assertFalse(np.isin(v[at], ids[i].numpy()).any())
            self.assertEqual(len(np.unique(v[at])), at.sum())
            self.assertAlmostEqual(float(prob[at].sum()), 1., places=6)
            a = lp[i].double().exp()
            a[ids[i]] = 0
            esperado = (1-_ALPHA_TEMA)*a / a.sum()
            esperado[v[at]] += _ALPHA_TEMA*torch.from_numpy(prob[at]).double()
            b = r[i].double().exp()
            b[ids[i]] = 0
            torch.testing.assert_close(b/b.sum(), esperado, rtol=1e-5, atol=1e-8)

    def test_coeficientes(self):
        s = json.loads(Path(__file__).with_name("ajuste.json").read_text())
        theta = np.linalg.solve(np.array(s["fisher"])+np.eye(5)*s["regularizacion"],
                                s["gradiente"]).clip(-1,1)
        np.testing.assert_allclose(theta, _BETA_TEMA, rtol=0, atol=1e-10)
        self.assertEqual(s["alfas"][int(np.argmin(s["delta_mili_bpb_bigrama"]))], _ALPHA_TEMA)

    def test_criterio(self):
        l = np.tile(["es","ca","gl","eu"], N//4)
        f = np.tile(["web"]*4+["wiki"]*4, N//8)
        b = np.full(N, 3000)
        self.assertTrue(favorable(estimar(np.full(N, -2.), b, l, f)))
        self.assertFalse(favorable(estimar(np.zeros(N), b, l, f)))
        self.assertFalse(favorable(estimar(np.repeat([-5., 1.], N//2), b, l, f)))


if __name__ == "__main__":
    unittest.main()
