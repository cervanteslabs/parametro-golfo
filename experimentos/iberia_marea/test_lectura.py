"""Slow, left-to-right probability reference for the frozen reader."""
import unittest
from pathlib import Path
import sys
import math
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lectura import read_text, forbidden, spelling, seen_tokens
from vocabulario import domain_counts


class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(132)
        torch.set_num_threads(3)
        v = 128
        cls.x = torch.tensor([[1, 21, 21, 32, 54, 91, 23, 1, 8, 41, 12, 41, 23, 82, 21]])
        # The binary mask, spelling graph and histograms do not use labels.
        cls.lex = {
            "forbid": torch.randint(0, 256, (v, v//8), dtype=torch.uint8),
            "lex_id": torch.arange(v).clamp_min(1),
            "lex_inner": torch.arange(v) % 4 == 2,
            "lex_keys":torch.tensor([21,41]),
            "lex_ends":torch.tensor([3,5], dtype=torch.int32),
            "lex_values":torch.tensor([0,5,9,3,7], dtype=torch.int16),
            "lex_counts":torch.tensor([4,1,7,3,2], dtype=torch.int32),
            "hist":torch.randint(10,20000,(8,v)),
        }
        cls.lex["lex_id"][:2]=0
        cls.lex["forbid"][:,0] &= 252
        probs = (torch.randn(4,1,cls.x.size(1),v)*1.8).softmax(-1)
        probs *= torch.randn(4,1,cls.x.size(1),1).softmax(0)
        cls.parts = tuple(probs)

    def test_histogram(self):
        src = np.array([[1,3,5,5],[1,6,9,2],[5,4,8,7]], np.uint16)
        hist = domain_counts(src,np.array([0,1,3]),np.array([0,1,0]),2)
        self.assertEqual(hist.sum(),6)
        self.assertEqual(hist[0,5],2)
        self.assertEqual(hist[3,9],1)
        self.assertEqual(hist[6].sum(),0)

    def test_prefix(self):
        x, lex = self.x, self.lex
        value = read_text(x,self.parts,lex,"low_r0.4")
        self.assertTrue(value.isfinite().all())
        self.assertLess(float(value.logsumexp(-1).abs().max()),1.e-6)
        other = x.clone()
        other[:,10:] = 99
        parts = [p.clone() for p in self.parts]
        for p in parts:
            p[:,10:]=.003
        altered=read_text(other,parts,lex,"low_r0.4")
        torch.testing.assert_close(value[:,:10],altered[:,:10],rtol=0.,atol=0.)
        pieces=read_text(x[:,7:],[p[:,7:] for p in self.parts],lex,"low_r0.4")
        torch.testing.assert_close(value[:,7:],pieces,rtol=0.,atol=3.e-6)
        seen = seen_tokens(x, self.parts[0])
        self.assertTrue(seen[0,1,21].item() == 1)
        self.assertTrue(seen[0,7].sum().item() == 0)
        self.assertTrue(seen[0,8,21].item() == 0)

    def test_incremental(self):
        """Independent full softmax of every code, then a token-at-a-time posterior."""
        x,lex=self.x,self.lex
        result=read_text(x,self.parts,lex,"low_r0.4")
        p, d, c, m = [a[0].double() for a in self.parts]
        invalid=forbidden(x,lex)[0].double()
        invalid[:,:2]=1.
        graph=spelling(x,lex)[0].double()
        data=lex["hist"].double()
        marginal=data.sum(0)+1.
        marginal /= marginal.sum()
        hist=data+10000.*marginal
        tilt=(hist/hist.sum(1,keepdim=True)/marginal).log().clamp(-4.,4.)*.075
        tilt=torch.cat([torch.zeros_like(tilt[:1]),tilt])
        # Each row of the dense reference is an entire lexical distribution.
        bank=torch.tensor([
            [1.0, 1.0, 1.0, 0.5, 0.3],
            [0.5, 1.0, 1.0, 0.5, 0.2],
            [0.5, 0.5, 1.0, 0.5, 0.15],
            [0.5, 1.0, 0.5, 0.5, 0.1],
            [1.0, 1.0, 1.0, 0.0, 0.05],
            [1.0, 1.0, 1.0, 1.0, 0.05],
            [0.25, 1.0, 1.0, 0.5, 0.1],
            [0.5, 0.5, 0.5, 0.5, 0.05],
        ],dtype=torch.float64)
        prior=bank[:,4]
        for weights in [[0.1, 0.2, 0.4, 0.2, 0.1],[.65,.35],[.5]+[.0625]*8]:
            prior=torch.outer(prior,prior.new_tensor(weights)).flatten()
        inv=prior.new_tensor([.90,.95,1.,1.05,1.10])
        seen=prior.new_zeros(p.size(-1))
        accumulated=prior.log()
        for i,k in enumerate(x[0].tolist()):
            if k<=1 or i==0:
                accumulated=prior.log()
                seen.zero_()
            else:
                seen[k]=.15
            prob=p[i]+m[i]*bank[:,0:1]+d[i]*bank[:,1:2]+c[i]*bank[:,2:3]
            score=prob.log()+bank[:,3:4]*graph[i]-math.log(256.)*invalid[i]
            mat=score[:,None]*inv[None,:,None]
            mat=mat[:,:,None]+torch.stack([torch.zeros_like(seen),seen])
            mat=mat[:,:,:,None]+tilt
            normalized=mat.reshape(len(prior),-1).softmax(-1)
            ref=(normalized*accumulated.softmax(-1)[:,None]).sum(0)
            self.assertLess(float((ref.log()-result[0,i]).abs().max()),1.e-5)
            if i+1<x.size(1):
                observed=int(x[0,i+1])
                accumulated=accumulated+0.4*normalized[:,observed].log()


if __name__=="__main__":
    unittest.main(verbosity=2)
