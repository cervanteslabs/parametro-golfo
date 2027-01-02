"""Pruebas con prefijos sintéticos. No usan el examen."""
from contextlib import nullcontext
from unittest.mock import patch
from torch.utils._python_dispatch import TorchDispatchMode
import tempfile
import unittest
from transformers import AutoModelForCausalLM, AutoTokenizer
from train import *
from modeling_hnet import boundaries, ema, F
from budget import cost
from optim import schedule


def tiny():
    return HNetLM(HNetConfig(hidden_size=64, inner=128, ff=128, inner_ff=256, vocab_size=256,
                              buckets=256, lexical=32, pointer=32, outer_layers=1, inner_layers=1))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(SEED)
        torch.set_num_threads(2)

    def test_budget(self):
        c = HNetConfig()
        amount = sum(verify(c).values())*STEPS
        assert .999*LIMIT < amount <= LIMIT and LIMIT == 292897989328896000
        assert list(CUTS) == [391, 976, 1953, 2930, 3906]
        self.assertAlmostEqual(schedule(STEPS-1), .035)
        print("FLOPs",amount,"de",LIMIT)

    def test_forward_cost(self):
        class Count(TorchDispatchMode):
            macs = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
                    self.macs += out.numel()*args[0].size(-1)
                return out

            def attention(self, q, k, v, is_causal):
                assert is_causal and q.shape == k.shape == v.shape
                self.macs += q.numel()*(q.size(-2)+1)
                return q

        with torch.device("meta"):
            m = HNetLM(HNetConfig())
            ids = torch.empty(1,LENGTH,dtype=torch.long)
            with Count() as trace, patch.object(F,"scaled_dot_product_attention",trace.attention), \
                    patch.object(torch,"autocast",return_value=nullcontext()):
                m.objective(ids, ids)
            c = verify(m.config)
            # El producto escalar del router usa multiplicación elemento a elemento y reducción.
            assert 6*BATCH*(trace.macs+(LENGTH-1)*m.config.hidden_size) == sum(c.values())-c["muon"]

    def test_router(self):
        x = torch.randn(7, 1000)
        x[0].fill_(2)
        x[1].fill_(-2)
        k = boundaries(x)
        assert k[:,0].all() and (k.view(7,50,20).sum(-1)==10).all()
        for cut in (1, 7, 19, 20, 53, 903):
            y = x.clone()
            y[:,cut:] *= -1
            assert torch.equal(k[:,:cut], boundaries(y)[:,:cut])

    def test_ema(self):
        x, p = torch.randn(3,77,64), torch.rand(3,77)
        ys = []
        prev = torch.zeros_like(x[:,0])
        for k in range(x.size(1)):
            prev = torch.lerp(prev, x[:, k], p[:, k,None].clamp(1e-4,1-1e-4))
            ys.append(prev)
        torch.testing.assert_close(ema(x,p),torch.stack(ys,1),rtol=1e-4,atol=5e-6)

    @torch.no_grad()
    def test_causality(self):
        m = tiny().eval()
        x = torch.randint(0,256,(3,99))
        a = m(x).logits
        torch.testing.assert_close(a.exp().sum(-1),torch.ones_like(a[...,0]))
        for cut in (1,13,20,37,77):
            y = x.clone()
            y[0,cut:] = 7
            y[1:] = 3
            for b in (m(y).logits, m(x[:1,:cut]).logits):
                torch.testing.assert_close(a[0,:cut],b[0,:cut],rtol=3e-5,atol=2e-5)

    def test_gradient_and_resume(self):
        m = tiny()
        opt = Optim(m)
        assert opt.flops == cost(m.config)["muon"]
        x = torch.randint(0,256,(4,61))
        def step(net, solver, i):
            net.zero_grad(set_to_none=True)
            loss,nll,_,_ = net.objective(x[:,:-1], x[:,1:])
            with torch.no_grad():
                logits = net(x[:,:-1]).logits
                torch.testing.assert_close(nll,F.nll_loss(logits.flatten(0,1),x[:,1:].flatten()))
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            assert net.anticipate.weight.grad.norm() > 0
            solver.step(i)
        step(m,opt,0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"first.pt"
            save(path,m,opt,{"test":1},1,2.)
            other = tiny()
            o = Optim(other)
            with self.assertRaises(ValueError):
                restore(path,other,o,{"test":2})
            assert restore(path,other,o,{"test":1}) == (1,2.)
            step(m,opt,1)
            step(other,o,1)
            for a,b in zip(m.parameters(),other.parameters(),strict=True):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

    @torch.no_grad()
    def test_hf(self):
        m = tiny().eval()
        x = torch.randint(0,256,(2,43))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"ck_010"
            export(m,path)
            t = AutoTokenizer.from_pretrained(path)
            assert len(t)==16384 and t.eos_token_id==1
            other = AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True)
            torch.testing.assert_close(m(x).logits, other(x).logits)


if __name__ == "__main__":
    unittest.main()
