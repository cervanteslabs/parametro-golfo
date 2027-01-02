"""Pruebas locales. No descargan ni entrenan con el examen."""
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from train import T, CauceConfig, CauceLM, Optim, budget, configuration, plan


class CauceTests(unittest.TestCase):
    expertos = False
    libre = False
    lexico = False

    def setUp(self):
        torch.manual_seed(101)
        self.model = CauceLM(CauceConfig(vocab_size=32, hidden_size=64, head_dim=16, num_hidden_layers=2,
                                         intermediate_size=128, pointer=16, tie_word_embeddings=not self.libre,
                                         expertos=self.expertos, xsa=self.libre, gated=self.libre, pairs=128 if self.lexico else 0))
        self.ids = torch.tensor([[1, 4, 7, 4, 7, 8, 1, 1], [1, 8, 8, 8, 1, 7, 7, 9]])

    def test_causal(self):
        logits = self.model(self.ids).logits
        for n in (1, 3, 6):
            torch.testing.assert_close(logits[:, :n], self.model(self.ids[:, :n]).logits)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(self.ids, dtype=torch.float))
        _, copy, _ = self.model.distributions(self.ids)
        self.assertEqual(copy[1, 4:, :4].count_nonzero().item(), 0)
        self.assertEqual(copy.triu(1).count_nonzero().item(), 0)

    def test_objective(self):
        loss = self.model.objective(self.ids[:, :-1], self.ids[:, 1:])
        penalty = self.model.distributions(self.ids[:, :-1], True)[-1]
        torch.testing.assert_close(loss, self.model(self.ids, labels=self.ids).loss + .001*penalty)
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.model.parameters()))
        Optim(self.model).step(0, 5000)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            self.assertEqual(net.tokens.weight is net.head.weight, not self.libre)
            torch.testing.assert_close(net(self.ids).logits, self.model(self.ids).logits)

    def test_budget(self):
        batch, steps, cuts = plan(self.libre, self.lexico)
        with torch.device("meta"):
            net = CauceLM(configuration(self.libre, self.lexico, self.expertos))
            cost = budget(net, Optim(net, batch))
        if self.expertos:
            self.assertEqual(cost["parametros"] - cost["activos"], 6*3*768*net.config.intermediate_size)
            self.assertEqual(cost["desglose"]["router"], 6*6*4*768*cost["tokens"])
        self.assertLessEqual(cost["flops_6nd"], 3*10**17)
        self.assertLessEqual(cost["flops"], 3*10**17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual([i*batch*T for i in cuts], [p*5_000_000 for p in (10, 25, 50, 75, 100)])


class LibreTests(CauceTests):
    libre = True


class LexicoTests(LibreTests):
    lexico = True

    def test_ema(self):
        state = self.model.state_dict()
        ema = {k: torch.zeros_like(v) for k, v in state.items()}
        torch._foreach_lerp_(list(ema.values()), list(state.values()), .5)
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d, state_dict=ema)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            for name, value in net.state_dict().items():
                torch.testing.assert_close(value, .5*state[name])


class ExpertTests(LibreTests):
    expertos = True

    def test_route(self):
        block = self.model.layers[1]
        for x in (torch.randn(2, 8, 64), torch.ones(2, 8, 64)):
            score, ids = block.router(x).max(-1)
            dense = torch.stack([b(a(x).relu().square()) for a, b in zip(block.expand, block.reduce)], 2)
            want = dense.gather(2, ids[..., None, None].expand(-1, -1, 1, 64)).squeeze(2)
            torch.testing.assert_close(block.route(x)[0], want * (2*score.sigmoid())[..., None])
        with torch.autocast("cpu", torch.bfloat16):
            loss = self.model.objective(self.ids[:, :-1], self.ids[:, 1:])
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.model.parameters()))

    def test_limit(self):
        with torch.device("meta"):
            cfg = configuration(True, False, True)
            cfg.intermediate_size = 2432
            net = CauceLM(cfg)
            with self.assertRaises(ValueError):
                budget(net, Optim(net, 50))


class LexicoExpertTests(ExpertTests):
    lexico = True


if __name__ == "__main__":
    unittest.main()
