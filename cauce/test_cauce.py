"""Pruebas locales. No descargan ni entrenan con el examen."""
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from train import BATCH, CUTS, T, CauceConfig, CauceLM, Optim, budget


class CauceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.model = CauceLM(CauceConfig(vocab_size=32, hidden_size=64, head_dim=16, num_hidden_layers=2,
                                         intermediate_size=128, pointer=16))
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
        torch.testing.assert_close(loss, self.model(self.ids, labels=self.ids).loss)
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.model.parameters()))
        Optim(self.model).step(0, 5000)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            self.assertIs(net.tokens.weight, net.head.weight)
            torch.testing.assert_close(net(self.ids).logits, self.model(self.ids).logits)

    def test_budget(self):
        with torch.device("meta"):
            net = CauceLM(CauceConfig())
            cost = budget(net, Optim(net))
        self.assertLessEqual(cost["flops"], 3*10**17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual([i*BATCH*T for i in CUTS], [p*5_000_000 for p in (10, 25, 50, 75, 100)])


if __name__ == "__main__":
    unittest.main()
