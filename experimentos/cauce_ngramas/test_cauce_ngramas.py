"""Pruebas locales de Cauce + Engram y Cauce + N-gram PLE."""
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from modeling_cauce_ngramas import CauceNgramConfig, CauceNgramLM, build_canon_table
from optim import Optim
from train import T, TOKENIZER, budget, configuration, plan


class BaseNgramTests:
    modo = "engram"

    def setUp(self):
        torch.manual_seed(101)
        cfg = CauceNgramConfig(
            vocab_size=32,
            hidden_size=64,
            head_dim=16,
            num_hidden_layers=4,
            intermediate_size=128,
            pointer=16,
            ngram_mode=self.modo,
            bigram_buckets=(61, 67),
            trigram_buckets=(71, 73),
            ngram_head_dim=8,
            engram_layers=(1, 3),
            ple_dim=16,
        )
        self.model = CauceNgramLM(cfg)
        # Tabla de canonicalización sintética para probar que se serializa y agrupa tokens
        canon = list(range(32))
        canon[9] = 4  # token 9 se canonicaliza a 4
        self.model.ngram_mem.set_canon_table(canon)
        # Dos secuencias con fronteras <eos> (id=1) en medio
        self.ids = torch.tensor([[1, 4, 7, 4, 7, 8, 1, 5, 9], [1, 8, 8, 8, 1, 7, 7, 9, 4]])

    def test_causal_and_doc_isolation(self):
        logits = self.model(self.ids).logits
        for n in (1, 3, 6, 8):
            torch.testing.assert_close(logits[:, :n], self.model(self.ids[:, :n]).logits)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(self.ids, dtype=torch.float))
        # Cambiar tokens del primer documento no debe alterar las memorias del segundo tras <eos>
        _, copy, _ = self.model.distributions(self.ids)
        self.assertEqual(copy[1, 4:, :4].count_nonzero().item(), 0)
        self.assertEqual(copy.triu(1).count_nonzero().item(), 0)

    def test_objective_and_optim(self):
        loss = self.model.objective(self.ids[:, :-1], self.ids[:, 1:])
        penalty = self.model.distributions(self.ids[:, :-1], True)[-1]
        torch.testing.assert_close(loss, self.model(self.ids, labels=self.ids).loss + 0.001 * penalty)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))
        Optim(self.model).step(0, 5000)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_export_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(net.ngram_mem.canon_table, self.model.ngram_mem.canon_table)
            torch.testing.assert_close(net(self.ids).logits, self.model(self.ids).logits)

    def test_budget_full_scale(self):
        batch, steps, cuts = plan()
        with torch.device("meta"):
            net = CauceNgramLM(configuration(self.modo))
            cost = budget(net, Optim(net, batch))
        self.assertLessEqual(cost["flops_6nd"], 3 * 10 ** 17)
        self.assertLessEqual(cost["flops"], 3 * 10 ** 17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual([i * batch * T for i in cuts], [p * 5_000_000 for p in (10, 25, 50, 75, 100)])
        print(f"[{self.modo}] params={cost['parametros']:,} activos={cost['activos']:,} "
              f"6ND={cost['flops_6nd']:.3e} flops={cost['flops']:.3e}")


class EngramTests(BaseNgramTests, unittest.TestCase):
    modo = "engram"


class PLETests(BaseNgramTests, unittest.TestCase):
    modo = "ple"


class CanonTokenizerTest(unittest.TestCase):
    def test_official_tokenizer_canon(self):
        if not TOKENIZER.exists():
            self.skipTest("Tokenizador oficial no presente")
        table = build_canon_table(TOKENIZER)
        self.assertEqual(len(table), 16384)
        self.assertEqual(table[0], 0)
        self.assertEqual(table[1], 1)
        unique = len(set(table))
        self.assertLess(unique, 16384)
        print(f"[canon] 16384 -> {unique} tokens únicos ({100 * (1 - unique / 16384):.1f}% compresión)")


if __name__ == "__main__":
    unittest.main()
