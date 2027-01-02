"""Standalone test suite for KAN v4 package."""

import tempfile
import unittest

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .audit import LIMIT, audit
from .model import KANv4Config, KANv4LM
from .optim import KANv4Optim
from .train import diagnostic


class TestKANv4(unittest.TestCase):
    def test_full_audit_fits_500m_tokens(self):
        for mb in (64, 32, 16):
            rep = audit(microbatch=mb)
            self.assertEqual(rep["params"], 106_280_287)
            self.assertEqual(rep["steps"], 7812)
            self.assertEqual(rep["tokens"], 499_968_000)
            self.assertLessEqual(rep["flops"], LIMIT)

    def test_param_parity_causality_and_save_reload(self):
        cfg = KANv4Config(width=128, layers=2, hidden=256, buckets=2048)
        torch.manual_seed(101)
        net = KANv4LM(cfg)
        rep = audit(cfg, batch=4, length=32, limit=10**12)
        self.assertEqual(sum(p.numel() for p in net.parameters()), rep["params"])

        with torch.no_grad():
            for b in net.blocks:
                b.out.weight.normal_(0, 0.02)
                b.down.weight.normal_(0, 0.02)
            net.readout.weight.normal_(0, 0.02)

        x = torch.randint(2, 500, (2, 33))
        x[0, 10] = 1
        x[1, 19] = 1
        x2 = x.clone()
        x2[:, 16:] = torch.randint(2, 500, (2, 17))
        net.eval()
        with torch.no_grad():
            o1 = net(x[:, :-1]).logits
            o2 = net(x2[:, :-1]).logits
        self.assertEqual((o1[:, :16] - o2[:, :16]).abs().max().item(), 0.0)

        # Marginal vs dense loss parity
        loss_m = net(x[:, :-1], targets=x[:, 1:])
        loss_d = F.nll_loss(o1.reshape(-1, o1.size(-1)), x[:, 1:].reshape(-1))
        self.assertLess(abs(loss_m.item() - loss_d.item()), 1e-4)

        # Step + HF save/reload parity
        opt = KANv4Optim(net, use_bf16_polar=False)
        net.train()
        net.zero_grad(set_to_none=True)
        net(x[:, :-1], targets=x[:, 1:]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(1, 10)
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p).all())

        with tempfile.TemporaryDirectory() as td:
            net.save_pretrained(td)
            reloaded = AutoModelForCausalLM.from_pretrained(td, trust_remote_code=True)
            net.eval()
            reloaded.eval()
            with torch.no_grad():
                diff = (net(x[:, :-1]).logits - reloaded(x[:, :-1]).logits).abs().max().item()
            self.assertEqual(diff, 0.0)
            diag = diagnostic(reloaded)
            self.assertEqual(len(diag["layer_rmse"]), cfg.layers)
            self.assertTrue(all(torch.isfinite(torch.tensor(diag["layer_rmse"]))))


if __name__ == "__main__":
    unittest.main()
