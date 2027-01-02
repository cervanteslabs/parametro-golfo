"""Tests unitarios en CPU (<200 MB RAM) para Golfo-Titán v5."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
V5_DIR = ROOT / "investigacion" / "v5"
if str(V5_DIR) not in sys.path:
    sys.path.insert(0, str(V5_DIR))

from flops_audit_v5 import MINIGOLFO_CAP, audit_flops_v5, count_model_params_v5
from modeling_v5 import GolfoTitanV5ForCausalLM, build_tokenizer_tables_v5, make_v5_config
from optim_v5 import NorMuonV5Optim


class TestGolfoTitanV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok_p = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
        cls.vocab = json.loads(tok_p.read_text(encoding="utf-8"))["model"]["vocab"]
        cls.tables = build_tokenizer_tables_v5(cls.vocab)

    def _make_tiny(self, seed: int = 7) -> GolfoTitanV5ForCausalLM:
        torch.manual_seed(seed)
        cfg = make_v5_config(
            "v5_tiny",
            morph_vocab_size=int(self.tables["morph_vocab_size"]),
            morph_nnz=int(self.tables["morph_nnz"]),
            canon_vocab_size=int(self.tables["canon_vocab_size"]),
        )
        net = GolfoTitanV5ForCausalLM(cfg).eval()
        net.load_tokenizer_tables(self.tables)
        return net

    def test_v5_all_levers_causality_eos_and_normalization(self):
        net = self._make_tiny(11)
        g = torch.Generator().manual_seed(123)
        x = torch.randint(2, 16384, (2, 48), generator=g)
        x[:, 0] = 1
        x[:, 24] = 1

        with torch.no_grad():
            ob, xb, mb = net.forward_with_state(x)
            o0 = net(x[:1]).logits
            x_fut = x[:1].clone()
            x_fut[:, 20:] = torch.randint(2, 16384, (1, 28), generator=g)
            ofut = net(x_fut).logits
            x_doc = x[:1].clone()
            x_doc[:, 1:24] = torch.randint(2, 16384, (1, 23), generator=g)
            odoc = net(x_doc).logits

        self.assertEqual((o0[:, :20] - ofut[:, :20]).abs().max().item(), 0.0)
        self.assertLess((ob[:1] - o0).abs().max().item(), 1e-5)
        self.assertLess((o0[:, 24:] - odoc[:, 24:]).abs().max().item(), 1e-5)
        self.assertLess(ob.logsumexp(dim=-1).abs().max().item(), 1e-5)
        self.assertEqual(mb.shape[-1], 12)

    def test_objective_matches_forward_nll_with_canon_pgen_redist(self):
        net = self._make_tiny(17).eval()
        g = torch.Generator().manual_seed(77)
        x = torch.randint(2, 16384, (2, 33), generator=g)
        x[:, 0] = 1
        with torch.no_grad():
            lp = net(x[:, :-1]).logits
            nll_fwd = -lp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
            _, nll_obj, _ = net.objective(x[:, :-1], x[:, 1:], use_grouped_mm=False)
        diff = (nll_fwd - nll_obj).abs().max().item()
        self.assertLess(diff, 1e-4, f"Discrepancia forward vs objective con canon_pgen_redist: {diff}")

    def test_v5_train_step_with_antimem_byte_loss_and_stride2_resume(self):
        net1 = self._make_tiny(21).train()
        opt1 = NorMuonV5Optim(net1, batch=4, ns_iters=6, expert_ns_iters=6, expert_ortho_stride=2, ramp=1)
        g = torch.Generator().manual_seed(55)
        batches = [torch.randint(2, 16384, (2, 33), generator=g) for _ in range(4)]

        for s in range(2):
            net1.zero_grad(set_to_none=True)
            loss, _, loads = net1.objective(
                batches[s][:, :-1],
                batches[s][:, 1:],
                hash_blank=0.0,
                topk_drop=0.0,
                conf_damp_eta=0.25,
                byte_loss_norm=True,
                use_grouped_mm=False,
            )
            loss.backward()
            opt1.step(s, 10)
            net1.apply_router_bias_update(loads, 0.005)

        snap_m = {k: v.detach().cpu().clone() for k, v in net1.state_dict().items()}
        snap_o = opt1.state_dict()

        for s in range(2, 4):
            net1.zero_grad(set_to_none=True)
            loss, _, loads = net1.objective(
                batches[s][:, :-1],
                batches[s][:, 1:],
                conf_damp_eta=0.25,
                byte_loss_norm=True,
                use_grouped_mm=False,
            )
            loss.backward()
            opt1.step(s, 10)
            net1.apply_router_bias_update(loads, 0.005)

        net2 = self._make_tiny(999).train()
        opt2 = NorMuonV5Optim(net2, batch=4, ns_iters=6, expert_ns_iters=6, expert_ortho_stride=2, ramp=1)
        net2.load_state_dict(snap_m, strict=True)
        opt2.load_state_dict(snap_o, "cpu")
        for s in range(2, 4):
            net2.zero_grad(set_to_none=True)
            loss, _, loads = net2.objective(
                batches[s][:, :-1],
                batches[s][:, 1:],
                conf_damp_eta=0.25,
                byte_loss_norm=True,
                use_grouped_mm=False,
            )
            loss.backward()
            opt2.step(s, 10)
            net2.apply_router_bias_update(loads, 0.005)

        max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(net1.parameters(), net2.parameters()))
        self.assertEqual(max_diff, 0.0)

    def test_v5_full_meta_param_budget_166ep(self):
        cfg = make_v5_config(
            "v5_full",
            morph_vocab_size=int(self.tables["morph_vocab_size"]),
            morph_nnz=int(self.tables["morph_nnz"]),
            canon_vocab_size=int(self.tables["canon_vocab_size"]),
        )
        with torch.device("meta"):
            net_meta = GolfoTitanV5ForCausalLM(cfg)
        p_info = count_model_params_v5(net_meta)
        tokens_166 = 12968 * 64 * 1000
        flops_6nd = 6 * int(p_info["activos"]) * tokens_166
        self.assertLess(flops_6nd, MINIGOLFO_CAP)
        self.assertLess(float(p_info["ratio_buffers_pct"]), 0.1)

    def test_tiny_audit_v5(self):
        net = self._make_tiny(29).train()
        opt = NorMuonV5Optim(net, batch=2, ns_iters=6, expert_ns_iters=6, expert_ortho_stride=2, ramp=2)
        rep = audit_flops_v5(net, opt, batch=2, micro=2, steps=10, seq_len=32, device="cpu")
        self.assertTrue(rep["within_minigolfo_cap"])
        self.assertGreater(rep["flops_extended_causal"], 0)


if __name__ == "__main__":
    unittest.main()
