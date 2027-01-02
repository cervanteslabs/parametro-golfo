"""Comprehensive CPU unit tests for DPC-KAN-Picaro fusion."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from dpc_kan_picaro.audit import LIMIT_MINIGOLFO, audit_config
from dpc_kan_picaro.configuration_dpc_kan_picaro import DPCKanPicaroConfig
from dpc_kan_picaro.modeling_dpc_kan_picaro import DPCKanPicaroForCausalLM
from dpc_kan_picaro.optim_dpc_kan_picaro import FusedOptim
from dpc_kan_picaro.recipes import PILOT_RECIPES, get_recipe


def _tiny_cfg(**overrides) -> DPCKanPicaroConfig:
    kw = dict(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        head_dim=32,
        num_kv_heads=2,
        dpc_layers=(0, 2),
        dpc_heads=3,
        dpc_axis_width=32,
        pkm_capacity=32,
        pkm_sketch_dim=32,
        diag_rank=16,
        trigram_layers=(0,),
        trigram_window=64,
        trigram_cap=0.5,
        trigram_intra_doc=True,
        ffn_act="spline7",
        dual_pair_p1=127,
        dual_pair_p2=113,
        pair_dim=16,
        pointer=16,
        pointer_heads=1,
        max_position_embeddings=128,
    )
    kw.update(overrides)
    return DPCKanPicaroConfig(**kw)


class TestDPCKanPicaro(unittest.TestCase):
    def test_all_recipes_under_minigolfo_flop_budget(self):
        for name in PILOT_RECIPES + ("dpc4_kan_rosa_2h",):
            cfg, hp = get_recipe(name)
            rep = audit_config(cfg, batch=hp["batch"], ns_iters=hp["ns_iters"])
            self.assertTrue(rep["under_limit"], f"{name} over FLOP limit: {rep['flops_reported']}")
            self.assertLessEqual(rep["flops_6nd_total"], LIMIT_MINIGOLFO)
            self.assertLessEqual(rep["flops_exact_conservative"], LIMIT_MINIGOLFO)
            self.assertEqual(rep["tokens"], 500_000_000, f"{name} did not fit full 500M tokens: {rep['tokens']}")

    def test_strict_causality_forward_and_backward(self):
        for ph in (1, 2):
            torch.manual_seed(42)
            cfg = _tiny_cfg(pointer_heads=ph)
            net = DPCKanPicaroForCausalLM(cfg).eval()
            # Give non-zero weights to ROSA gate and suffix gate so every branch is active!
            with torch.no_grad():
                net.layers[0].trigram.gate.weight.fill_(0.05)
                net.layers[0].trigram.gate.bias.fill_(0.3)
                net.suffix_gate.fill_(0.2)
                net.unet_scales.fill_(0.1)

            ids_a = torch.randint(2, 128, (2, 32))
            ids_a[:, 15] = 1
            # Repeat a trigram before and after cut=20
            ids_a[:, 3:7] = torch.tensor([5, 6, 7, 8])
            ids_a[:, 10:13] = torch.tensor([5, 6, 7])
            ids_b = ids_a.clone()
            ids_b[:, 20:] = torch.randint(2, 128, (2, 12))

            with torch.no_grad():
                la = net(ids_a).logits
                lb = net(ids_b).logits
            diff = (la[:, :20] - lb[:, :20]).abs().max().item()
            self.assertLess(diff, 1e-5, f"Future leakage detected (pointer_heads={ph}): {diff}")

            # Backward causality: loss at position k must have zero gradient w.r.t. embeddings of tokens > k
            net.train()
            ids = torch.arange(2, 2 + 24).unsqueeze(0)  # all unique tokens!
            ids[0, 12] = 1
            logits = net(ids).logits
            loss = logits[0, 10].sum()
            loss.backward()
            emb_grad = net.tokens.weight.grad
            future_tok_ids = ids[0, 11:]
            future_grad = emb_grad[future_tok_ids].abs().max().item()
            self.assertEqual(future_grad, 0.0, f"Backward future grad leakage: {future_grad}")

    def test_rosa_zero_init_identity_and_intra_doc_isolation(self):
        torch.manual_seed(11)
        cfg_on = _tiny_cfg(trigram_layers=(0,))
        cfg_off = _tiny_cfg(trigram_layers=())
        net_on = DPCKanPicaroForCausalLM(cfg_on).eval()
        net_off = DPCKanPicaroForCausalLM(cfg_off).eval()
        # Copy matching parameters
        sd = {k: v for k, v in net_on.state_dict().items() if "trigram" not in k}
        net_off.load_state_dict(sd, strict=True)

        ids = torch.randint(2, 128, (2, 24))
        ids[:, 2:6] = torch.tensor([10, 11, 12, 13])
        ids[:, 14:17] = torch.tensor([10, 11, 12])
        with torch.no_grad():
            diff0 = (net_on(ids).logits - net_off(ids).logits).abs().max().item()
        self.assertLess(diff0, 1e-6, f"ROSA zero-init identity violated: {diff0}")

        # Now activate ROSA gate and verify cross-<eos> trigram does NOT trigger
        with torch.no_grad():
            net_on.layers[0].trigram.gate.bias.fill_(1.0)
            tok_e = torch.nn.functional.rms_norm(net_on.tokens(ids), (cfg_on.hidden_size,), eps=1e-6)
            doc_same = torch.zeros_like(ids)
            out_same = net_on.layers[0].trigram(tok_e, tok_e, doc_same)
            self.assertGreater(out_same[:, 16].abs().max().item(), 0.0)

            ids_split = ids.clone()
            ids_split[:, 10] = 1
            doc_split = (ids_split == 1).cumsum(-1)
            tok_e_split = torch.nn.functional.rms_norm(net_on.tokens(ids_split), (cfg_on.hidden_size,), eps=1e-6)
            out_split = net_on.layers[0].trigram(tok_e_split, tok_e_split, doc_split)
            self.assertEqual(out_split[:, 16].abs().max().item(), 0.0)

    def test_eval_right_padding_and_short_lengths(self):
        torch.manual_seed(9)
        cfg = _tiny_cfg()
        net = DPCKanPicaroForCausalLM(cfg).eval()
        for t in (1, 2, 3, 17, 64, 70):
            ids = torch.randint(2, 128, (2, t))
            with torch.no_grad():
                out = net(ids).logits
            self.assertEqual(tuple(out.shape), (2, t, cfg.vocab_size))
            self.assertTrue(torch.isfinite(out).all().item())
            # Verify log-probabilities sum to ~1
            prob_sum = out.exp().sum(-1)
            self.assertLess((prob_sum - 1.0).abs().max().item(), 1e-4)

    def test_optimizer_covers_all_params_and_steps(self):
        torch.manual_seed(5)
        cfg = _tiny_cfg(pointer_heads=2)
        net = DPCKanPicaroForCausalLM(cfg).train()
        opt = FusedOptim(net, batch=4, warmup=2, ramp=10)
        muon_ids = {id(p) for ps in opt.groups.values() for p in ps}
        adam_ids = {id(p) for g in opt.adam.param_groups for p in g["params"]}
        all_ids = {id(p) for p in net.parameters() if p.requires_grad}
        self.assertEqual(len(muon_ids & adam_ids), 0, "Duplicate param across Muon and AdamW")
        self.assertEqual(muon_ids | adam_ids, all_ids, "Missing params in optimizer")
        # Check spline coeffs have lr=0.003 and wd=0.0
        coeff_ids = {id(l.ffn.coeff) for l in net.layers}
        for g in opt.adam.param_groups:
            g_ids = {id(p) for p in g["params"]}
            if g_ids & coeff_ids:
                self.assertAlmostEqual(g["peak"], 0.003)
                self.assertEqual(g["weight_decay"], 0.0)
        # Step test
        ids = torch.randint(0, 128, (2, 17))
        loss, _ = net.objective(ids[:, :-1], ids[:, 1:])
        loss.backward()
        opt.step(0, 100)
        self.assertTrue(torch.isfinite(loss).item())

    def test_hf_save_and_reload_roundtrip(self):
        torch.manual_seed(3)
        cfg = _tiny_cfg()
        net = DPCKanPicaroForCausalLM(cfg).eval()
        ids = torch.randint(2, 128, (1, 19))
        with torch.no_grad():
            expected = net(ids).logits
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ck_test"
            net.save_pretrained(p, safe_serialization=True)
            reloaded = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True).eval()
            with torch.no_grad():
                got = reloaded(ids).logits
        self.assertLess((expected - got).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
