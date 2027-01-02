"""Tests of the joint n-gram memory (pg_trainer/ng_joint.py) on a tiny GolfoUltra, CPU only.

python -m unittest pg_trainer.test_ng_joint   (from experimentos/gu, with PYTHONPATH=.)
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pg_posthoc"))

from ngram_memory import ConcordanceExact, build_ngram, lookup_ng  # noqa: E402
from pg_trainer.golfo_ultra_hf.modeling_golfo_ultra import OutputMixture  # noqa: E402
from pg_trainer.model_golfo_ultra import GolfoUltraAdapter, export_golfo_ultra_hf  # noqa: E402
from pg_trainer.ng_joint import (JointTables, empty_lookup, joint_mix_nll, table_name, table_ranges,  # noqa: E402
                                 train_lookup)

torch.set_num_threads(4)
SPEC = dict(hidden_size=64, num_hidden_layers=2, q_dim=64, kv_dim=32, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, num_experts=16, num_experts_per_tok=10,
            moe_intermediate_size=32, shared_intermediate_size=64, swa_window=16, swa_global_every=2,
            lex_table_primes=[1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049], lex_embed_dim=16, ple_dim=8,
            pointer_heads=4, pointer_dim=8, router_bias_in_logits=True, use_copy_abstain=True,
            use_canon_suffix=True, use_multilayer_pointer=True, use_long_suffix_16=True,
            use_induction_pointer=True, use_delta_readout=True, delta_readout_dim=32,
            use_token_lag=True, ffn_act="splinekan7_w7", moe_group_align=8,
            use_morph_embed=True, morph_dim=8, use_morph_to_head=True, use_mos_morph=True, mos_rank=8,
            use_logit_calib=True, logit_calib_mode="logsigmoid", use_rosa=True, use_rosa_mid=True,
            use_lex_mid_inject=True, use_xsa=True, use_soft_xsa=True, z_loss_coef=1e-4,
            use_bigram_logits=True, bigram_gate_bias_init=-2.0)


def make_rows(n=48, t=65, seed=7):
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(3, 40, (n, t), generator=g, dtype=torch.int16)
    rows[:, :25] = torch.arange(5, 30)          # repeated phrase: many stored n-grams
    rows[::3, 30] = 1                           # document boundaries
    rows[1::4, 44] = 0
    rows[:, 31:49] = torch.arange(5, 23)
    return rows


def perturb_gate(gate: ConcordanceExact, seed=3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in gate.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.3)


class JointMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(101)
        cls.m = GolfoUltraAdapter(SPEC).eval()
        cls.m.enable_ng_joint(0.5, seed=101)
        perturb_gate(cls.m.ng_gate)
        cls.rows = make_rows()
        cls.tabs = build_ngram(cls.rows[:40], "cpu")
        batch = cls.rows[40:43].long()
        cls.x, cls.y = batch[:, :-1], batch[:, 1:]

    def test_pieces_match_mixture_pieces(self):
        with torch.no_grad():
            p1, gen1, aux1, z1 = self.m.net.mixture_pieces(self.x, None, None, return_zsrc=True)
            p2, gen2, aux2, z2, hn = self.m.pieces_and_hidden(self.x)
            self.assertTrue(torch.equal(gen1, gen2))
            self.assertTrue(torch.equal(OutputMixture.target_log_probs(p1, self.x, self.y),
                                        OutputMixture.target_log_probs(p2, self.x, self.y)))
            self.assertTrue(torch.equal(p1.branch_w, p2.branch_w))
            self.assertEqual(tuple(hn.shape), (3, 64, 64))

    def test_no_memory_equals_original(self):
        w = torch.rand(self.x.shape)
        self.m.train()
        try:
            torch.manual_seed(5)
            ref = self.m.net.training_terms(self.x, self.y, token_weights=w)
            torch.manual_seed(5)
            got = self.m.joint_training_terms(self.x, self.y, w, None, None, empty_lookup(self.x))
        finally:
            self.m.eval()
        torch.testing.assert_close(got["nll_sum"], ref["nll_sum"], rtol=1e-6, atol=1e-5)
        torch.testing.assert_close(got["nll_raw"], ref["nll_raw"], rtol=1e-6, atol=1e-5)
        torch.testing.assert_close(got["ng_raw"], ref["nll_raw"], rtol=1e-6, atol=1e-5)
        torch.testing.assert_close(got["aux"], ref["aux"])
        torch.testing.assert_close(got["mix_sum"], ref["mix_sum"])

    def test_train_lookup_matches_inference(self):
        inf = lookup_ng(self.tabs, self.x)
        tr = train_lookup(self.tabs, self.x, self.y)
        for k, (a, b) in enumerate(zip(inf[:4], tr[:4])):
            self.assertTrue(torch.equal(a, b), k)
        self.assertGreater(int(tr[1].sum()), 50)       # the repeated phrase is found
        self.assertGreater(float(tr[4].sum()), 0)

    def test_target_prob_equals_inference_distribution(self):
        with torch.no_grad():
            pieces, _, _, _, hn = self.m.pieces_and_hidden(self.x)
            lp = OutputMixture.log_probs(pieces, self.x).float().log_softmax(-1)
            full = self.m.ng_gate(lp, hn, pieces.branch_w, lookup_ng(self.tabs, self.x))
            torch.testing.assert_close(full.exp().sum(-1), torch.ones(self.x.shape), rtol=0, atol=2e-5)
            ref = -full.gather(-1, self.y.unsqueeze(-1)).squeeze(-1)
            nll = -OutputMixture.target_log_probs(pieces, self.x, self.y)
            got = joint_mix_nll(self.m.ng_gate, nll, hn, pieces.branch_w, train_lookup(self.tabs, self.x, self.y))
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
            self.assertGreater(float((nll - got).max()), 0.05)    # the memory changes something

    def test_causal(self):
        with torch.no_grad():
            def mixnll(x, y):
                pieces, _, _, _, hn = self.m.pieces_and_hidden(x)
                nll = -OutputMixture.target_log_probs(pieces, x, y)
                return joint_mix_nll(self.m.ng_gate, nll, hn, pieces.branch_w, train_lookup(self.tabs, x, y))
            row = self.rows[41:42].long()
            a = mixnll(row[:, :-1], row[:, 1:])
            row2 = row.clone()
            row2[:, 40:] = torch.randint(3, 40, (1, row.size(1) - 40))
            b = mixnll(row2[:, :-1], row2[:, 1:])
            # targets up to position 38 (y[38] = row[39]) see only row[:40]
            torch.testing.assert_close(a[:, :39], b[:, :39], rtol=1e-5, atol=1e-5)

    def test_batch_independent(self):
        with torch.no_grad():
            def mixnll(x, y):
                pieces, _, _, _, hn = self.m.pieces_and_hidden(x)
                nll = -OutputMixture.target_log_probs(pieces, x, y)
                return joint_mix_nll(self.m.ng_gate, nll, hn, pieces.branch_w, train_lookup(self.tabs, x, y))
            both = mixnll(self.x, self.y)
            one = mixnll(self.x[1:2], self.y[1:2])
            torch.testing.assert_close(both[1:2], one, rtol=1e-4, atol=1e-4)

    def test_gradients_reach_gate_and_network(self):
        self.m.train()
        try:
            self.m.zero_grad(set_to_none=True)
            r = self.m(self.x, self.y, ng=train_lookup(self.tabs, self.x, self.y))
            (r["main_sum"] + r.get("extra_sum", 0)).backward()
        finally:
            self.m.eval()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in self.m.ng_gate.parameters()))
        self.assertGreater(float(self.m.net.embed_tokens.weight.grad.abs().sum()), 0)
        self.assertIn("ng_raw", r)
        self.m.zero_grad(set_to_none=True)

    def test_optimizer_groups_cover_gate(self):
        g = self.m.param_groups_v8()
        ids = {id(p) for p in g["gates"]}
        self.assertTrue(all(id(p) in ids for p in self.m.ng_gate.parameters()))
        seen = [id(p) for ps in g.values() for p in ps]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), {id(p) for p in self.m.parameters() if p.requires_grad})

    def test_export_writes_gate(self):
        with tempfile.TemporaryDirectory() as d:
            export_golfo_ultra_hf(self.m, Path(d) / "ck", 1000)
            sd = load_file(str(Path(d) / "ck" / "ng_joint.safetensors"))
            ref = self.m.ng_gate.state_dict()
            self.assertEqual(set(sd), set(ref))
            for k in ref:
                self.assertTrue(torch.equal(sd[k], ref[k].float()), k)
            fresh = ConcordanceExact(64, self.m.config.num_mix_branches)
            fresh.load_state_dict(sd)
            self.assertFalse(any(k.startswith("ng_gate") for k in load_file(str(Path(d) / "ck" / "model.safetensors"))))

    def test_gate_init_keeps_global_rng(self):
        torch.manual_seed(11)
        a = torch.rand(3)
        torch.manual_seed(11)
        m = GolfoUltraAdapter(SPEC)
        b1 = torch.rand(3)
        torch.manual_seed(11)
        m2 = GolfoUltraAdapter(SPEC)
        m2.enable_ng_joint(0.5, seed=101)
        b2 = torch.rand(3)
        self.assertTrue(torch.equal(b1, b2))
        self.assertFalse(torch.equal(a, b1))
        self.assertTrue(all(torch.equal(p1, p2) for p1, p2 in zip(m.net.parameters(), m2.net.parameters())))


class JointPhrase(unittest.TestCase):
    """[memoria de frases conjunta] the training path equals the inference stack (hf_wrapper.py.inc, before BPE)."""

    @classmethod
    def setUpClass(cls):
        from phrase_memory import build_phrase
        torch.manual_seed(101)
        cls.m = GolfoUltraAdapter(SPEC).eval()
        cls.m.enable_ng_joint(0.5, seed=101, phrase=True)
        perturb_gate(cls.m.ng_gate)
        perturb_gate(cls.m.phrase_gate, seed=4)
        cls.rows = make_rows()
        cls.tabs = {**build_ngram(cls.rows[:40], "cpu"), **build_phrase(cls.rows[:40], "cpu", 10)}
        batch = cls.rows[40:43].long()
        cls.x, cls.y = batch[:, :-1], batch[:, 1:]

    def look(self, x):
        from phrase_memory import lookup_phrase
        return {"ng": lookup_ng(self.tabs, x), "phrase": lookup_phrase(self.tabs, x, self.rows.size(1)),
                "n": int(self.tabs["position"].numel())}

    def mix(self, x, y):
        from pg_trainer.ng_joint import phrase_mix_nll
        pieces, _, _, _, hn = self.m.pieces_and_hidden(x)
        lp = OutputMixture.log_probs(pieces, x).float().log_softmax(-1)
        return phrase_mix_nll(self.m.ng_gate, self.m.phrase_gate, lp, hn, pieces.branch_w, self.look(x), x, y)[0]

    def test_equals_inference_stack(self):
        from phrase_memory import phrase_pack
        with torch.no_grad():
            pieces, _, _, _, hn = self.m.pieces_and_hidden(self.x)
            lp = OutputMixture.log_probs(pieces, self.x).float().log_softmax(-1)
            nll = -OutputMixture.target_log_probs(pieces, self.x, self.y)
            torch.testing.assert_close(-lp.gather(-1, self.y.unsqueeze(-1)).squeeze(-1), nll, rtol=1e-4, atol=1e-4)
            look = self.look(self.x)
            ng_lp = self.m.ng_gate(lp, hn, pieces.branch_w, look["ng"])
            final = self.m.phrase_gate(ng_lp, phrase_pack(self.x, ng_lp, look["phrase"], look["n"]))
            torch.testing.assert_close(final.exp().sum(-1), torch.ones(self.x.shape), rtol=0, atol=2e-5)
            ref = -final.gather(-1, self.y.unsqueeze(-1)).squeeze(-1)
            got = self.mix(self.x, self.y)
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
            self.assertGreater(float((final - ng_lp).abs().max()), 0.01)    # the phrase memory changes something
            self.assertGreater(float((nll - got).max()), 0.05)
            r = self.m.joint_training_terms(self.x, self.y, None, None, None, look)
            torch.testing.assert_close(r["ng_raw"], ref.sum(), rtol=1e-5, atol=1e-4)
            torch.testing.assert_close(r["nll_raw"], nll.sum(), rtol=1e-5, atol=1e-4)
            self.assertGreater(float(r["ng_use"]), 0)

    def test_causal(self):
        with torch.no_grad():
            row = self.rows[41:42].long()
            a = self.mix(row[:, :-1], row[:, 1:])
            row2 = row.clone()
            row2[:, 40:] = torch.randint(3, 40, (1, row.size(1) - 40))
            b = self.mix(row2[:, :-1], row2[:, 1:])
            torch.testing.assert_close(a[:, :39], b[:, :39], rtol=1e-5, atol=1e-5)

    def test_batch_independent(self):
        with torch.no_grad():
            both = self.mix(self.x, self.y)
            one = self.mix(self.x[1:2], self.y[1:2])
            torch.testing.assert_close(both[1:2], one, rtol=1e-4, atol=1e-4)

    def test_first_tranche_is_the_network(self):
        with torch.no_grad():
            r = self.m.joint_training_terms(self.x, self.y, None, None, None, {"ng": None})
            torch.testing.assert_close(r["ng_raw"], r["nll_raw"])
        self.m.train()
        try:
            self.m.zero_grad(set_to_none=True)
            r = self.m(self.x, self.y, ng={"ng": None})
            (r["main_sum"] + r.get("extra_sum", 0)).backward()
        finally:
            self.m.eval()
        for p in self.m.joint_gate_params():  # the optimizer needs a gradient tensor, here all zeros
            self.assertIsNotNone(p.grad)
            self.assertEqual(float(p.grad.abs().sum()), 0.0)
        self.m.zero_grad(set_to_none=True)

    def test_gradients_reach_both_gates_and_network(self):
        self.m.train()
        try:
            self.m.zero_grad(set_to_none=True)
            r = self.m(self.x, self.y, ng=self.look(self.x))
            (r["main_sum"] + r.get("extra_sum", 0)).backward()
        finally:
            self.m.eval()
        for gate in (self.m.ng_gate, self.m.phrase_gate):
            self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in gate.parameters()))
        self.assertGreater(float(self.m.net.embed_tokens.weight.grad.abs().sum()), 0)
        self.m.zero_grad(set_to_none=True)

    def test_optimizer_groups_and_export(self):
        from phrase_memory import Gate
        g = self.m.param_groups_v8()
        ids = {id(p) for p in g["gates"]}
        self.assertTrue(all(id(p) in ids for p in self.m.phrase_gate.parameters()))
        seen = [id(p) for ps in g.values() for p in ps]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), {id(p) for p in self.m.parameters() if p.requires_grad})
        with tempfile.TemporaryDirectory() as d:
            export_golfo_ultra_hf(self.m, Path(d) / "ck", 1000)
            sd = load_file(str(Path(d) / "ck" / "phrase_joint.safetensors"))
            fresh = Gate()
            fresh.load_state_dict(sd)
            for k, v in self.m.phrase_gate.state_dict().items():
                self.assertTrue(torch.equal(sd[k], v.float()), k)

    def test_phrase_tables_never_hold_own_rows(self):
        from phrase_memory import build_phrase
        rows = make_rows(n=48)
        jt = JointTables(rows.numpy().astype(np.uint16), "cpu", tramo=12, n=48, log=lambda *_: None, phrase=True,
                         bits=10)
        self.assertIsNone(jt.lookup(rows[:4, :-1].long(), rows[:4, 1:].long(), 0)["ng"])
        for g0 in (12, 36, 48, 72):
            r0 = g0 % 48
            look = jt.lookup(rows[r0:r0 + 4, :-1].long(), rows[r0:r0 + 4, 1:].long(), g0)
            keep = torch.cat([rows[a:b] for a, b in table_ranges(jt.name, 12, 48)])
            for k, v in build_phrase(keep, "cpu", 10).items():
                self.assertTrue(torch.equal(jt.tabs[k], v), (jt.name, k))
            self.assertEqual(look["n"], int(jt.tabs["position"].numel()))
            self.assertEqual(len(look["ng"]), 5)


class Tranches(unittest.TestCase):
    def test_names_and_ranges(self):
        t, n = 12, 48
        self.assertEqual([table_name(g, t, n) for g in (0, 11, 12, 47, 48, 59, 60, 95)],
                         [None, None, "S1", "S3", "L0", "L0", "L1", "L3"])
        self.assertEqual(table_ranges("S3", t, n), [(0, 36)])
        self.assertEqual(table_ranges("L0", t, n), [(12, 48)])
        self.assertEqual(table_ranges("L2", t, n), [(0, 24), (36, 48)])
        self.assertEqual(table_ranges("L3", t, n), [(0, 36)])
        # real sizes: tranche and wrap fall on 16-row micro-batch edges; the 2,048 calibration rows stay in L4
        self.assertEqual((62_400 % 16, 500_000 % 16), (0, 0))
        self.assertEqual(table_name(784_128 - 1), "L4")
        self.assertEqual(table_ranges("L4"), [(0, 249_600), (312_000, 500_000)])
        self.assertEqual(table_ranges("S8"), [(0, 499_200)])

    def test_tables_never_hold_own_rows(self):
        rows = make_rows(n=48)
        jt = JointTables(rows.numpy().astype(np.uint16), "cpu", tramo=12, n=48, log=lambda *_: None)
        for g0 in (12, 24, 36, 48, 60, 72, 84):
            r0 = g0 % 48
            x, y = rows[r0:r0 + 4, :-1].long(), rows[r0:r0 + 4, 1:].long()
            jt.lookup(x, y, g0)
            keep = torch.cat([rows[a:b] for a, b in table_ranges(jt.name, 12, 48)])
            ref = build_ngram(keep, "cpu")
            for k, v in ref.items():
                self.assertTrue(torch.equal(jt.tabs[k], v), (jt.name, k))
            own = set(range(r0, r0 + 4))
            used = {r for a, b in table_ranges(jt.name, 12, 48) for r in range(a, b)}
            self.assertFalse(own & used)
            if g0 < 48:
                self.assertTrue(all(r < g0 for r in used))
        f = jt.lookup(rows[:4, :-1].long(), rows[:4, 1:].long(), 0)[1]
        self.assertFalse(f.any())
        with self.assertRaises(AssertionError):
            jt.lookup(rows[:4, :-1].long(), rows[:4, 1:].long(), 10)


class Flops(unittest.TestCase):
    def test_gate_is_charged(self):
        from types import SimpleNamespace
        from pg_trainer.flops_audit import ng_joint_per_token
        m = GolfoUltraAdapter(SPEC)
        self.assertEqual(ng_joint_per_token(m.config, SimpleNamespace(ng_joint=False)), 0)
        per = ng_joint_per_token(m.config, SimpleNamespace(ng_joint=True))
        m.enable_ng_joint()
        self.assertGreaterEqual(per, 6 * sum(p.numel() for p in m.ng_gate.parameters()))
        both = ng_joint_per_token(m.config, SimpleNamespace(ng_joint=True, ng_joint_phrase=True, seq_len=1000))
        m.enable_ng_joint(phrase=True)
        self.assertGreaterEqual(both - per, 6 * sum(p.numel() for p in m.phrase_gate.parameters()) + 4000)


if __name__ == "__main__":
    unittest.main()
