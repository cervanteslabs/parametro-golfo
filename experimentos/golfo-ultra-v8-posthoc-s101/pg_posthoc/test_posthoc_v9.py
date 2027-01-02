"""Pruebas de la calibración y exportación con datos sintéticos."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(RESEARCH.parents[1] / "leaderboard"))

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
import verificar
from pg_trainer.model_golfo_ultra import GolfoUltraAdapter, export_golfo_ultra_hf

from audit import LIMIT, charges, schedule
from bpe_pairs import conflicts, clear_observed, penalize
from fit_posthoc_v9 import parse_args, run
from ngram_memory import build_ngram, lookup_ng, reference_ngram
from packaging_v9 import certify
from phrase_memory import build_phrase, lookup_phrase, phrase_pack
from rutas_patch import ROUTES, expert_tiles, route_pick
from tables import TableCache

torch.set_num_threads(3)
TOK = RESEARCH.parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"


class Components(unittest.TestCase):
    def test_hash_sort_and_boundaries(self):
        rows = torch.tensor([[2,3,4,5,6,7,8,9,1,16,17,0,18,19,20,1],
                            [2,3,4,5,6,7,8,9,0,16,17,1,18,19,20,0],
                            [2,3,4,5,6,7,8,10,1,16,17,0,18,19,20,1]] * 2, dtype=torch.int16)
        actual = build_ngram(rows, "cpu", chunk=1)
        self.assertEqual(len(actual), 25)
        for k, v in reference_ngram(rows).items():
            self.assertEqual((v.dtype, v.numpy().tobytes()), (actual[k].dtype, actual[k].numpy().tobytes()))
        self.assertEqual(actual["ng_ck7"].numel(), 1)
        for boundary in (0, 1):
            q = torch.tensor([[2,3,4,5,6,7,8,boundary,2,3,4]])
            feats, f, *_ = lookup_ng(actual, q)
            self.assertFalse(f[:, 7:10].any())
            self.assertEqual(feats[0, 7].abs().sum(), 0)
            self.assertTrue(f[0, 10, 0])
            self.assertGreater(feats[0, 3, -10], 0)

    def test_singleton_mass(self):
        from ngram_memory import ConcordanceExact
        table = build_ngram(torch.tensor([[2,3,4,5],[2,3,4,5],[2,3,4,6]]), "cpu")
        ids = torch.tensor([[2,3,4]])
        gate = ConcordanceExact(4, 0)
        lp = torch.zeros(1,3,7).log_softmax(-1)
        p = gate(lp, torch.ones(1,3,4), lp[..., :0], lookup_ng(table, ids)).exp()
        stored = torch.sigmoid(torch.tensor(-4.)) * 2 / 3
        expected = torch.ones(7) * (1 - stored) / 7
        expected[5] += stored
        torch.testing.assert_close(p[0, 2], expected)
        torch.testing.assert_close(p[0, :2], lp[0, :2].exp())

    def test_phrase_boundary_and_seen(self):
        for stop in (0, 1):
            rows = torch.tensor([[15,16,17,18,stop,2,3,4,5,6,stop,7,8,9,10,stop]])
            table = build_phrase(rows, "cpu", 8)
            self.assertEqual(table["position"].tolist(), [8])
            match = lookup_phrase(table, rows, 16)
            self.assertEqual(match[0][0, 8], 4)
            self.assertEqual(match[1].sum(), 1)
            self.assertEqual(match[2][0, 8, 0], 6)
            lp = torch.randn(1,16,32).log_softmax(-1)
            feat, *_, seen = phrase_pack(rows, lp, match, 1)
            self.assertEqual(seen[0, 4].sum(), 0)
            self.assertEqual(seen[0, 8, 17], 0)
            self.assertEqual(feat[0, 10, 8], 0)

    def test_partial_hash_collision(self):
        # A forced collision with two matching final tokens after EOS must yield
        # no feature at all, even if the other two hash inputs are from the past.
        table = build_phrase(torch.tensor([[13,14,15,16,17]]), "cpu", bits=0)
        length, count, *_ = lookup_phrase(table, torch.tensor([[42,1,15,16]]), 5)
        self.assertEqual(length.sum(), 0)
        self.assertEqual(count.sum(), 0)

    def test_real_bpe(self):
        bad = conflicts(TOK)
        self.assertEqual(bad.sum(), 9319785)
        empty = clear_observed(bad, torch.empty((0, 2), dtype=torch.long))
        self.assertEqual(tuple(empty.shape), (16384, 2048))
        self.assertEqual(hashlib.sha256(empty.numpy()).hexdigest(),
                         "5ca7b9caf8e64dce381e6817a076a1cdcb330e82beacd443041300f030811735")
        i = int(bad.any(1).argmax())
        j = int(bad[i].argmax())
        rows = torch.tensor([[i, 1, j, 0, i]])
        self.assertTrue(torch.equal(clear_observed(bad, rows), empty))
        cleared = clear_observed(bad, torch.tensor([[i, j]]))
        lp = torch.randn(1, 1, 16384).log_softmax(-1)
        x = torch.tensor([[i]])
        out = penalize(lp, x, empty)
        self.assertAlmostEqual(float((out-lp)[0,0,j] - (out-lp)[0,0,1]), -7., places=5)
        out = penalize(lp, x, cleared)
        self.assertAlmostEqual(float((out-lp)[0,0,j] - (out-lp)[0,0,1]), 0., places=5)
        self.assertLess(float(out.logsumexp(-1).abs()), 1e-5)

    def test_margin_and_sigmoid(self):
        raw = torch.tensor([[4., 1., 2., -2.],[4., 1., 2., -2.]])
        bias = torch.tensor([[0., 1.4, 0., 0.],[0., 1.5, 0., 0.]])
        _, idx, w = route_pick(raw, bias, 2, True, "margin")
        self.assertEqual(idx.tolist(), [[0, 2], [0, 1]])
        ref = raw.gather(1, idx).sigmoid()
        torch.testing.assert_close(w, ref / ref.sum(-1, keepdim=True))

    def test_fp32_tiles(self):
        from pg_trainer.golfo_ultra_hf.modeling_golfo_ultra import expert_ffn_loop
        counts = torch.tensor([0,5,0,17,8,3,0])
        x = torch.randn(33, 64)
        up, down = torch.randn(7,32,64), torch.randn(7,64,32)
        torch.testing.assert_close(expert_tiles(x, counts, up, down, 8, "relu2"),
                                   expert_ffn_loop(x, counts, up, down, 8, "relu2"))


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(101)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.src, cls.out = cls.root / "source", cls.root / "output"
        cls.rows = torch.randint(3, 80, (48,65), dtype=torch.int16)
        cls.rows[:, :25] = torch.arange(5,30)
        cls.rows[:, 30] = 1
        cls.rows[:, 31:49] = torch.arange(5,23)
        cls.rows[12:24, -6:] = torch.arange(300,306)
        cls.lang = np.array(["es","ca","gl","eu"] * 12)
        spec = dict(hidden_size=64, num_hidden_layers=2, q_dim=64, kv_dim=32, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, num_experts=16, num_experts_per_tok=10,
                    moe_intermediate_size=32, shared_intermediate_size=64, swa_window=16, swa_global_every=2,
                    lex_table_primes=[1009,1013,1019,1021,1031,1033,1039,1049], lex_embed_dim=16, ple_dim=8,
                    pointer_heads=4, pointer_dim=8, router_bias_in_logits=True, use_copy_abstain=True,
                    use_canon_suffix=True, use_multilayer_pointer=True, use_long_suffix_16=True,
                    use_induction_pointer=True, use_delta_readout=True, delta_readout_dim=32,
                    use_token_lag=True, ffn_act="splinekan7_w7", moe_group_align=8,
                    use_morph_embed=True, morph_dim=8, use_morph_to_head=True, use_mos_morph=True, mos_rank=8,
                    use_logit_calib=True, logit_calib_mode="logsigmoid", use_rosa=True, use_rosa_mid=True,
                    use_lex_mid_inject=True, use_xsa=True, use_soft_xsa=True)
        m = GolfoUltraAdapter(spec).eval()
        cls.summary = dict(filas_distintas=48, filas_repetidas=12, tokens=60000,
                           flops_total_executed=1000000000, plan=dict(rows_used=60, total_steps=30),
                           params=dict(n_total=sum(p.numel() for p in m.parameters()), n_matmul_active=2000000))
        cls.cfg = dict(global_batch_rows=2)
        for cut in ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100"):
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(torch.randn_like(p) * .002)
                for moe in m.net.moe_layers():
                    moe.expert_bias.uniform_(-.2,.2)
            export_golfo_ultra_hf(m, cls.src / cut, 1000)
        for name, val in (("config", cls.cfg), ("resumen", cls.summary)):
            (cls.src / f"{name}.json").write_text(json.dumps(val))
        args = parse_args(["--source", str(cls.src), "--output", str(cls.out), "--cache", str(cls.root/"cache"),
                           "--device", "cpu", "--shard", "unused"])
        cls.report = run(args, cls.rows, cls.lang, n=8, tranche=12, bits=10)
        cls.final = AutoModelForCausalLM.from_pretrained(cls.out / "ck_100", trust_remote_code=True).eval()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_interpolation(self):
        a = load_file(self.src / "ck_100/model.safetensors")
        b = load_file(self.src / "ck_075/model.safetensors")
        buffers = dict(self.final.named_buffers())
        for name, v in a.items():
            ref = v if name in buffers else .8 * v + .2 * b[name]
            self.assertTrue(torch.equal(self.final.state_dict()[name], ref), name)
        self.assertTrue(any("expert_bias" in k and not torch.equal(a[k],b[k]) for k in a))

    @torch.no_grad()
    def test_routes_and_stack(self):
        model = self.final
        x = self.rows[:1, :-1].long()
        for k in (10, 6):
            for moe in model.moe_layers():
                moe.top_k = k
            lookup = model.retrieve(x)
            route = {r: model.stack(x, model.frozen(x, r), lookup, model.gates)[1].exp()
                     for r, _ in ROUTES["rutas6"]}
            self.assertFalse(torch.equal(route["normal"], route["swap"]))
            for mode in ("none", "rutas3", "rutas6"):
                model.config.posthoc_rutas_mode = mode
                actual = model(x).logits.exp()
                manual = sum(w * route[r] for r,w in ROUTES[mode])
                torch.testing.assert_close(actual, manual, rtol=2e-6, atol=1e-7)
            stats, _, ref = certify(model, x)
            self.assertEqual(stats["future_diff"], 0.)
            self.assertEqual(stats["eos_diff"], 0.)
            self.assertLess(stats["normalization"], 1e-5)
            model.config.posthoc_table_device = "cpu"
            model.to("cpu")
            cpu = model(x).logits
            model.config.posthoc_table_device = "device"
            model.to("cpu")
            self.assertLess((cpu - model(x).logits).abs().max().item(), 1e-6)
            bos = x.clone()
            bos[:,30] = 0
            before = model(bos).logits
            bos[:, :30] = 8
            self.assertTrue(torch.equal(before[:,30:], model(bos).logits[:,30:]))
        for moe in model.moe_layers():
            moe.top_k = 10

    @torch.no_grad()
    def test_full_length(self):
        x = self.rows[0].repeat(16)[:1000].unsqueeze(0).long()
        out = self.final(x).logits
        self.assertEqual(tuple(out.shape), (1, 1000, 16384))
        self.assertLess(float(out.logsumexp(-1).abs().max()), 1e-5)

    def test_leave_out_and_restore(self):
        report = self.report
        self.assertEqual(report["calibration"], [12,20])
        self.assertEqual(report["exclude_range"], [12,24])
        keep = torch.cat((self.rows[:12], self.rows[24:]))
        cache = TableCache(self.root/"cache", self.rows, TOK, "cpu", bits=10)
        data, info = cache.get(48, (12,24))
        self.assertEqual(info, report["fitting"])
        self.assertTrue(torch.equal(data["corpus"].view_as(keep), keep))
        self.assertFalse((data["corpus"] == 300).any())
        for k,v in {**reference_ngram(keep), **build_phrase(keep,"cpu",10),
                    "bpe_pairs": clear_observed(conflicts(TOK),keep)}.items():
            self.assertTrue(torch.equal(data[k],v), k)
        self.assertTrue(torch.equal(self.final.corpus.view_as(self.rows), self.rows))
        for k,v in reference_ngram(self.rows).items():
            self.assertTrue(torch.equal(self.final.state_dict()[k],v))

    def test_fitting_and_audit(self):
        r = self.report
        self.assertTrue(all(0 < v < float("inf") for v in r["peak_grad_norm"].values()))
        self.assertEqual(r["filas_repetidas"], 20)
        self.assertEqual(r["tokens"], 68 * 64)
        self.assertEqual(r["panel_range"], [16,20])
        self.assertEqual(len(r["prequential"]), 5)
        self.assertEqual(r["flops_total"], sum(r["charges"].values()))
        self.assertEqual(r["charges"]["interpolation"], 3 * self.summary["params"]["n_total"])
        self.assertEqual(r["charges"]["frozen"], 32 * sum(r["forward_per_row"].values()))
        self.assertEqual(r["charges"]["gate_matmuls"], 96 * 64 * r["gate_params"])
        self.assertEqual(sum(p.numel() for p in self.final.gates["phrase"].parameters()),483)
        with self.assertRaises(ValueError):
            charges(self.summary, self.final.config, dict(r,source_flops=LIMIT),
                    self.summary["params"]["n_total"], r["gate_params"], "rutas6", 65)

    def test_verifier_packages(self):
        for cut, prefix in zip(verificar.CORTES, (6,16,30,44,48)):
            dst = self.out / cut
            self.assertTrue(verificar.preparar_modelo(dst, codigo_revisado=True))
            stats = self.report["cuts"][cut]
            self.assertEqual(stats["prefix"], prefix)
            self.assertEqual(verificar.contar_parametros(dst), stats["safetensors_elements"])
            self.assertLessEqual(stats["reload_diff"], 1e-5)
            state = load_file(dst / "model.safetensors")
            self.assertTrue(torch.equal(state["corpus"], self.rows[:prefix].flatten()))
            if cut != "ck_100":
                self.assertEqual(state["gates.phrase.net.2.weight"].abs().sum(),0)

    def test_schedule_withholds_every_touched_tranche(self):
        self.assertEqual(schedule(self.summary, self.cfg, 48, 8, 16)["exclude_range"], [0,32])


if __name__ == "__main__":
    unittest.main(verbosity=2)
