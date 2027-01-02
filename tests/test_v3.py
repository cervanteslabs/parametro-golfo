"""Pruebas unitarias en CPU para Golfo-Titán v3 (causalidad, ventanas, Cache, Post-Engram, MoS, AdEMAMix, HF y FLOPs)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from investigacion.v3.modeling_v3 import GolfoTitanLM, TitanConfig
from investigacion.v3.optim_v3 import TitanOptim
from investigacion.v3.presets_v3 import MINIGOLFO_CAP, SAFETY_CAP, audit_flops_live_v3, build_titan_preset, static_budget_v3
from investigacion.v3.train_v3 import export_hf_v3
from investigacion.v3.vocab_v3 import build_vocab_maps_v3


def _tiny_config(**overrides) -> TitanConfig:
    kw = dict(
        vocab_size=128,
        hidden_size=64,
        embed_dim=0,
        shared_emb_cols=24,
        num_hidden_layers=4,
        attn_dim=64,
        head_dim=16,
        num_kv_heads=2,
        sdpa_query_block=8,
        layer_windows=(6, 10, 0, 6),
        moe_layers=(0, 1, 2, 3),
        moe_experts=8,
        moe_topk=2,
        moe_shared_dim=64,
        moe_expert_dim=32,
        use_char_ngrams=True,
        char_buckets=64,
        char_dim=8,
        max_char_ngrams=6,
        lex_buckets_2g=32,
        lex_buckets_3g=32,
        lex_buckets_4g=16,
        lex_half_dim=4,
        use_morph_tables=True,
        suf2_buckets=16,
        suf3_buckets=16,
        suf4_buckets=16,
        pre3_buckets=16,
        lex_ple_rank=8,
        use_post_engram=True,
        post_engram_buckets_2g=32,
        post_engram_buckets_3g=32,
        post_engram_dim=4,
        pointer=32,
        pointer_heads=4,
        cache_heads=2,
        pointer_multilayer=True,
        mos_rank=16,
        max_position_embeddings=64,
    )
    kw.update(overrides)
    return TitanConfig(**kw)


def _populate_tiny_maps(net: GolfoTitanLM):
    v = net.config.vocab_size
    g = torch.Generator().manual_seed(7)
    char_t = torch.randint(1, net.config.char_buckets, (v, net.config.max_char_ngrams), generator=g)
    char_t[:2].zero_()
    char_t[:, -2:] = torch.where(torch.rand((v, 2), generator=g) < 0.4, 0, char_t[:, -2:])
    net.set_vocab_maps({
        "canon_table": torch.arange(v, dtype=torch.long),
        "suf2_table": torch.arange(v, dtype=torch.long) % net.config.suf2_buckets,
        "suf3_table": torch.arange(v, dtype=torch.long) % net.config.suf3_buckets,
        "suf4_table": torch.arange(v, dtype=torch.long) % net.config.suf4_buckets,
        "pre3_table": torch.arange(v, dtype=torch.long) % net.config.pre3_buckets,
        "char_ng_table": char_t,
    })


class TestGolfoTitanV3(unittest.TestCase):
    def test_vocab_maps_v3_deterministic_and_utf8(self):
        vm = build_vocab_maps_v3()
        self.assertEqual(vm["canon_table"].shape, (16384,))
        self.assertEqual(vm["char_ng_table"].shape, (16384, 12))
        self.assertEqual(int(vm["canon_table"][0]), 0)
        self.assertEqual(int(vm["canon_table"][1]), 1)
        self.assertEqual(int(vm["char_ng_table"][0].sum()), 0)
        self.assertEqual(int(vm["char_ng_table"][1].sum()), 0)
        self.assertGreater(vm["num_char_ngrams"], 10000)
        self.assertEqual(vm["incomplete_utf8"], 155)

    def test_strict_causality_eos_and_length_one(self):
        torch.manual_seed(11)
        net = GolfoTitanLM(_tiny_config()).eval()
        _populate_tiny_maps(net)

        ids = torch.randint(2, 128, (2, 24))
        ids[0, 11] = 1  # EOS
        ids[1, 7] = 1   # EOS
        with torch.no_grad():
            full_lp = net(ids).logits
            # Truncamiento: cambiar tokens > k no puede alterar ninguna posición <= k (incluye Cache, PostEngram, MoS, ROSA)
            ids_mut = ids.clone()
            ids_mut[:, 14:] = torch.randint(2, 128, (2, 10))
            mut_lp = net(ids_mut).logits
            self.assertLess((full_lp[:, :14] - mut_lp[:, :14]).abs().max().item(), 1e-5)

            # Prefijo exacto
            pref_lp = net(ids[:, :14]).logits
            self.assertLess((full_lp[:, :14] - pref_lp).abs().max().item(), 1e-5)

            # Aislamiento tras EOS: alterar el primer documento no afecta al segundo documento
            ids_eos = ids.clone()
            ids_eos[0, :11] = torch.randint(2, 128, (11,))
            eos_lp = net(ids_eos).logits
            self.assertLess((full_lp[0, 12:] - eos_lp[0, 12:]).abs().max().item(), 1e-5)

            # Longitud 1 (donde strict_prev es todo False y las cabezas de Cache deben enmascararse limpiamente)
            lp1 = net(ids[:, :1]).logits
            self.assertTrue(torch.isfinite(lp1).all())
            self.assertLess((lp1.exp().sum(dim=-1) - 1.0).abs().max().item(), 1e-4)

            # Invarianza a permutación de filas
            perm_lp = net(ids.flip(0)).logits.flip(0)
            self.assertLess((full_lp - perm_lp).abs().max().item(), 1e-5)

    def test_block_sliding_window_matches_dense_and_objective_matches_forward(self):
        torch.manual_seed(17)
        cfg_blk = _tiny_config(sdpa_query_block=5, layer_windows=(6, 11, 0, 6))
        cfg_dns = _tiny_config(sdpa_query_block=0, layer_windows=(6, 11, 0, 6))
        net_blk = GolfoTitanLM(cfg_blk).eval()
        net_dns = GolfoTitanLM(cfg_dns).eval()
        net_dns.load_state_dict(net_blk.state_dict(), strict=True)

        ids = torch.randint(2, 128, (2, 23))
        ids[0, 9] = 1
        y = torch.randint(2, 128, (2, 23))
        with torch.no_grad():
            lp_blk = net_blk(ids).logits
            lp_dns = net_dns(ids).logits
            self.assertLess((lp_blk - lp_dns).abs().max().item(), 1e-5)

            # Equivalencia exacta entre objective() y forward() (incluyendo MoS + Cache + copy + sufijos)
            _, tok_nll = net_blk.objective(ids, y)
            fwd_nll = -lp_blk.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            self.assertLess((tok_nll - fwd_nll).abs().max().item(), 1e-5)

    def test_optim_ademamix_polar_express_audit_and_resume(self):
        torch.manual_seed(23)
        for use_am, dense_only in ((True, True), (True, False), (False, False)):
            net = GolfoTitanLM(_tiny_config()).train()
            _populate_tiny_maps(net)
            opt = TitanOptim(
                net, batch=4, total_steps=20, use_ademamix=use_am,
                ademamix_dense_only=dense_only, use_polar_express=True,
            )
            self.assertEqual(len(opt.param_audit), sum(1 for p in net.parameters() if p.requires_grad))
            if use_am and dense_only:
                self.assertEqual(opt.param_audit["head.weight"]["opt"], "ademamix")
                self.assertEqual(opt.param_audit["lex_embs.0.weight"]["opt"], "adamw")
            ids = torch.randint(2, 128, (2, 16))
            y = torch.randint(2, 128, (2, 16))
            wr = torch.tensor([0.55, 2.05], dtype=torch.float32)
            loss, _ = net.objective(ids, y, router_tok_weights=wr)
            loss.backward()
            self.assertIsNotNone(net.head.weight.grad)
            self.assertIsNotNone(net.tokens.weight.grad)
            self.assertIsNotNone(net.post_engram.w_v.weight.grad)
            self.assertIsNotNone(net.char_ng_emb.weight.grad)
            self.assertIsNotNone(net.mos_up.weight.grad)
            opt.step(0, 20)
            sd = opt.state_dict()
            net2 = GolfoTitanLM(_tiny_config()).train()
            net2.load_state_dict(net.state_dict(), strict=True)
            opt2 = TitanOptim(
                net2, batch=4, total_steps=20, use_ademamix=use_am,
                ademamix_dense_only=dense_only, use_polar_express=True,
            )
            opt2.load_state_dict(sd)
            for m, o in ((net, opt), (net2, opt2)):
                m.zero_grad(set_to_none=True)
                l, _ = m.objective(ids, y, router_tok_weights=wr)
                l.backward()
                o.step(1, 20)
            for (k, v1), (_, v2) in zip(net.state_dict().items(), net2.state_dict().items(), strict=True):
                self.assertLess((v1.float() - v2.float()).abs().max().item(), 1e-6, f"Divergencia en {k}")

    def test_hf_export_and_reload_shared_emb(self):
        torch.manual_seed(31)
        net = GolfoTitanLM(_tiny_config(vocab_size=16384, shared_emb_cols=24)).eval()
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ck_test"
            export_hf_v3(net, net.state_dict(), dest)
            reloaded = AutoModelForCausalLM.from_pretrained(dest, trust_remote_code=True, dtype=torch.float32).eval()
            ids = torch.randint(2, 16384, (1, 12))
            with torch.no_grad():
                lp1 = net(ids).logits
                lp2 = reloaded(ids).logits
            self.assertLess((lp1 - lp2).abs().max().item(), 1e-5)

    def test_flagship_presets_static_and_live_flops_within_cap(self):
        # Auditoría ligera con seq_len=1000 en presets reducidos de tablas para velocidad de CI,
        # verificando además el presupuesto analítico completo de los 5 presets oficiales.
        for name in ("titan_c500_v31", "titan_a1920_v31", "titan_a1920", "titan_a1920_top3", "titan_a1920_mos", "titan_c500", "titan_c500_top3"):
            preset, net = build_titan_preset(name)
            opt = TitanOptim(net, batch=preset.batch, total_steps=preset.max_rows // preset.batch, use_ademamix=True)
            rep = static_budget_v3(net, opt, preset.max_rows, preset.batch)
            self.assertTrue(rep["pasa_verificar_buffers"], f"{name} buffers ratio={rep['ratio_buffers_persistentes']}")
            self.assertLessEqual(rep["flops_max_convencion_lider"], SAFETY_CAP, f"{name} supera 295 PF: {rep}")
            self.assertLessEqual(rep["flops_6nd_fila"], MINIGOLFO_CAP)

        # Comprobación exacta static == live FlopCounterMode en configuración compacta T=32
        net_s = GolfoTitanLM(_tiny_config(sdpa_query_block=8, layer_windows=(6, 10, 0, 6)))
        opt_s = TitanOptim(net_s, batch=2, total_steps=10, use_ademamix=True)
        rep_s = static_budget_v3(net_s, opt_s, max_rows=20, batch=2, seq_len=32)
        live_s = audit_flops_live_v3(net_s, opt_s, max_rows=20, batch=2, seq_len=32)
        self.assertEqual(
            live_s["flops_fc_bloques_recomp_qk"],
            rep_s["flops_math_bloques_recomp_qk"],
            f"Desajuste static vs FlopCounterMode: {live_s} vs {rep_s}",
        )


if __name__ == "__main__":
    unittest.main()
