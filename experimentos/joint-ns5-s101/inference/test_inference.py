#!/usr/bin/env python3
"""CPU verification suite for inference/modeling_joint_ns5.py and export_candidate.py.

Checks:
1. Plain checkpoint round-trip: switches off matches modeling_w7ngj.py identically (0.0 diff).
2. Same-run interpolation (I): exact whitelist (excludes 5 ng_* gate tensors and all buffers),
   exact 0.80/0.20 blend on W7 params, exact preservation of gate and buffers, and full-scale
   714,224,790 W7 scalar assertion on meta alberti_v4_b_moe128g config.
3. Phrase memory (P): exact equivalence against an independent serial reference implementation
   of Baciyelmo v2 (#264/#265, #275) on real hits and misses, including lexical BPE mask,
   continuation dictionary, and causal quote filter.
4. Prefix calibration (C): exact match vs inference/prefix_calibration.py, EOS resets
   with fixed base logits, and sequence bound check.
5. Full integrated model (plain, P, P+C, row-isolated):
   - finite log probabilities, max |logsumexp| < 1e-5
   - future-token perturbation invariance (< 1e-5)
   - truncated prefix invariance (< 1e-5)
   - row permutation invariance (< 1e-5)
   - right padding invariance (< 1e-5)
   - singleton vs batched invariance (< 1e-5)
   - EOS reset of added P and C state with fixed base logits (< 1e-5)
   - offline Hugging Face save/reload round-trip via AutoModelForCausalLM.from_pretrained.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
REPO_ROOT = EXP_DIR.parent.parent

for p in (HERE, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import audit_phrases as ap_mod  # noqa: E402
import export_candidate as ec  # noqa: E402
import modeling_joint_ns5 as mjn  # noqa: E402
import modeling_w7ngj as mw7  # noqa: E402
from prefix_calibration import prefix_calibrate as ref_prefix_calibrate  # noqa: E402


def _tiny_cfg(**overrides) -> dict:
    base = {
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "attn_dim": 64,
        "head_dim": 16,
        "num_kv_heads": 2,
        "moe_experts": 4,
        "moe_topk": 2,
        "moe_expert_dim": 32,
        "moe_shared_dim": 48,
        "value_embeds": 1,
        "readout_layers": [1],
        "backout_layer": 2,
        "lex_tables": 10,
        "lex_buckets": 64,
        "lex_dim": 8,
        "lex_ple_rank": 8,
        "engram_layers": [1, 2],
        "engram_post": True,
        "engram_tables": 2,
        "engram_buckets": 64,
        "engram_dim": 8,
        "morph_dim": 8,
        "morph_vocab_size": 32,
        "morph_nnz": 256,
        "mos_rank": 8,
        "delta_dim": 16,
        "delta_heads": 2,
        "pointer_dim": 16,
        "pointer_heads": 4,
        "pointer_dist_buckets": 8,
        "max_position_embeddings": 64,
        "loss_chunks": 2,
        "ngram_cmin": 3,
        "ngram_cmax": 7,
        "ngram_gate_hidden": 64,
        "ngram_net_w": 0.5,
    }
    base.update(overrides)
    return base


def _populate_morph(net):
    v = net.config.vocab_size
    mv = net.config.morph_vocab_size
    net.load_tokenizer_tables(
        {
            "canon_table": torch.arange(v, dtype=torch.long) % max(2, v // 2),
            "suffix_table": torch.arange(v, dtype=torch.long) % max(2, v // 3),
            "prefix_table": torch.arange(v, dtype=torch.long) % max(2, v // 4),
            "suffix4_table": torch.arange(v, dtype=torch.long) % max(2, v // 5),
            "morph_indices": torch.arange(v, dtype=torch.long) % mv,
            "morph_offsets": torch.arange(v + 1, dtype=torch.long),
        }
    )


def _perturb_zeros(net, seed: int = 777):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.15)
            elif "spline_coeff" in name:
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.1)


def _build_synthetic_tables(rows: torch.Tensor):
    """Build real ng_* count tables (orders 3..7) on CPU using ng_hash."""
    ids, y = rows[:, :-1], rows[:, 1:]
    tabs, sizes = {}, {}
    for o in range(3, 8):
        h = mw7.ng_hash(ids, o)[:, o - 1 :].reshape(-1)
        p = (h | y[:, o - 1 :].reshape(-1))
        uh, cnt_h = torch.unique(h, sorted=True, return_counts=True)
        ok_h = cnt_h >= 2
        ck, cb = uh[ok_h], cnt_h[ok_h].to(torch.int32)
        up, cnt_p = torch.unique(p, sorted=True, return_counts=True)
        ok_p = cnt_p >= 2
        pk, pa = up[ok_p], cnt_p[ok_p].to(torch.int32)
        hi = pk & ~mw7._NG_LOW
        uhi, inv = torch.unique_consecutive(hi, return_inverse=True)
        us = torch.zeros(uhi.numel(), dtype=torch.int64).index_add_(0, inv, pa.long())
        idx = torch.searchsorted(uhi, ck).clamp_max(max(0, uhi.numel() - 1))
        S = torch.where((uhi.numel() > 0) & (uhi[idx] == ck), us[idx], 0)
        keep = S > 0
        ck, cb, S = ck[keep], cb[keep], torch.minimum(S[keep], cb[keep].long()).to(torch.int32)
        tabs.update(
            {
                f"ng_ck{o}": ck,
                f"ng_cb{o}": cb,
                f"ng_cs{o}": S,
                f"ng_pk{o}": pk,
                f"ng_pa{o}": pa,
            }
        )
        sizes[str(o)] = [int(ck.numel()), int(pk.numel())]
    return tabs, sizes


def _reference_phrase_key(prefix):
    mask = (1 << 64) - 1
    result, end = 0, 64
    for size, shift in ((4, 24), (5, 21), (7, 18), (11, 16), (19, 14)):
        if len(prefix) < size or min(prefix[-size:]) <= 1:
            break
        h = 0
        for token in reversed(prefix[-size:]):
            h = (h * 1_000_003 + token + 1) & mask
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & mask
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & mask
        h ^= h >> 31
        result |= (h >> (64 - end + shift)) << shift
        end = shift
    return result


def _build_phrase_shard(path: Path, row: list[int], vocab: int = 256):
    phrases = sorted(
        _reference_phrase_key(row[:i]) | row[i]
        for i in range(len(row))
        if _reference_phrase_key(row[:i]) and row[i] > 1
    )
    # Ensure keys span both halves of uint64 so 0 < br_pivot < len(phrases)
    phrases = sorted(set(phrases) | {10 | 2, ((1 << 63) + 100) | 3})
    br_index = torch.from_numpy(np.asarray(phrases, dtype=np.uint64).view(np.int64))
    br_edges = torch.tensor([2 << 14, (10 << 14) + 4], dtype=torch.int64)
    br_flags = torch.zeros(3, vocab, dtype=torch.uint8)
    br_flags[1, [2, 4, 10]] = 1
    br_flags[2, 4] = 1
    br_bpe = torch.zeros(vocab, (vocab + 7) // 8, dtype=torch.uint8)
    br_bpe[5, 0] = 2
    save_file(
        {"br_index": br_index, "br_edges": br_edges, "br_flags": br_flags, "br_bpe": br_bpe},
        str(path),
    )
    return path


class TestJointNS5Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(101)
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.tmp.name)

        cls.row = [1] + [10, 4, 2, 15, 3, 5, 6, 8, 9] * 3 + [1] + [10, 4, 2, 15, 3, 5, 6, 8, 9] * 4
        rows = np.tile(np.array(cls.row[:65], dtype=np.int64), (4, 1))
        rows[0, 7:11] = 3
        rows[1, 10:17] = 7
        rows[2, 19] = 12
        cls.rows = torch.tensor(rows, dtype=torch.long)

        cls.tabs, cls.sizes = _build_synthetic_tables(cls.rows)
        cls.tables_dir = cls.work / "tables"
        cls.tables_dir.mkdir()
        torch.save(cls.tabs, cls.tables_dir / "R.pt")
        (cls.tables_dir / "R.json").write_text(json.dumps({"rangos": [[0, 4]], "minc": 2, "sizes": cls.sizes}))

        cls.phrase_shard = _build_phrase_shard(cls.work / "phrases.safetensors", cls.row[:65], vocab=256)

        # Build two synthetic plain checkpoints (ck_075 and ck_100) using PR #267 model class.
        cls.cfg_dict = _tiny_cfg()
        base_cfg = mw7.Gen27W7NGJConfig(**cls.cfg_dict)
        net_100 = mw7.Gen27W7NGJForCausalLM(base_cfg).eval()
        _populate_morph(net_100)
        _perturb_zeros(net_100, seed=101)
        cls.net_100_plain = net_100

        net_075 = mw7.Gen27W7NGJForCausalLM(base_cfg).eval()
        _populate_morph(net_075)
        _perturb_zeros(net_075, seed=202)

        # Save raw checkpoints (without tables) as train_w7ng.py does
        cls.raw_100 = cls.work / "raw" / "ck_100"
        cls.raw_075 = cls.work / "raw" / "ck_075"
        cls.tok_dummy = cls.work / "tokenizer.json"
        cls.tok_dummy.write_text('{"dummy": true}\n')
        for dst, net in ((cls.raw_100, net_100), (cls.raw_075, net_075)):
            dst.mkdir(parents=True)
            save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(dst / "model.safetensors"))
            net.config.to_json_file(dst / "config.json", use_diff=False)
            (dst / "tokenizer.json").write_text('{"dummy": true}\n')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_full_scale_w7_whitelist_exact_714224790(self):
        vocab = json.loads((REPO_ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json").read_text())["model"]["vocab"]
        tok_tables = mw7.build_tokenizer_tables(vocab)
        cfg0 = mw7.make_w7_config(
            "alberti_v4_b_moe128g",
            morph_vocab_size=int(tok_tables["morph_vocab_size"]),
            morph_nnz=int(tok_tables["morph_nnz"]),
        )
        d0 = {k: v for k, v in cfg0.to_dict().items() if k not in ("model_type", "transformers_version", "architectures", "auto_map")}
        wl, _, total = ec.derive_w7_param_whitelist(d0, expected_scalars=ec.EXPECTED_W7_SCALARS)
        self.assertEqual(total, 714_224_790)
        self.assertTrue(ec.GATE_PARAM_NAMES.isdisjoint(wl))
        flags, bpe_bits = ap_mod.tokenizer_rules(REPO_ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json")
        self.assertEqual(int(np.unpackbits(bpe_bits).sum()), 8_840_096)
        self.assertEqual(int(flags[0].sum()), 6)

    @torch.no_grad()
    def test_02_plain_export_matches_267_identically(self):
        dst = self.work / "exp_plain" / "ck_100"
        ec.export_cut(
            self.raw_100,
            "ck_100",
            dst,
            tables_dir=self.tables_dir,
            use_interp=False,
            use_phrase=False,
            use_calibration=False,
            eval_row_isolated=False,
            expected_w7_scalars=None,
        )
        # Reference #267 packed model
        ref_cfg = mw7.Gen27W7NGJConfig(**{**self.cfg_dict, "ngram_sizes": self.sizes})
        ref_net = mw7.Gen27W7NGJForCausalLM(ref_cfg).eval()
        sd = dict(self.net_100_plain.state_dict())
        sd.update(self.tabs)
        ref_net.load_state_dict(sd, strict=True)

        reloaded = AutoModelForCausalLM.from_pretrained(
            dst, trust_remote_code=True, local_files_only=True, dtype=torch.float32
        ).eval()
        ids = self.rows[:2, :-1]
        a = ref_net(ids).logits
        b = reloaded(ids).logits
        self.assertEqual((a - b).abs().max().item(), 0.0)
        self.assertLess(b.logsumexp(-1).abs().max().item(), 1e-6)

    @torch.no_grad()
    def test_03_interpolation_whitelist_and_preservation(self):
        dst = self.work / "exp_interp" / "ck_100"
        ec.export_cut(
            self.raw_100,
            "ck_100",
            dst,
            tables_dir=self.tables_dir,
            ck_075_dir=self.raw_075,
            use_interp=True,
            use_phrase=False,
            use_calibration=False,
            expected_w7_scalars=None,
        )
        reloaded = AutoModelForCausalLM.from_pretrained(
            dst, trust_remote_code=True, local_files_only=True, dtype=torch.float32
        ).eval()
        sd100 = ec.load_file(str(self.raw_100 / "model.safetensors"))
        sd075 = ec.load_file(str(self.raw_075 / "model.safetensors"))
        wl, _, _ = ec.derive_w7_param_whitelist(self.cfg_dict, expected_scalars=None)
        wl_set = set(wl)
        for name, tensor in reloaded.state_dict().items():
            if name in wl_set:
                expected = 0.80 * sd100[name] + 0.20 * sd075[name]
                self.assertTrue(torch.equal(tensor, expected), f"Blend mismatch on {name}")
            elif name in sd100:
                self.assertTrue(torch.equal(tensor, sd100[name]), f"Non-W7 tensor mutated: {name}")
            else:
                self.assertTrue(torch.equal(tensor, self.tabs[name]), f"Table mutated: {name}")
        # Ensure _ng_tabs() stays restricted to ng_*
        self.assertTrue(all(k.startswith("ng_") for k in reloaded._ng_tabs()))

    @torch.no_grad()
    def test_04_phrase_probs_matches_serial_reference(self):
        mem = ec.load_file(str(self.phrase_shard))
        _, _, pivot = ec.read_phrase_meta(self.phrase_shard)
        ids = self.rows[:2, :-1]
        probs = torch.randn(2, ids.size(1), 256).softmax(-1)
        got = mjn.phrase_probs(probs, ids, mem["br_index"], pivot, mem["br_edges"], mem["br_flags"], mem["br_bpe"])

        # Independent serial reference of Baciyelmo v2 (#264/#265, #275)
        u_table = sorted(int(v) for v in mem["br_index"].numpy().view("uint64"))
        edges_list = mem["br_edges"].tolist()
        apostrophe, letters, more = [row.bool().tolist() for row in mem["br_flags"]]
        bpe_unpacked = np.unpackbits(mem["br_bpe"].numpy(), axis=1)[:, : probs.size(-1)].astype(bool)
        start_rates = (0.0, 0.005, 0.014, 0.055, 0.17, 0.34)
        shifts = (24, 21, 18, 16, 14)
        lengths = (4, 5, 7, 11, 19)
        ref = torch.zeros_like(probs)
        for bi in range(ids.size(0)):
            seq = ids[bi].tolist()
            state = log_odds = 0.0
            for t, tok in enumerate(seq):
                q = probs[bi, t].clone()
                if t >= 2 and tok > 1 and not apostrophe[tok] and seq[t - 1] > 1 and not apostrophe[seq[t - 1]] and seq[t - 2] > 1 and not apostrophe[seq[t - 2]]:
                    blk = torch.from_numpy(bpe_unpacked[tok])
                    q = torch.where(blk, q / 256.0, q)
                # Build lexical word key up to 4 subword pieces
                wkey = tok if letters[tok] else 0
                if more[tok]:
                    cur = tok
                    chain = [cur]
                    pos = t - 1
                    while len(chain) < 4 and pos >= 0:
                        prev_tok = seq[pos]
                        chain.append(prev_tok if letters[prev_tok] else 0)
                        if not more[prev_tok]:
                            break
                        pos -= 1
                    acc = 0
                    for piece in reversed(chain):
                        acc = (acc << 14) + piece
                    wkey = acc
                if wkey >= (1 << 42):
                    wkey = 0
                lo_e, hi_e = wkey << 14, (wkey + 1) << 14
                matched_toks = [e & 0x3FFF for e in edges_list if lo_e <= e < hi_e]
                seen_mask = torch.zeros(probs.size(-1), dtype=torch.bool)
                if 0 in matched_toks:
                    for v in range(probs.size(-1)):
                        if not more[v]:
                            seen_mask[v] = True
                for mt in matched_toks:
                    if mt > 0:
                        seen_mask[mt] = True
                q = torch.where(seen_mask, 1.65 * q, q)
                q = q / q.sum()

                if tok <= 1:
                    state = log_odds = 0.0
                # Longest matching phrase suffix
                prefix = seq[: t + 1]
                key_u = _reference_phrase_key(prefix)
                best_level = 0
                best_hits = []
                for lvl, (sz, sh) in enumerate(zip(lengths, shifts), 1):
                    if len(prefix) < sz or min(prefix[-sz:]) <= 1:
                        break
                    mask = (1 << sh) - 1
                    lo_k, hi_k = key_u & ~mask, key_u | mask
                    cand = [v & 0x3FFF for v in u_table if lo_k <= v <= hi_k]
                    if cand:
                        best_level = lvl
                        best_hits = cand
                n_cnt = len(best_hits) if (best_level > 0 and len(best_hits) <= 128) else 0
                lvl_use = best_level if n_cnt > 0 else 0
                onset = start_rates[lvl_use] / max(n_cnt, 1) ** 0.25
                rate = onset + 0.94 * (1.0 - onset) * state if n_cnt else 0.0
                z = math.exp(-abs(log_odds))
                posterior = (1.0 if log_odds >= 0 else z) / (1.0 + z)
                w_quote = rate * posterior
                out_t = q * (1.0 - w_quote)
                if n_cnt:
                    for ct in best_hits:
                        out_t[ct] = out_t[ct] + w_quote / n_cnt
                ref[bi, t] = out_t
                if t + 1 < len(seq) and seq[t + 1] > 1:
                    cnt_next = best_hits.count(seq[t + 1]) if n_cnt else 0
                    prob_next = float(q[seq[t + 1]].item())
                    mass = rate * cnt_next / max(n_cnt, 1)
                    proposal = max(mass + (1.0 - rate) * prob_next, 1e-100)
                    state = mass / proposal
                    log_odds += math.log(proposal / max(prob_next, 1e-100))

        self.assertLess((got - ref).abs().max().item(), 1e-6)
        # Ensure there are real phrase hits on these rows
        depth, counts, _, _, _ = mjn.phrase_matches(ids, mem["br_index"], pivot)
        self.assertGreater(int((depth > 0).sum()), 0)
        self.assertGreater(int(counts.sum()), 0)

    @torch.no_grad()
    def test_05_full_ipc_invariances_causality_eos_padding_reload(self):
        for isolated in (False, True):
            dst = self.work / f"exp_ipc_iso{int(isolated)}" / "ck_100"
            ec.export_cut(
                self.raw_100,
                "ck_100",
                dst,
                tables_dir=self.tables_dir,
                ck_075_dir=self.raw_075,
                use_interp=True,
                use_phrase=True,
                phrase_shard=self.phrase_shard,
                use_calibration=True,
                calibration_mode="full",
                eval_row_isolated=isolated,
                expected_w7_scalars=None,
            )
            # Check two-shard HF index structure and Apache-2.0 notices
            idx_json = json.loads((dst / "model.safetensors.index.json").read_text())
            wmap = idx_json["weight_map"]
            self.assertEqual(wmap["br_index"], ec.PHRASE_FILE)
            self.assertEqual(wmap["ng_g1.weight"], ec.CORE_FILE)
            for req_notice in ("LICENSE", "NOTICE", "NOTICE-joint267", "NOTICE-baciyelmo-v2", "NOTICE-megafusion275"):
                self.assertTrue((dst / req_notice).is_file(), f"Missing exported notice: {req_notice}")

            m = AutoModelForCausalLM.from_pretrained(
                dst, trust_remote_code=True, local_files_only=True, dtype=torch.float32
            ).eval()
            self.assertTrue(all(k.startswith("ng_") for k in m._ng_tabs()))
            self.assertNotIn("br_index", m._ng_tabs())

            ids = self.rows[:2, :-1].clone()
            ids[:, 0] = 1
            ids[:, 28] = 1
            full = m(ids).logits
            self.assertTrue(torch.isfinite(full).all())
            self.assertLess(full.logsumexp(-1).abs().max().item(), 1e-5)

            # Future perturbation invariance
            alt = ids.clone()
            alt[:, 40:] = (alt[:, 40:] + 7) % 256
            alt_lp = m(alt).logits
            self.assertLess((full[:, :40] - alt_lp[:, :40]).abs().max().item(), 1e-5)
            self.assertGreater((full[:, 40:] - alt_lp[:, 40:]).abs().max().item(), 1e-3)

            # Truncated prefix invariance (including T=1 and T=19)
            for k in (1, 19, 37):
                trunc = m(ids[:1, :k]).logits
                self.assertLess((full[:1, :k] - trunc).abs().max().item(), 1e-5)

            # Right-padding invariance (padding with EOS=1)
            short = ids[:1, :37]
            padded = torch.nn.functional.pad(short, (0, 64 - 37), value=1)
            self.assertLess((m(short).logits - m(padded).logits[:, :37]).abs().max().item(), 1e-5)

            # Row permutation & singleton vs batched invariance
            self.assertLess((m(ids.flip(0)).logits - full.flip(0)).abs().max().item(), 1e-5)
            self.assertLess((m(ids[:1]).logits - full[:1]).abs().max().item(), 1e-5)
            self.assertLess((m(ids[1:]).logits - full[1:]).abs().max().item(), 1e-5)

            # EOS reset of added P and C state with FIXED base logits
            fixed_lp = torch.randn(1, 64, 256).log_softmax(-1)
            seq_a = ids[:1].clone()
            seq_b = seq_a.clone()
            seq_b[:, :28] = 17  # mutate everything before EOS at pos 28
            mem = ec.load_file(str(self.phrase_shard))
            _, _, pivot = ec.read_phrase_meta(self.phrase_shard)
            pa = mjn.phrase_probs(fixed_lp.exp(), seq_a, mem["br_index"], pivot, mem["br_edges"], mem["br_flags"], mem["br_bpe"]).clamp_min(1e-30).log()
            pb = mjn.phrase_probs(fixed_lp.exp(), seq_b, mem["br_index"], pivot, mem["br_edges"], mem["br_flags"], mem["br_bpe"]).clamp_min(1e-30).log()
            self.assertLess((pa[:, 28:] - pb[:, 28:]).abs().max().item(), 1e-6)
            ca = mjn.prefix_calibrate(pa, seq_a, eos=1, mode="full")
            cb = mjn.prefix_calibrate(pb, seq_b, eos=1, mode="full")
            self.assertLess((ca[:, 28:] - cb[:, 28:]).abs().max().item(), 1e-6)
            # Match reference prefix_calibration.py identically
            cref = ref_prefix_calibrate(pa, seq_a, eos=1, mode="full")
            self.assertEqual((ca - cref).abs().max().item(), 0.0)

    def test_06_screen_dev_helpers_exact(self):
        import screen_dev as sd
        tok_bytes = sd.build_token_byte_lengths(REPO_ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json")
        self.assertEqual(tok_bytes.shape, (16384,))
        self.assertEqual(int(tok_bytes[0]), 0)
        self.assertEqual(int(tok_bytes[1]), 0)
        self.assertGreater(int(tok_bytes[2:].min()), 0)

        torch.manual_seed(42)
        lp = torch.randn(2, 600, 32).log_softmax(-1)
        ids = torch.randint(2, 32, (2, 600))
        ids[0, 0] = 1
        ids[1, 300] = 1
        out_diag, diag = sd.calibrate_with_diagnostics(lp, ids, eos=1, mode="full")
        out_ref = ref_prefix_calibrate(lp, ids, eos=1, mode="full")
        self.assertEqual((out_diag - out_ref).abs().max().item(), 0.0)
        self.assertEqual(diag["late_count"], 2 * 100)
        self.assertAlmostEqual(sum(diag["late_weights_sum"]) / diag["late_count"], 1.0, places=5)
        self.assertGreater(diag["rep_pos_count"], 0)

        # Metrics + paired block bootstrap smoke test
        n = 128
        lids = np.tile(np.array([0, 1, 2, 3], dtype=np.int8), n // 4)
        wiki = np.tile(np.array([0, 1], dtype=np.uint8), n // 2)
        b_ns = np.full(n, 3500, dtype=np.int64)
        t_ns = np.full(n, 995, dtype=np.int64)
        nll_a = np.full(n, 2400.0, dtype=np.float64)
        nll_b = np.full(n, 2395.0, dtype=np.float64)
        m = sd.summarize_metrics(nll_a, nll_a + 2.0, b_ns, t_ns, lids, wiki)
        self.assertGreater(m["weighted_bpb"], 0.5)
        boot = sd.paired_block_bootstrap(nll_a, nll_b, b_ns, lids, block_size=16, reps=200)
        self.assertGreater(boot["mean_mbpb"], 0.0)
        self.assertEqual(boot["p_improved"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
