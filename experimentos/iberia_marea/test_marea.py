"""Causality, agreement and packaging tests, independent of the public exam."""
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from modeling_marea import (
    IberiaMareaConfig, IberiaMareaForCausalLM, lookup_memory, previous_observations,
    build_tokenizer_tables, apply_spline_kan7,
)
from optim_w7 import NorMuonW7Optim
from package import read_index, pack
from test_integrity_w7 import _make_synthetic_vocab
from train import save_snapshot, load_snapshot, save_hf_checkpoint_w7, memory_batch


def small_model(rows=0, memory=None):
    torch.manual_seed(130)
    t = build_tokenizer_tables(_make_synthetic_vocab(256))
    sizes = {k: v.numel() for k, v in (memory or {}).items()}
    cfg = IberiaMareaConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=4, attn_dim=64, head_dim=16,
        num_kv_heads=2, moe_experts=8, moe_topk=6, moe_expert_dim=32, moe_shared_dim=64,
        readout_layers=(1, 2), backout_layer=2, value_embeds=2, lex_buckets=512,
        lex_dim=16, lex_ple_rank=16, engram_layers=(1, 2), engram_buckets=512,
        engram_dim=8, morph_dim=16, morph_vocab_size=t["morph_vocab_size"],
        morph_nnz=t["morph_nnz"], mos_rank=16, delta_dim=32, pointer_dim=32,
        max_position_embeddings=128, marea=True, memory_rows=rows,
        memory_groups=sizes.get("memory.keys", 0), memory_values=sizes.get("memory.values", 0),
    )
    net = IberiaMareaForCausalLM(cfg)
    net.load_tokenizer_tables(t)
    with torch.no_grad():
        for key, tensor in (memory or {}).items():
            net.get_buffer(key).copy_(tensor)
        for p in (net.memory.out.weight, net.router_out.weight, net.rosa_scale,
                  net.rosa_mid_scale, net.delta_readout.o_proj.weight):
            p.normal_(0, .09)
        net.memory.out.bias.fill_(0.)
    return net


def raw_rows():
    r = np.random.default_rng(430)
    x = r.integers(2, 256, (12, 1001), dtype=np.uint16)
    # Force >128 earlier occurrences, repeated suffixes and different endings.
    for i in range(len(x)):
        for start in range(0, 960, 24):
            x[i, start+1:start+14] = np.arange(11, 24)
            x[i, start+14] = 45 + (i + start//24) % 4
        x[i, 143:146] = 1
        x[i, 802] = 1
    return x


def build(binary, src, dest, n, mode):
    subprocess.run([str(binary), str(src), str(n), str(dest), mode],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class BasicTests(unittest.TestCase):
    def test_past_evidence(self):
        ids = torch.tensor([[2,3,4,5,1,7,8]])
        n = torch.full((1,7,6), 5.)
        a = n-4
        obs_lp = torch.full_like(ids, -4.)
        base = previous_observations(ids, a, n, obs_lp)
        a[:,2:] = 5
        obs_lp[:,2:] = -10
        after = previous_observations(ids, a, n, obs_lp)
        torch.testing.assert_close(base[:,:3], after[:,:3], rtol=0, atol=0)
        self.assertTrue(torch.equal(base[:,4], torch.zeros_like(base[:,4])))
        self.assertTrue((base[:,3] != after[:,3]).any())

    def test_wrap(self):
        table = np.arange(3*20, dtype=np.uint8).reshape(3, 1, 20)
        self.assertEqual(memory_batch(table, 2, 7)[:,0,0].tolist(), [40,0,20,40,0])
        repeat = table[:2]+100
        self.assertEqual(memory_batch(table, 1, 3, repeat)[:,0,0].tolist(), [20,40])
        self.assertEqual(memory_batch(table, 2, 5, repeat)[:,0,0].tolist(), [40,100,120])
        self.assertEqual(memory_batch(table, 3, 5, repeat)[:,0,0].tolist(), [100,120])
        with self.assertRaises(IndexError):
            memory_batch(table, 2, 6, repeat)

    def test_tiles(self):
        net = small_model().eval()
        layer = net.layers[0]
        x = torch.randn(44, 64)
        with torch.no_grad():
            ix = torch.randn(44, 8).topk(6).indices
            ix[0] = 0  # also stress non-uniform group sizes
            flat = ix.flatten()
            ans = layer._eval_tiles(x, flat, torch.bincount(flat, minlength=8))
            z = torch.einsum("nd,nkhd->nkh", x, layer.w_up[ix])
            z = apply_spline_kan7(z, layer.moe_spline_coeff)
            ref = torch.einsum("nkh,nkdh->nkd", z, layer.w_down[ix])
            torch.testing.assert_close(ans.view_as(ref), ref, atol=2e-6, rtol=2e-5)

    def test_restore_dropout_and_optimizer(self):
        model = small_model()
        opt = NorMuonW7Optim(model, batch=2, use_ademamix=True, expert_ns_iters=5)
        ema = {k: v.clone() for k,v in model.state_dict().items()}
        x = torch.randint(2, 256, (2, 25))
        stats = torch.ones(2, 24, 20, dtype=torch.uint8)
        stats[...,19] = 0
        stats[...,12:18] = 0

        def update(i):
            model.zero_grad(set_to_none=True)
            loss, _, loads = model.objective(x[:,:-1], x[:,1:], memory_stats=stats,
                                            use_grouped_mm=False, lex_drop=.12, routed_drop=.03)
            loss.backward()
            opt.step(i, 3)
            model.apply_router_bias_update(loads, .005)
            self.assertTrue(torch.isfinite(loss))
            return loss.detach().clone(), torch.rand(3), random.random(), np.random.rand()

        with tempfile.TemporaryDirectory() as d:
            update(0)
            p = Path(d) / "resume.pt"
            save_snapshot(p, 1, 4.5, model, ema, opt)
            first = update(1)
            final = {k:v.clone() for k,v in model.state_dict().items()}
            self.assertEqual((1,4.5), load_snapshot(p,model,ema,opt,"cpu"))
            again = update(1)
            torch.testing.assert_close(first, again, atol=0,rtol=0)
            torch.testing.assert_close(final, model.state_dict(), atol=0,rtol=0)


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        if os.environ.get("MAREA_BUILDER"):
            cls.binary = Path(os.environ["MAREA_BUILDER"]).resolve()
        elif shutil.which("g++"):
            cls.binary = cls.folder / ("marea.exe" if os.name == "nt" else "marea")
            subprocess.run(["g++", "-std=c++17", "-O2", str(HERE/"marea.cpp"), "-o", str(cls.binary)], check=True)
        else:
            raise RuntimeError("Compile marea.cpp and set MAREA_BUILDER to its executable")
        cls.rows = raw_rows()
        cls.src = cls.folder / "tokens.u16"
        cls.rows.tofile(cls.src)
        build(cls.binary, cls.src, cls.folder/"eleven", 11, "both")
        build(cls.binary, cls.src, cls.folder/"twelve", 12, "both")
        cls.meta, cls.dict = read_index(cls.folder/"eleven", 11)
        cls.stats = torch.from_numpy(np.fromfile(cls.folder/"twelve"/"train.bin", np.uint8).reshape(12,1000,20))
        cls.net = small_model(11, cls.dict).eval()
        cls.row = torch.from_numpy(cls.rows[-1].astype(np.int64))

    @classmethod
    def tearDownClass(cls):
        del cls.net, cls.dict
        cls.tmp.cleanup()

    def test_chronological_prefix(self):
        shorter = np.fromfile(self.folder/"eleven"/"train.bin", np.uint8).reshape(11,1000,20)
        self.assertFalse(shorter[0].any())
        np.testing.assert_array_equal(shorter, self.stats[:-1].numpy())
        self.assertEqual(self.stats[-1, 13, 0].item(), 128)
        # Direct, un-hashed reference on the 128 most recent matching triples.
        positions = [(i,j) for i in range(11) for j in range(2,1000)
                     if np.array_equal(self.rows[i,j-2:j+1], self.rows[-1,11:14])][-128:]
        words = [self.rows[i,j+1] for i,j in positions]
        # A few earlier occurrences include a document boundary inside
        # the 12-token suffix. Those can match three tokens but never twelve.
        n12 = sum(int(j >= 11 and np.array_equal(self.rows[i,j-11:j+1], self.rows[-1,2:14]))
                  for i, j in positions)
        self.assertGreater(n12, 0)
        self.assertLess(n12, 128)
        self.assertEqual(self.stats[-1, 13, 5].item(), n12)
        self.assertEqual(self.stats[-1,13,6], words.count(words[-1]))
        self.assertEqual(self.stats[-1,13,12], words.count(self.rows[-1,14]))
        self.assertEqual(self.stats[-1,13,18], words[-1])

    def test_replay_excludes_entire_query_block(self):
        # Compare with rebuilding independent dictionaries from scratch on
        # the concatenation of the earlier and later first-pass blocks.
        nrows = len(self.rows)
        limit = nrows-2
        block = 3
        path = self.folder/"repeat"
        subprocess.run([str(self.binary), str(self.src), str(nrows), str(path),
                        "repeat", str(limit), str(block)], check=True, capture_output=True)
        stored = np.fromfile(path/"repeat.bin", np.uint8).reshape(limit,1000,20)
        self.assertTrue(stored[:,13,0].min() == 128)
        for i in range(0,limit,block):
            unseen = np.concatenate((self.rows[:i], self.rows[i+block:]))
            other = path/f"minus-{i}"
            src = path/f"minus-{i}.u16"
            unseen.tofile(src)
            build(self.binary, src, other, len(unseen), "index")
            _, idx = read_index(other, len(unseen))
            query = torch.tensor(self.rows[i:min(i+block,limit)].astype("int64"))
            n,support,best,votes,mask = lookup_memory(
                query[:,:-1],idx["memory.keys"],idx["memory.ends"],idx["memory.values"])
            hits = (mask & votes[:,:,None,:].eq(query[:,1:,None,None])).sum(-1)
            reference = torch.cat((n, support, hits, (best%256)[...,None], (best//256)[...,None]),-1)
            np.testing.assert_array_equal(reference.byte().numpy(), stored[i:i+block])

    def test_lookup_matches_cpp(self):
        mem = self.net.memory
        n, support, proposed, votes, mask = lookup_memory(self.row[:-1][None], mem.keys, mem.ends, mem.values)
        hits = (mask & (votes[...,None,:] == self.row[1:,None,None])).sum(-1)
        packed = torch.cat((n, support, hits, (proposed % 256)[...,None], (proposed // 256)[...,None]),-1)
        torch.testing.assert_close(packed[0].byte(), self.stats[-1], rtol=0, atol=0)
        self.assertFalse(n[0,143:148].any())

    @torch.no_grad()
    def test_causality_and_nll(self):
        x = self.row[:65].clone()
        x[23] = 1
        x = x[None]
        raw = self.row[:65][None]
        logits = self.net(raw[:,:64]).logits
        y = raw[:,1:]
        actual = -logits.gather(-1,y[...,None]).squeeze(-1)
        for table in (self.stats[-1:, :64], None):
            _, losses, _ = self.net.objective(raw[:,:64], y, memory_stats=table, use_grouped_mm=False)
            torch.testing.assert_close(losses, actual, rtol=0, atol=5e-6)
        self.assertLess(float(logits.logsumexp(-1).abs().max()), 2e-6)
        self.assertGreater(float((logits-self.net(raw[:,:64],neural_only=True).logits).abs().max()), .05)
        p = self.net(x).logits
        z = x.clone()
        z[:,38:] = 9
        torch.testing.assert_close(p[:,:38], self.net(z).logits[:,:38], rtol=0, atol=1e-5)
        torch.testing.assert_close(p[:,:38], self.net(x[:,:38]).logits, rtol=0, atol=1e-5)
        z = x.clone()
        z[:,:23] = 90
        torch.testing.assert_close(p[:,23:], self.net(z).logits[:,23:], rtol=0, atol=1e-5)
        torch.testing.assert_close(p, self.net(torch.cat((x,z))).logits[:1], rtol=0, atol=1e-5)
        # Degenerate lengths and no previous corpus match.
        self.assertTrue(self.net(torch.tensor([[1]])).logits.isfinite().all())

    def test_loss_gradients(self):
        m = small_model().train()
        x = self.row[:65][None]
        loss, _, _ = m.objective(x[:,:-1],x[:,1:],memory_stats=self.stats[-1:,:64],use_grouped_mm=False)
        loss.backward()
        for p in (m.memory.out.weight,m.memory.gate.weight,m.layers[0].w_up,m.head.weight):
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(float(p.grad.norm()), 0.)

    @torch.no_grad()
    def test_pack_and_reload(self):
        export = small_model(11)
        tok = self.folder/"tokenizer.json"
        tok.write_text("{}", encoding="utf-8")
        src, dst = self.folder/"raw", self.folder/"ck_010"
        save_hf_checkpoint_w7(export,export.state_dict(),tok,src)
        with self.assertRaises(ValueError):
            pack(src,dst,self.folder/"twelve",11,verify_tokenizer=False)
        pack(src,dst,self.folder/"eleven",11,verify_tokenizer=False)
        clone = AutoModelForCausalLM.from_pretrained(dst,trust_remote_code=True,local_files_only=True).eval()
        x = self.row[:64][None]
        torch.testing.assert_close(self.net(x).logits,clone(x).logits,rtol=0,atol=5e-6)
        self.assertEqual(clone.memory.values.numel(),self.meta["stored"])
        # A stale cache with the right shapes and wrong content is rejected.
        bad = self.folder/"corrupt-copy"
        shutil.copytree(self.folder/"eleven", bad)
        shard = bad/"dictionary.safetensors"
        raw = bytearray(shard.read_bytes())
        raw[-1] ^= 1
        shard.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "differs from the index"):
            pack(src, self.folder/"bad-export", bad, 11, verify_tokenizer=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
