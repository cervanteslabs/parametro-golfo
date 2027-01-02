"""Test unitario en CPU (<100 MB RAM) para Memoria Exacta Enriquecida v2 (CSR Exact-64 + Sparse-PoE)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
V5_DIR = ROOT / "investigacion" / "v5"
if str(V5_DIR) not in sys.path:
    sys.path.insert(0, str(V5_DIR))

from memoria_v2 import build_csr_exact64_tables, inject_memv2_into_modeling_file
from modeling_v5 import GolfoTitanV5ForCausalLM, build_tokenizer_tables_v5, make_v5_config


class TestMemoriaV2(unittest.TestCase):
    def test_csr_exact64_build_wrapper_causality_and_normalization(self):
        tok_p = ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
        vocab = json.loads(tok_p.read_text(encoding="utf-8"))["model"]["vocab"]
        tables = build_tokenizer_tables_v5(vocab)

        # Synthetic 120 rows with repeated patterns + <eos> boundaries
        rng = np.random.default_rng(42)
        rows = rng.integers(2, 500, size=(120, 40), dtype=np.uint16)
        rows[:, 0] = 1
        rows[:, 20] = 1
        # Plant deterministic 4-gram and 6-gram repeats
        rows[:60, 5:12] = np.array([10, 20, 30, 40, 50, 60, 70], dtype=np.uint16)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            t_dir = td_p / "tables"
            orders = (2, 3, 4, 6)
            info = build_csr_exact64_tables(rows, np.arange(100), t_dir, orders=orders, minc=2)
            self.assertGreater(info["entries"]["3"]["n_ctx"], 0)
            self.assertGreater(info["entries"]["6"]["n_ctx"], 0)

            mod_dst = td_p / "modeling_v5_memv2.py"
            cfg_cls_name, mdl_cls_name, _ = inject_memv2_into_modeling_file(V5_DIR / "modeling_v5.py", mod_dst)
            spec = importlib.util.spec_from_file_location("modeling_v5_memv2_test", mod_dst)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            base_cfg = make_v5_config(
                "v5_tiny",
                morph_vocab_size=int(tables["morph_vocab_size"]),
                morph_nnz=int(tables["morph_nnz"]),
                canon_vocab_size=int(tables["canon_vocab_size"]),
            )
            sizes = {str(o): [info["entries"][str(o)]["n_ctx"], info["entries"][str(o)]["n_par"]] for o in orders}
            cfg_dict = base_cfg.to_dict()
            cfg_dict.pop("model_type", None)
            mem_cfg = getattr(mod, cfg_cls_name)(
                mv2_orders=list(orders),
                mv2_sizes=sizes,
                mv2_mix_dim=12,
                **cfg_dict,
            )
            torch.manual_seed(7)
            net = getattr(mod, mdl_cls_name)(mem_cfg).eval()
            net.load_tokenizer_tables(tables)
            net.mv2_rare_mask.copy_(torch.from_numpy(np.load(t_dir / "rare_mask.npy")))
            for o in orders:
                getattr(net, f"mv2_ck{o}").copy_(torch.from_numpy(np.load(t_dir / f"ck_{o}.npy")))
                getattr(net, f"mv2_cb{o}").copy_(torch.from_numpy(np.load(t_dir / f"cb_{o}.npy")))
                getattr(net, f"mv2_cs{o}").copy_(torch.from_numpy(np.load(t_dir / f"cs_{o}.npy")))
                getattr(net, f"mv2_coff{o}").copy_(torch.from_numpy(np.load(t_dir / f"coff_{o}.npy")))
                getattr(net, f"mv2_ptok{o}").copy_(torch.from_numpy(np.load(t_dir / f"ptok_{o}.npy")))
                getattr(net, f"mv2_pa{o}").copy_(torch.from_numpy(np.load(t_dir / f"pa_{o}.npy")))

            x = torch.from_numpy(rows[100:102, :32].astype(np.int64))
            x[0, 5:12] = torch.tensor([10, 20, 30, 40, 50, 60, 70])
            with torch.no_grad():
                ob = net(x).logits
                o0 = net(x[:1]).logits
                x_fut = x[:1].clone()
                x_fut[:, 16:] = torch.randint(2, 500, (1, 16))
                ofut = net(x_fut).logits
                x_doc = x[:1].clone()
                x_doc[:, 1:20] = torch.randint(2, 500, (1, 19))
                odoc = net(x_doc).logits

            self.assertEqual((o0[:, :16] - ofut[:, :16]).abs().max().item(), 0.0)
            self.assertLess((ob[:1] - o0).abs().max().item(), 1e-5)
            self.assertLess((o0[:, 20:] - odoc[:, 20:]).abs().max().item(), 1e-5)
            self.assertLess(ob.logsumexp(dim=-1).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
