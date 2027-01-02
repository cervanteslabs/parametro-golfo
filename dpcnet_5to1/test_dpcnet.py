import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from configuration_dpcnet import DPCNetHybridConfig
from modeling_dpcnet import DPCNetHybridForCausalLM
from train import STAGES, exact_flops_per_token, unique_param_count


def _small_config():
    return DPCNetHybridConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        attn_layers=[1, 3],
        pkm_capacity=64,
        pkm_sketch_dim=32,
        max_position_embeddings=128,
        fast_tc=False,
    )


class DPCNetTests(unittest.TestCase):
    def test_param_count_and_flops_budget(self):
        cfg = DPCNetHybridConfig()
        model = DPCNetHybridForCausalLM(cfg)
        n_params = unique_param_count(model)
        self.assertEqual(n_params, 93_974_178)
        self.assertEqual(model.emb.weight.data_ptr(), model.lm_head.weight.data_ptr())
        _, fall_tok = exact_flops_per_token(cfg, n_params)
        self.assertLessEqual(fall_tok * STAGES["minigolfo"]["tokens"], STAGES["minigolfo"]["flops_max"])
        self.assertLessEqual(fall_tok * STAGES["golfo"]["tokens"], STAGES["golfo"]["flops_max"])

    def test_causality_streaming_and_padding_invariance(self):
        torch.manual_seed(7)
        model = DPCNetHybridForCausalLM(_small_config()).eval()
        ids = torch.randint(0, 256, (1, 37))
        alt = ids.clone()
        alt[:, 19:] = (alt[:, 19:] + 1) % 256
        with torch.no_grad():
            y1 = model(ids).logits
            y2 = model(alt).logits
            self.assertEqual((y1[:, :19] - y2[:, :19]).abs().max().item(), 0.0)
            self.assertGreater((y1[:, 19:] - y2[:, 19:]).abs().max().item(), 0.0)
            past = None
            steps = []
            for t in range(ids.size(1)):
                out = model(ids[:, t : t + 1], past_key_values=past, use_cache=True)
                steps.append(out.logits)
                past = out.past_key_values
            y_stream = torch.cat(steps, dim=1)
            self.assertLess((y1 - y_stream).abs().max().item(), 1e-4)

    def test_arbitrary_lengths(self):
        torch.manual_seed(11)
        model = DPCNetHybridForCausalLM(_small_config()).eval()
        with torch.no_grad():
            for length in (1, 17, 64, 100):
                ids = torch.randint(0, 256, (2, length))
                logits = model(ids).logits
                self.assertEqual(tuple(logits.shape), (2, length, 256))
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_hf_save_and_bf16_reload(self):
        torch.manual_seed(13)
        model = DPCNetHybridForCausalLM(_small_config()).eval()
        ids = torch.randint(0, 256, (1, 16))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ckpt"
            model.save_pretrained(out_dir)
            reloaded = AutoModelForCausalLM.from_pretrained(
                out_dir, trust_remote_code=True, dtype=torch.bfloat16
            ).eval()
            with torch.no_grad():
                logits = reloaded(ids).logits
            self.assertEqual(tuple(logits.shape), (1, 16, 256))
            self.assertTrue(torch.isfinite(logits.float()).all().item())


if __name__ == "__main__":
    unittest.main()
