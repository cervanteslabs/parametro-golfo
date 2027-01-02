"""Exercise both Hub load paths on real CPU safetensors with tiny tensors."""
import hashlib
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file
from assemble import HERE, portable


class Tiny(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("corpus", None, persistent=False)
        self.register_buffer("ng_ck3", torch.zeros(1, dtype=torch.long))
        self.ng_g1 = torch.nn.Linear(1, 1, bias=False)
        for i in range(462):
            self.register_buffer(f"independent{i}", torch.ones(1))

    @classmethod
    def from_pretrained(cls, folder, output_loading_info=False):
        net = cls(SimpleNamespace(_name_or_path=folder))
        net.eval()
        return (net, {}) if output_loading_info else net

    @classmethod
    def register_for_auto_class(cls, name):
        pass

    def forward(self, input_ids):
        self._admissible = 1
        x = self.ng_g1.weight[0, 0].detach()
        return SimpleNamespace(logits=torch.stack((x, -x)).log_softmax(-1))


class PortableTests(unittest.TestCase):
    def test_strict_loading_and_shared_tables(self):
        def require(path, digest):
            self.assertEqual(digest, "acf320c2051a7d91aee12f57ab4271afd3fc4e73b93a9a28c13ccc9aa81dd546")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), fingerprint)

        scope = dict(torch=torch, math=math, Gen27W7NGJForCausalLM=Tiny, require=require,
                     CausalLMOutput=SimpleNamespace)
        src = portable("", (HERE / "snapshot.py").read_text(encoding="utf-8"))
        exec(src, scope)
        model_class = scope["SnapshotBlend"]
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "previous.safetensors"
            data = Tiny(None).state_dict()
            data["ng_g1.weight"].fill_(0.75)
            data["ng_ck3"].fill_(42)
            save_file(data, file)
            fingerprint = hashlib.sha256(file.read_bytes()).hexdigest()
            for with_info in (True, False):
                obj = model_class.from_pretrained(root, output_loading_info=with_info)
                model = obj[0] if with_info else obj
                self.assertEqual(model.previous.ng_g1.weight.item(), 0.75)
                self.assertFalse(model.previous.training)
                prediction = model(input_ids=None).logits.exp()
                current = Tiny.forward(model, None).logits.exp()
                previous = Tiny.forward(model.previous, None).logits.exp()
                torch.testing.assert_close(prediction, 0.9 * current + 0.1 * previous)
                self.assertIs(model.ng_ck3, model.previous.ng_ck3)
                self.assertEqual(model.ng_ck3.item(), 0)
            del data["ng_g1.weight"]
            save_file(data, file)
            fingerprint = hashlib.sha256(file.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                model_class.from_pretrained(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
