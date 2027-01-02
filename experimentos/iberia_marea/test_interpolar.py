"""Independent arithmetic and safety tests for the two-cut EMA export."""
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

from interpolar import mix, sha


class MixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = tuple(Path(tmp.name) / f"{n}.safetensors" for n in ("last", "previous", "target"))
        self.shapes = {"weights": (2,), "gate": (1, 1)}
        for path, sign in zip(self.paths[:2], (1, -1)):
            data = {"weights": torch.tensor([5., -15.]) * sign,
                    "gate": torch.tensor([[10.]]) * sign,
                    "router_bias": torch.tensor([3.]) * sign,
                    "canon_table": torch.tensor([sign], dtype=torch.int64)}
            save_file(data, path)
        self.before = [sha(f) for f in self.paths[:2]]

    def test_mix_and_check(self):
        info = mix(*self.paths, self.shapes)
        self.assertEqual(self.before, [sha(f) for f in self.paths[:2]])
        self.assertEqual(info["flops"], 9)
        self.assertEqual(info["parameters"], 3)
        info2 = mix(*self.paths, self.shapes, verify=True)
        self.assertEqual(info, info2)
        data = load_file(self.paths[-1])
        self.assertEqual(data["weights"].tolist(), [3., -9.])
        self.assertEqual(data["gate"].item(), 6.)
        self.assertEqual(data["router_bias"].item(), 3.)
        self.assertEqual(data["canon_table"].item(), 1)
        with self.assertRaises(FileExistsError):
            mix(*self.paths, self.shapes)

    def test_reject_modified_buffer_or_parameter(self):
        mix(*self.paths, self.shapes)
        for key in ("weights", "router_bias"):
            data = load_file(self.paths[-1])
            data[key] = data[key] + 1
            changed = self.paths[-1].with_name("changed-" + key + ".safetensors")
            save_file(data, changed, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, key):
                mix(*self.paths[:2], changed, self.shapes, verify=True)

    def test_reject_missing_and_misshapen(self):
        for bad in ({"missing": (2,)}, {"weights": (3,)}):
            with self.assertRaises(ValueError):
                mix(*self.paths, bad)

    def test_reject_nonfinite(self):
        previous = self.paths[1]
        data = load_file(previous)
        data["weights"] = torch.tensor([0., torch.nan])
        other = previous.with_name("nan.safetensors")
        save_file(data, other)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            mix(self.paths[0], other, self.paths[2], self.shapes)


if __name__ == "__main__":
    unittest.main()
