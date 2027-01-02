#!/usr/bin/env python3
"""Exercise the pinned SnapshotBlend wrapper on two tiny distributions, offline."""
import argparse
import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import verify_blend as audit


class LogValues(tuple):
    """Minimal CPU vector for the wrapper's scalar arithmetic."""
    def __add__(self, value):
        return LogValues(x + value for x in self)

    def __sub__(self, value):
        return self + (-value)

    def logsumexp(self, axis, keepdim):
        if axis != -1 or not keepdim:
            raise ValueError("Unexpected normalization")
        return math.log(sum(map(math.exp, self)))


def logaddexp(a, b):
    return LogValues(math.log(math.exp(x) + math.exp(y)) for x, y in zip(a, b, strict=True))


class ToyModel:
    def __init__(self, config):
        self._buffers = {name: object() for name in
                         ("corpus", "invalid_bpe", "position", "offset", "ng_ck3", "other")}
        self._admissible = object()
        self._non_persistent_buffers_set = set()

    def forward(self, input_ids):
        return SimpleNamespace(logits=LogValues(map(math.log, self.probs)))

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class BlendTests(unittest.TestCase):
    kit = None

    @classmethod
    def setUpClass(cls):
        if cls.kit is None:
            raise unittest.SkipTest("Run test_blend.py --kit KIT")
        audit.verify_kit(cls.kit)
        cls.assets = cls.kit / "assets" / "ck_100"

    def test_blend_forward_and_shared_buffers(self):
        # Execute only the hash-verified wrapper class, with two toy networks.
        source = (self.assets / "modeling_w7ngj.py").read_text(encoding="utf-8")
        wrapper, = [node for node in ast.parse(source).body
                    if isinstance(node, ast.ClassDef) and node.name == "SnapshotBlend"]
        namespace = dict(Gen27W7NGJForCausalLM=ToyModel, CausalLMOutput=SimpleNamespace,
                         torch=SimpleNamespace(logaddexp=logaddexp), math=math)
        exec(compile(ast.Module([wrapper], type_ignores=[]), "<wrapper>", "exec"), namespace)
        model = namespace["SnapshotBlend"](None)
        model.probs = [.8, .15, .05]
        model.previous.probs = [.05, .25, .7]
        self.assertEqual(set(model.previous._buffers), {"other"})
        for _ in range(2):
            output = model.forward(input_ids=[1, 2])
            probs = list(map(math.exp, output.logits))
            self.assertAlmostEqual(sum(probs), 1)
            for value, expected in zip(probs, [.725, .16, .115], strict=True):
                self.assertAlmostEqual(value, expected)
            self.assertIs(model._admissible, model.previous._admissible)
            for key in ("corpus", "offset", "position", "invalid_bpe", "ng_ck3"):
                self.assertIs(model._buffers[key], model.previous._buffers[key])
                self.assertIn(key, model.previous._non_persistent_buffers_set)
            self.assertIsNot(model._buffers["other"], model.previous._buffers["other"])

    def test_missing_gate_and_duplicate_counts_rejected(self):
        index = audit.read(self.assets / "model.safetensors.index.json")
        weights = index["weight_map"]
        del weights["previous.ng_g1.weight"]
        with self.assertRaises(ValueError):
            audit.verify_index(index)
        weights["previous.ng_ck3"] = audit.PREVIOUS
        with self.assertRaises(ValueError):
            audit.verify_index(index)

    def test_wrong_digest_rejected(self):
        with self.assertRaises(ValueError):
            audit.check(self.kit / "checks.json", audit.RAW)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    BlendTests.kit = parser.parse_args().kit
    unittest.main(argv=[sys.argv[0]], verbosity=2)
