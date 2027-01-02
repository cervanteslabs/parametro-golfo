import math
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE / "inference") not in sys.path:
    sys.path.insert(0, str(HERE / "inference"))

from prefix_calibration import prefix_calibrate


def serial(logits, ids):
    prior = torch.tensor([.50, .125, .125, .125, .125], dtype=torch.float64)
    logw = prior.log()
    seen = torch.zeros(logits.size(1), dtype=torch.float64)
    result = []
    for t, token in enumerate(ids.tolist()):
        if token == 1:
            logw, seen = prior.log(), seen.zero_()
        else:
            if t:
                logw += experts[:, token]
            seen[token] = 1.
        p = logits[t].double().log_softmax(-1)
        experts = torch.stack([p, .94*p, 1.06*p, p-.4*seen, p+.4*seen]).log_softmax(-1)
        result.append((logw.softmax(0) @ experts.exp()).log())
    return torch.stack(result)


class TestHead(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        torch.set_num_threads(1)
        self.x = torch.randint(2, 39, (2, 147))
        self.x[0, [0, 7, 8, 41, 63, 64, 130]] = 1
        self.x[1, [4, 17, 128, 146]] = 1
        self.lp = 1.4*torch.randn(2, self.x.shape[1], 39)

    def test_exact_definition(self):
        ref = torch.stack([serial(lp, x) for lp, x in zip(self.lp, self.x)])
        for c in (1, 7, 64, 147):
            y = prefix_calibrate(self.lp, self.x, chunk=c)
            self.assertLess(float((y - ref).abs().max()), 1e-5)
            self.assertLess(float(y.logsumexp(-1).abs().max()), 1e-6)

    def test_prefix_and_batch(self):
        for mode in ("temp", "repeat", "full"):
            y = prefix_calibrate(self.lp, self.x, mode=mode)
            for k in (1, 6, 8, 63, 64, 65, 101):
                z = prefix_calibrate(self.lp[:1, :k], self.x[:1, :k], mode=mode)
                self.assertLess(float((y[:1, :k] - z).abs().max()), 1e-5)
            z = prefix_calibrate(self.lp[:1, 64:], self.x[:1, 64:], mode=mode)
            self.assertLess(float((y[:1, 64:] - z).abs().max()), 1e-5)

    def test_sequence_regret(self):
        # A continuous run with no EOS in the scored targets.
        x = torch.randint(2, 39, (1, 147))
        y = prefix_calibrate(self.lp[:1], x)
        def ll(a):
            return a[:, :-1].gather(-1, x[:, 1:, None]).double().sum()
        self.assertGreaterEqual(float(ll(y) - ll(self.lp[:1].log_softmax(-1))),
                                -math.log(2) - 1e-4)


if __name__ == "__main__":
    unittest.main()
