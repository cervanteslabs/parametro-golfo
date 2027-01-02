"""ByteLevel BPE merge conflicts with prefix-only observed exceptions (#283)."""
import torch


def penalize(lp: torch.Tensor, ids: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    bits = torch.arange(8, device=lp.device, dtype=torch.uint8)
    data = packed[ids.to(packed.device)].to(lp.device)
    bad = ((data.unsqueeze(-1) >> bits) & 1).flatten(-2)[..., :lp.size(-1)]
    scores = lp - 7.0 * bad
    return scores - scores.logsumexp(-1, keepdim=True)


# BUILD
import json
from pathlib import Path

import numpy as np


def conflicts(path: Path) -> np.ndarray:
    t = json.loads(Path(path).read_text())
    m = t["model"]
    assert t["pre_tokenizer"]["type"] == "ByteLevel" and m["type"] == "BPE"
    v = m["vocab"]
    left, right = [[] for _ in v], [[] for _ in v]
    for r, (a, b) in enumerate(m["merges"]):
        left[v[a]].append((r, v[a + b]))
        right[v[b]].append((r, v[a + b]))

    def descendants(edges, token, rank):
        yield token
        for newer, merged in edges[token]:
            if newer > rank:
                yield from descendants(edges, merged, newer)

    bad = np.zeros((len(v), len(v)), dtype=bool)
    for r, (a, b) in enumerate(m["merges"]):
        x = list(descendants(right, v[a], r))
        y = list(descendants(left, v[b], r))
        bad[np.ix_(x, y)] = True
    return bad


def clear_observed(invalid: np.ndarray, rows: torch.Tensor) -> torch.Tensor:
    bad = invalid.copy()
    for chunk in rows.split(4000):
        x = chunk.cpu().numpy()
        a, b = x[:, :-1], x[:, 1:]
        valid = (a > 1) & (b > 1)
        bad[a[valid], b[valid]] = False
    return torch.from_numpy(np.packbits(bad, axis=1, bitorder="little"))
