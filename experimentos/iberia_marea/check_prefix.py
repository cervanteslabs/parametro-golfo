"""Verify the C++ chronological replay against the actual checkpoint lookups.

Read the first row not yet inserted into each dictionary. This checks integer
statistics, not a model score. Neither this test nor the builder uses the exam.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from modeling_marea import lookup_memory
from package import read_index
from train import sha256_file, TOKENS_SHA, STATS_SHA


def verify(tokens, stats, indices, rows):
    if not 0 < rows < len(tokens):
        raise ValueError("This check requires an uninserted row")
    meta, memory = read_index(indices / str(rows), rows)
    row = torch.tensor(tokens[rows].astype(np.int64))
    n, support, proposed, votes, mask = lookup_memory(
        row[None,:-1], memory["memory.keys"], memory["memory.ends"], memory["memory.values"])
    hits = (mask & (votes[...,None,:] == row[1:,None,None])).sum(-1)
    packed = torch.cat((n, support, hits, (proposed % 256)[...,None], (proposed // 256)[...,None]),-1)
    actual = packed[0].byte().numpy()
    np.testing.assert_array_equal(actual, stats[rows])
    return {"rows": rows, "groups": meta["groups"], "comparisons": int(actual.size),
            "coverage": (n[0]>0).sum(0).tolist(), "differences": 0}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", required=True, type=Path)
    p.add_argument("--stats", required=True, type=Path)
    p.add_argument("--indices", required=True, type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[70_144,175_360,350_720])
    args = p.parse_args()
    if sha256_file(args.tokens) != TOKENS_SHA or sha256_file(args.stats) != STATS_SHA:
        raise ValueError("Training input fingerprint mismatch")
    tok = np.memmap(args.tokens, np.uint16, mode="r", shape=(500000,1001))
    stats = np.memmap(args.stats, np.uint8, mode="r", shape=(500000,1000,20))
    print(json.dumps([verify(tok, stats, args.indices, r) for r in args.rows], indent=2))
