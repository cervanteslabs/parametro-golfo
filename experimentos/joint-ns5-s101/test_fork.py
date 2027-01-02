"""Small CPU integration check. Pass the reviewed, patched PR 267 experiment folder.

Reads selected training functions without importing HF or the full model. The real
optimizer is imported from this folder. This is separate from the CUDA preflight.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
sys.path.insert(0, str(folder))
from optim_w7 import NorMuonW7Optim

tree = ast.parse((folder / "train_w7ng.py").read_text())
tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in
             {"save_snapshot", "load_snapshot", "build_parser"}]
exec(compile(tree, "train_w7ng.py", "exec"))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=32, attn_dim=32, num_kv_heads=1, head_dim=16)
        self.tokens = torch.nn.Embedding(64, 32)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(32, 32)])
        self.layers[0].w_up = torch.nn.Parameter(torch.randn(4, 16, 32))
        self.layers[0].w_down = torch.nn.Parameter(torch.randn(4, 32, 16))


def init():
    model = Tiny()
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    opt = NorMuonW7Optim(model, batch=64, expert_ns_iters=5, use_ademamix=True)
    assert opt.adam and opt.ademamix and opt.buf_2d and opt.buf_3d
    return model, ema, opt


def update(model, ema, opt, i):
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step(i, 11953)
    for k, v in model.state_dict().items():
        ema[k].lerp_(v, .002)


if __name__ == "__main__":
    torch.manual_seed(101)
    torch.set_num_threads(1)
    args = build_parser().parse_args("--out x --ngram-dir y --preset alberti_v4_b_moe128g --batch 64 --micro 32 --max-rows 765000 --expert-ns-iters 5 --stop-at-step 7813".split())
    recipe = {k: v for k, v in vars(args).items() if k not in {
        "out", "fork_from", "cache_dir", "ngram_dir", "stop_at_step", "snapshot_seconds"
    }}
    original = init()
    update(*original, 7812)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "state.pt"
        save_snapshot(f, 7813, 10.0, *original, recipe)
        update(*original, 7813)
        for floor in (0., .18):
            branch = init()
            changed = dict(recipe, repeat_memory_dropout_floor=floor)
            assert load_snapshot(f, *branch, "cpu", changed, fork=True) == (7813, 10.0)
            update(*branch, 7813)
            for a, b in ((original[0].state_dict(), branch[0].state_dict()), (original[1], branch[1])):
                assert all(torch.equal(a[k], b[k]) for k in a)
        for bad, fork in [(dict(recipe, expert_ns_iters=3), True), (changed, False)]:
            try:
                load_snapshot(f, *branch, "cpu", bad, fork=fork)
            except ValueError:
                continue
            raise AssertionError("Mismatched recipe accepted")
    print("OK: CPU RNG, EMA, optimizer replay, branch overrides and mismatch checks")
