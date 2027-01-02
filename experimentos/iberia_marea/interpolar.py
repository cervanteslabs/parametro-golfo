"""Fixed interpolation of two EMA snapshots of a single run.

The ratio follows fj-blanco (#254) and VictorUceda (#274). Apply exactly once,
after training, to named parameters only. Routing buffers stay at 100%.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parameter_shapes(reference: Path, config):
    """Import the reviewed local source. No trust_remote_code or GPU needed."""
    spec = importlib.util.spec_from_file_location("_marea_ema", reference)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        cfg = module.IberiaMareaConfig(**config)
        with torch.device("meta"):
            net = module.IberiaMareaForCausalLM(cfg)
        return {name: tuple(p.shape) for name, p in net.named_parameters()}
    finally:
        del sys.modules[spec.name]


@torch.no_grad()
def mix(last: Path, previous: Path, target: Path, shapes: dict, *, verify=False):
    """Create a new shard or recompute and compare every element of an existing one."""
    if not verify and target.exists():
        raise FileExistsError(target)
    count = 0
    output = {}
    with safe_open(last, framework="pt", device="cpu") as a, \
            safe_open(previous, framework="pt", device="cpu") as b:
        if set(a.keys()) != set(b.keys()) or not set(shapes) <= set(a.keys()):
            raise ValueError("Incompatible checkpoint keys")
        if verify:
            with safe_open(target, framework="pt", device="cpu") as t:
                if set(t.keys()) != set(a.keys()) or t.metadata().get("format") != "pt":
                    raise ValueError("Incompatible exported shard")
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Incompatible tensor {key}")
            if key in shapes:
                if x.shape != shapes[key] or x.dtype != torch.float32:
                    raise ValueError(f"Expected FP32 EMA parameter {key} with the original shape")
                z = x * 0.8 + y * 0.2
                count += x.numel()
            else:
                z = x
            if z.is_floating_point() and not torch.isfinite(z).all():
                raise ValueError(f"Nonfinite tensor {key}")
            output[key] = z
        if verify:
            with safe_open(target, framework="pt", device="cpu") as t:
                for key, expected in output.items():
                    value = t.get_tensor(key)
                    if value.dtype != expected.dtype or not torch.equal(value, expected):
                        raise ValueError(f"Incorrect interpolation or buffer {key}")
        else:
            save_file(output, target, metadata={"format": "pt"})
    return {"parameters": count, "flops": 3 * count, "weights": {"ck_100": 0.8, "ck_075": 0.2},
            "source_sha256": {"ck_100": sha(last), "ck_075": sha(previous)}, "sha256": sha(target)}


def interpolate(base: Path, target: Path, reference: Path, *, verify=False):
    inputs = []
    config = None
    for cut in ("ck_100", "ck_075"):
        folder = base / cut
        cfg = read(folder / "config.json")
        if cfg["memory_rows"] != 500000 or (config is not None and config != cfg):
            raise ValueError("Expected the same 500k configuration at 75% and 100%")
        if sha(reference) != sha(folder / "modeling_marea.py"):
            raise ValueError("Model implementation mismatch")
        config = cfg
        mapping = read(folder / "model.safetensors.index.json")["weight_map"]
        shard = mapping["tokens.weight"]
        if shard != "model-00001-of-00002.safetensors":
            raise ValueError("Expected an original two-shard export")
        inputs.append(folder / shard)
    return mix(*inputs, target, parameter_shapes(reference, config), verify=verify)
