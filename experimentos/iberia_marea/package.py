"""Bundle the immutable prefix dictionary and its corresponding neural EMA weights.

Both shards load through the regular Hugging Face API. Nothing is downloaded or
compiled by the inference module. Run from the repository root.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from modeling_marea import MEM_CAP, ORDERS
from train import DATA_REV, TOKENS_SHA, TOKENIZER_SHA256, sha256_file

FIELDS = {"keys": ("keys.i64", "<i8", "groups"),
          "ends": ("ends.i32", "<i4", "groups"),
          "values": ("values.i64", "<i8", "stored")}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_index(folder, rows):
    """Validate metadata before allocating any tensors."""
    meta_path = folder / "index.json"
    if not meta_path.is_file():
        meta_path = folder / "both.json"
    meta = read_json(meta_path)
    if (meta["version"] != 1 or meta["rows"] != rows or meta["cap"] != MEM_CAP or
            tuple(meta["orders"]) != ORDERS or not 1 <= meta["groups"] <= meta["stored"] <= rows*1000):
        raise ValueError(f"Incorrect dictionary for {rows} rows")
    tensors = {}
    for name, (file, dtype, key) in FIELDS.items():
        data = np.memmap(folder / file, dtype=dtype, mode="c")
        if data.size != meta[key]:
            raise ValueError(f"Invalid size of {file}")
        tensors[f"memory.{name}"] = torch.from_numpy(data)
    ends, keys = tensors["memory.ends"].numpy(), tensors["memory.keys"].numpy()
    if not 0 < ends[0] <= MEM_CAP or ends[-1] != meta["stored"]:
        raise ValueError("Invalid dictionary endpoints")
    for start in range(0, len(keys), 4_000_000):
        stop = start + 4_000_001
        delta = np.diff(ends[start:stop])
        if np.any(delta <= 0) or np.any(delta > MEM_CAP) or np.any(np.diff(keys[start:stop]) <= 0):
            raise ValueError("Unsorted dictionary or invalid counts")
    return meta, tensors


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def create_index(binary: Path, tokens: Path, index: Path, rows: int):
    if not 0 < rows <= 500_000:
        raise ValueError("Invalid training prefix")
    if not (index / "both.json").exists() and not (index / "index.json").exists():
        subprocess.run([str(binary.resolve()), str(tokens), str(rows), str(index), "index"], check=True)
    return read_index(index, rows)


def pack(src: Path, dst: Path, index: Path, rows: int, *, verify_tokenizer=True):
    cfg = read_json(src / "config.json")
    if not cfg.get("marea") or cfg["memory_rows"] != rows or cfg["memory_groups"] or cfg["memory_values"]:
        raise ValueError("Neural export and dictionary prefix do not match")
    if verify_tokenizer and sha256_file(src / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Tokenizer mismatch")
    if dst.exists():
        raise FileExistsError(dst)
    meta, memory = read_index(index, rows)
    cfg.update(memory_groups=meta["groups"], memory_values=meta["stored"])
    weights = src / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as f:
        names = list(f.keys())
        if set(memory).intersection(names) or "memory.out.weight" not in names:
            raise ValueError("Invalid neural shard")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".pack-") as tmp:
        target = Path(tmp) / dst.name
        target.mkdir()
        for file in ("tokenizer.json", "tokenizer_config.json", "modeling_marea.py"):
            shutil.copyfile(src / file, target / file)
        write_json(target / "config.json", cfg)
        a = "model-00001-of-00002.safetensors"
        b = "model-00002-of-00002.safetensors"
        link_or_copy(weights, target / a)
        # Reuse the 500k dictionary for both of the last cuts. Never use a
        # later dictionary for an earlier checkpoint.
        shard = index / "dictionary.safetensors"
        if not shard.is_file():
            tmp_shard = index / f"dictionary-{os.getpid()}.tmp"
            save_file(memory, str(tmp_shard), metadata={"format": "pt", "rows": str(rows)})
            os.replace(tmp_shard, shard)
        with safe_open(shard, framework="pt", device="cpu") as f:
            if (f.metadata().get("rows") != str(rows) or set(f.keys()) != set(memory) or
                    any(f.get_slice(k).get_shape() != list(v.shape) for k, v in memory.items())):
                raise ValueError("Incorrect serialized dictionary")
            for name, expected in memory.items():
                actual = f.get_tensor(name)
                if expected.dtype != actual.dtype:
                    raise ValueError(f"Incorrect dictionary dtype for {name}")
                for start in range(0, expected.numel(), 4_000_000):
                    sl = slice(start, start+4_000_000)
                    if not torch.equal(actual[sl], expected[sl]):
                        raise ValueError(f"Cached dictionary differs from the index: {name}")
        link_or_copy(shard, target / b)
        mapping = {k: a for k in names} | {k: b for k in memory}
        size = 0
        for file in (a, b):
            p = target / file
            with p.open("rb") as f:
                size += p.stat().st_size - 8 - int.from_bytes(f.read(8), "little")
        write_json(target / "model.safetensors.index.json", {"metadata": {"total_size": size},
                                                          "weight_map": mapping})
        target.rename(dst)
    return {"rows": rows, "groups": meta["groups"], "stored": meta["stored"],
            "integer_elements": meta["groups"]*2 + meta["stored"], "bytes": size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--builder", type=Path, required=True)
    parser.add_argument("--indices", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cuts", default="10,25,50,75,100")
    args = parser.parse_args()
    if sha256_file(args.tokens) != TOKENS_SHA:
        raise ValueError("Incorrect order or training shard")
    recipe = read_json(args.run / "receta.json")
    if recipe["revision"] != DATA_REV or recipe["tokens_sha256"] != TOKENS_SHA:
        raise ValueError("Incorrect training data")
    if recipe["wrap_rows"] > 500_000:
        raise ValueError("Minigolfo ceiling exceeded")
    for pct in map(int, args.cuts.split(",")):
        if pct not in (10, 25, 50, 75, 100):
            raise ValueError("Not a competition checkpoint")
        ck = f"ck_{pct:03d}"
        src = args.run / ck
        if sha256_file(src / "modeling_marea.py") != recipe["recipe"]["impl_sha256"]["modeling_marea.py"]:
            raise ValueError(f"{ck}: module does not match the recorded training code")
        rows = min(recipe["wrap_rows"], max(1, recipe["steps"] * pct // 100) * recipe["batch"])
        index = args.indices / str(rows)
        if not (index / "index.json").exists() and not (index / "both.json").exists():
            create_index(args.builder, args.tokens, index, rows)
        report = pack(src, args.out / ck, index, rows)
        print(ck, json.dumps(report), flush=True)
        write_json(args.out / f"{ck}_index.json", report)


if __name__ == "__main__":
    main()
