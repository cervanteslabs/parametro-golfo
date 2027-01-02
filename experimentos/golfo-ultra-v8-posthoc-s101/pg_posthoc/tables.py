"""Prefix selection, deterministic integer builders and content-addressed safetensor caches."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from bpe_pairs import clear_observed, conflicts
from ngram_memory import build_ngram
from phrase_memory import build_phrase


def select_rows(rows: torch.Tensor, prefix: int, exclude_range: tuple | None) -> torch.Tensor:
    if not 0 < prefix <= min(500000, len(rows)):
        raise ValueError(prefix)
    if exclude_range is None:
        return rows[:prefix]
    a, b = exclude_range
    if not 0 <= a < b <= prefix:
        raise ValueError(exclude_range)
    return torch.cat((rows[:a], rows[b:prefix]))


class TableCache:
    def __init__(self, path: Path, rows: torch.Tensor, tokenizer: Path, device: str,
                 bits: int = 25):
        self.path, self.rows, self.device, self.bits = path, rows, device, bits
        path.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        self.invalid = None

    def get(self, prefix: int, exclude_range: tuple | None = None) -> tuple:
        data = select_rows(self.rows, prefix, exclude_range)
        digest = hashlib.sha256(self.tokenizer.read_bytes())
        digest.update(data.numpy())
        suffix = "R" if exclude_range is None else "L%d_%d" % exclude_range
        name = f"v1_{prefix}_{suffix}_{data.size(1)}_{self.bits}_{digest.hexdigest()}.safetensors"
        dest = self.path / name
        tmp = dest.with_suffix(".partial")
        if not dest.exists():
            print(f"Building {name} on {self.device}", flush=True)
            if self.invalid is None:
                self.invalid = conflicts(self.tokenizer)
            tables = build_ngram(data, self.device)
            tables.update(build_phrase(data, self.device, self.bits))
            tables["bpe_pairs"] = clear_observed(self.invalid, data)
            save_file(tables, tmp)
            tmp.replace(dest)
        return load_file(dest), {"cache": name, "bytes": dest.stat().st_size, "prefix": prefix,
                                 "exclude_range": exclude_range, "included": len(data)}


def read_shard(path: Path) -> tuple:
    import pyarrow.parquet as pq

    rows = np.empty((500000, 1001), dtype=np.int16)
    langs = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["tokens", "lang"]):
        start = len(langs)
        tokens = batch.column(0).flatten().to_numpy().reshape(len(batch), 1001)
        if tokens.max() >= 16384:
            raise ValueError("tokens outside official vocabulary")
        rows[start:start + len(batch)] = tokens
        langs.extend(batch.column(1).to_pylist())
    if len(langs) != len(rows):
        raise ValueError("expected shard 0")
    return torch.from_numpy(rows), np.array(langs)
