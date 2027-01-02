"""Verify the official first shard and build chronological training features."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from train import REPLAY_BLOCK, REPLAY_ROWS, REPLAY_SHA, STATS_SHA, TOKENIZER_SHA256, open_shard0_prefix, sha256_file


def prepare(cache: Path, binary: Path, replay=False):
    cache.mkdir(parents=True, exist_ok=True)
    official = Path("tokenizer/spanislm-16k-baseline/tokenizer.json")
    if sha256_file(official) != TOKENIZER_SHA256:
        raise ValueError("Check tokenizer/spanislm-16k-baseline with verify.py")
    tok = cache / "tokenizer.json"
    if tok.exists() and sha256_file(tok) != TOKENIZER_SHA256:
        raise ValueError(f"Different tokenizer in {cache}")
    if not tok.exists():
        shutil.copyfile(official, tok)
    open_shard0_prefix(cache, 500_000)
    tokens = cache / "shard_0_tokens.uint16"
    folder = cache / "memory"
    stats = folder / "train.bin"
    if not (folder / "features.json").exists():
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "7")
        subprocess.run([str(binary.resolve()), str(tokens), "500000", str(folder), "features"],
                       check=True, env=env)
    if sha256_file(stats) != STATS_SHA:
        raise ValueError("Unexpected chronological memory cache")
    if replay:
        if not (folder / "repeat.json").exists():
            subprocess.run([str(binary.resolve()), str(tokens), "500000", str(folder), "repeat",
                            str(REPLAY_ROWS), str(REPLAY_BLOCK)], check=True)
        if sha256_file(folder / "repeat.bin") != REPLAY_SHA:
            raise ValueError("Unexpected second-pass statistics")
        print(f"Verified the second-pass features for blocks of {REPLAY_BLOCK} rows")
    print(f"Verified tokens and chronological statistics in {cache}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--builder", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    prepare(args.cache_dir, args.builder, args.replay)
