"""Contraste pareado por bloques contiguos entre dos proxy_dev.json en cualquier shard (0..3)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus_v3 import CACHE_DIR_DEFAULT, ContiguousCorpus, load_proxy, paired_block_bootstrap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidato", type=Path)
    ap.add_argument("referencia", type=Path)
    ap.add_argument("--block-size", type=int, default=100)
    ap.add_argument("--replicates", type=int, default=5000)
    args = ap.parse_args()

    c = load_proxy(args.candidato)
    r = load_proxy(args.referencia)
    start, end = c["rows"]
    corpus = ContiguousCorpus(end, CACHE_DIR_DEFAULT)
    res = paired_block_bootstrap(
        c, r, corpus.lids[start:end], corpus.wiki[start:end], args.block_size, args.replicates
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
