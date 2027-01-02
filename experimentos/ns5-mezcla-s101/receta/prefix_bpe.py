"""Token-pair prior derived entirely from the official byte-level BPE merge list."""
import json
from pathlib import Path
import numpy as np
import torch


def conflicts(path):
    t=json.loads(Path(path).read_text(encoding="utf-8"))
    model=t["model"]
    assert t["pre_tokenizer"]["type"]=="ByteLevel" and model["type"]=="BPE"
    vocab=model["vocab"]
    pairs=[(vocab[a],vocab[b],vocab[a+b]) for a,b in model["merges"]]
    n=len(vocab)
    left=[[] for _ in range(n)]
    right=[[] for _ in range(n)]
    for rank,(a,b,c) in enumerate(pairs):
        left[a].append((rank,c))
        right[b].append((rank,c))
    def parents(node,edges,rank):
        yield node
        for r,c in edges[node]:
            if r>rank:
                yield from parents(c,edges,r)
    bad=np.zeros((n,n),dtype=np.bool_)
    # Replay internal merges in isolation. If a pair across the boundary
    # would win before the two tokens finish forming, downweight it.
    for rank,(a,b,c) in enumerate(pairs):
        x=list(parents(a,right,rank))
        y=list(parents(b,left,rank))
        bad[np.ix_(x,y)]=True
    assert not bad[1].any() and not bad[:,1].any()
    return bad


def invalid(ids,table):
    return table[ids]


def penalize(lp,bad,strength):
    return (lp-strength*bad).log_softmax(-1)
