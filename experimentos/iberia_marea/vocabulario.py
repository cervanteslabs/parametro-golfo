"""Derive BPE boundary constraints and attested intra-word continuations.

The token IDs and ranks below belong to the official ByteLevel tokenizer.
The empirical graph is computed from an ordered prefix of shard 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from safetensors.numpy import save_file


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode_table():
    # Keep the byte fragments too, as individual tokens need not be decodable.
    ordinary = [i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255]
    rest = [i for i in range(256) if i not in ordinary]
    return {chr(x): x for x in ordinary} | {chr(i+256): x for i, x in enumerate(rest)}


def tokens(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    model = obj["model"]
    vocab = model["vocab"]
    assert len(vocab) == 16384 and model["type"] == "BPE"
    assert obj["pre_tokenizer"]["type"] == "ByteLevel"
    raw = sorted(vocab, key=vocab.get)
    rev = decode_table()
    bb = [bytes(rev[x] for x in s) for s in raw]
    return bb, [(vocab[a], vocab[b], vocab[a+b]) for a,b in model["merges"]]


def edge_lists(v, merges, side):
    # For every possible fragment on the boundary of a final token, keep
    # the last rank at which that fragment still exists before a local merge.
    kids = {c:(a,b) for a,b,c in merges}
    rank = {c:r for r,(_,_,c) in enumerate(merges)}
    edges=[[] for _ in range(v)]
    for item in range(2,v):
        part=item
        end=len(merges)
        while True:
            edges[part].append((item,end))
            if part not in kids: break
            end=rank[part]
            part=kids[part][side]
    return edges


def invalid_pairs(bb, merges):
    v=len(bb)
    right=edge_lists(v,merges,1)
    left=edge_lists(v,merges,0)
    conflict=np.zeros((v,v),bool)
    # If two fragments would have merged across a boundary before either
    # one merged internally, the pair cannot occur within that BPE piece.
    for r,(a,b,_) in enumerate(merges):
        x=[i for i,lim in right[a] if lim>r]
        y=[j for j,lim in left[b] if lim>r]
        conflict[np.ix_(x,y)]=True
    # Byte-level regex can split adjacent text at whitespace, apostrophes,
    # digits or punctuation. Only use the merge constraint between letters
    # or digits of the same kind. Keep contractions and partial bytes intact.
    def kind(x,which):
        try: s=x.decode("utf8")
        except UnicodeDecodeError: return 0
        if s[which].isalpha(): return 1
        if s[which].isdecimal(): return 2
        return 0
    prev=np.array([kind(s,-1) for s in bb],np.int8)
    nex=np.array([kind(s,0) for s in bb],np.int8)
    prev[:2]=nex[:2]=0
    for i in range(0,v,1024):
        conflict[i:i+1024] &= (prev[i:i+1024,None] == nex[None,:]) & (nex[None,:]!=0)
    # The following UTF-8 test applies even across regex pieces. A pure
    # continuation fragment at the left edge has unknown start, so abstain.
    def required(data):
        j=len(data)-1
        while j>=0 and 128<=data[j]<192: j-=1
        if j<0: return -1
        initial=data[j]
        size=1+(initial>=192)+(initial>=224)+(initial>=240)
        return max(0,size-(len(data)-j))
    def initial(data):
        return next((i for i,b in enumerate(data) if not 128<=b<192),len(data))
    req=np.array(list(map(required,bb)))
    starts=np.array(list(map(initial,bb)))
    lens=np.array(list(map(len,bb)))
    for n in range(4):
        bad=(starts>n)|((starts<n)&(starts<lens))
        conflict[np.ix_(req==n,bad)]=True
    conflict[:2]=False
    conflict[:,:2]=False
    return conflict


def flags(bb):
    """Fold case and the initial space on the *prefix* side only."""
    canonical={}
    ids=np.zeros(len(bb),np.int64)
    inner=np.zeros(len(bb),bool)
    for i,b in enumerate(bb[2:],2):
        try: s=b.decode("utf8")
        except UnicodeDecodeError: continue
        p=s.removeprefix(" ")
        if p.isalpha():
            ids[i]=canonical.setdefault(p.casefold(),len(canonical)+1)
            inner[i]=s==p
    return ids,inner


def prefix(x, ids, inner):
    # Exact for the last three pieces up to the case fold; distinguish
    # words with >3 pieces via a continuation bit.
    h=ids[x]
    k=h.copy()
    ok=(h!=0)&inner[x]
    for i in range(1,4):
        ok[:, :i]=False
        ok[:,i:] &= h[:,:-i]!=0
        if i<=2:
            k[:,i:] |= (h[:,:-i]*ok[:,i:]) << (14*i)
        else:
            k |= ok.astype("i8") << 42
        ok[:,i:] &= inner[x[:,:-i]]
    return k


def summarize(segments):
    items=np.concatenate([x for x,c in segments])
    freq=np.concatenate([c for x,c in segments])
    order=items.argsort(kind="stable")
    items=items[order]
    first=np.flatnonzero(np.r_[True,items[1:]!=items[:-1]])
    return items[first],np.add.reduceat(freq[order],first).astype("i4")


def truncate(edge, count, limit):
    parent=edge >> 14
    starts=np.flatnonzero(np.r_[True,parent[1:]!=parent[:-1]])
    ends=np.r_[starts[1:],len(parent)]
    if not np.all((ends-starts)<=limit):
        keep=np.ones(len(parent),bool)
        for i in np.flatnonzero((ends-starts)>limit):
            st,en=starts[i],ends[i]
            # Always keep a word-ending vote, even if it is infrequent.
            scores=count[st:en].copy()
            if edge[st]%16384==0: scores[0]=2**31-1
            keep[st+(-scores).argsort(kind="stable")[limit:]]=False
        return truncate(edge[keep],count[keep],limit)
    return parent[starts],ends.astype("i4"),(edge%16384).astype("i2"), count.astype("i4")


def domain_counts(src, language, wiki, rows):
    """Target counts per training language and source, without learned weights."""
    hist = np.zeros(8*16384, dtype=np.int64)
    if not (0 < rows <= min(len(src), len(language), len(wiki))):
        raise ValueError("Invalid training prefix")
    for i in range(0, rows, 2048):
        j = min(i+2048, rows)
        cell = 2*language[i:j].astype(np.int32) + wiki[i:j].astype(np.int32)
        if cell.min()<0 or cell.max()>=8:
            raise ValueError("Invalid domain")
        code = (cell[:,None] << 14) + src[i:j,1:]
        hist += np.bincount(code.reshape(-1), minlength=len(hist))
    if hist.sum() != rows*(src.shape[1]-1):
        raise ValueError("Incomplete histogram")
    return hist.reshape(8, 16384)


def build(src, tokenizer, rows, out, hist, limit=256):
    t=time.monotonic()
    bb,merges=tokens(tokenizer)
    bad=invalid_pairs(bb,merges)
    ids,inner=flags(bb)
    print("BPE",int(bad.sum()),"possible conflicts",int(inner.sum()),"inner",flush=True)
    stats=[]
    for start in range(0,rows,4096):
        sl=src[start:min(start+4096,rows)]
        x,y=sl[:,:-1],sl[:,1:]
        # Corpus evidence overrides an exception due to the pretokenizer.
        bad[x,y]=False
        k=prefix(x,ids,inner)
        edges=(k<<14) | (y*inner[y])
        seq=edges[k>0]
        seq.sort()
        first=np.flatnonzero(np.r_[True,seq[1:]!=seq[:-1]])
        stats.append((seq[first],np.diff(np.r_[first,len(seq)]).astype("i4")))
        if len(stats)>=16: stats=[summarize(stats)]
    keys,ends,values,counts=truncate(*summarize(stats),limit)
    tensors={
        "forbid":np.packbits(bad,axis=1,bitorder="little"),"lex_id":ids,"lex_inner":inner,
        "hist":hist,"lex_keys":keys, "lex_ends":ends,"lex_values":values,"lex_counts":counts,
    }
    meta={"format":"pt","rows":str(rows),"version":"2","limit":str(limit),"tokenizer":sha(tokenizer)}
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(tensors,str(out),metadata=meta)
    print("built",rows,len(keys),len(values),int(bad.sum()),"conflicts",round(time.monotonic()-t,1),"s",flush=True)


def main():
    from train import TOKENS_SHA, LANG_SHA, WIKI_SHA, TOKENIZER_SHA256
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True,help="Packaged models with a prefix index")
    p.add_argument("--indices",type=Path,required=True)
    p.add_argument("--cuts",default="10,25,50,75,100")
    args=p.parse_args()
    cache=args.cache_dir
    tok=cache/"shard_0_tokens.uint16"
    lang=cache/"shard_0_lang.int8"
    wiki=cache/"shard_0_wiki.uint8"
    vocab=cache/"tokenizer.json"
    for path, digest in [(tok,TOKENS_SHA), (lang,LANG_SHA), (wiki,WIKI_SHA), (vocab,TOKENIZER_SHA256)]:
        if sha(path)!=digest:
            raise ValueError(f"Different or incomplete cache: {path.name}")
    src=np.memmap(tok,mode="r",dtype="<u2").reshape(-1,1001)
    language=np.memmap(lang,mode="r",dtype="i1")
    is_wiki=np.memmap(wiki,mode="r",dtype="u1")
    prefixes=set()
    for cut in map(int,args.cuts.split(",")):
        if cut not in (10,25,50,75,100):
            raise ValueError("Unknown checkpoint")
        cfg=json.loads((args.base/f"ck_{cut:03d}"/"config.json").read_text(encoding="utf-8"))
        rows=cfg["memory_rows"]
        if not 0<rows<=500000:
            raise ValueError("Invalid prefix")
        prefixes.add(rows)
    for rows in sorted(prefixes):
        hist=domain_counts(src,language,is_wiki,rows)
        build(src,vocab,rows,args.indices/str(rows)/"text.safetensors",hist)


if __name__=="__main__":
    main()
