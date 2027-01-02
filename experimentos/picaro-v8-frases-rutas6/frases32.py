# frases32: capa de frases de CalvoSeko (PR #283/#284, calvoseko/minigolfo-frases-compuerta-s101@0e4ca9cb, Apache-2.0),
# sobre la memoria conjunta de pablosanchezcontento-afk (#267) y la idea de Baciyelmo v2 de fj-blanco (#265).
# Las funciones de búsqueda, del índice y de su huella SHA-256 se copian literalmente del paquete de la #296.
# Aquí solo se añade frases32_fijas (el modo "fixed" de su Gate, sin ningún parámetro ajustado) y frases32_mezcla,
# que además vuelve a prohibir los tokens que el modelo de base ya prohibía (log-prob < -1e4) y renormaliza.
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA = "rubenfb23/parametro-golfo-train"
DREV = "afaac338583a34e7437504a26f2bfb12f7424285"
INDICE_FILAS = 500000
INDICE_HUELLA = "d5337ee941f1ced9c444c032f16f91ce397c1336d6f1c433fc507fb80e3af6c7"  # la de la #284 y la #296


def hash4(a,b,c,d):
    # This is only a bucket index. Every retrieved token is compared exactly.
    return (((a.int()*19009+b.int())*33391+c.int())*62003+d.int())&((1<<25)-1)


def lookup(ids,stream,offset,position,slots=96,depth=32):
    b,t=ids.shape
    pad=F.pad(ids,(3,0))
    key=hash4(*(pad[:,i:i+t] for i in range(4))).long()
    first=offset[key].long()
    count=(offset[key+1]-first)
    j=torch.arange(slots,device=ids.device)
    use=count[...,None]>j
    # Deterministic evenly spaced sample of busy buckets.
    ref=first[...,None]+(count.clamp_min(slots)[...,None]*j)//slots
    end=position[ref.masked_fill(~use,0)].long()
    match=use
    length=torch.zeros_like(end,dtype=torch.int32)
    left=F.pad(ids,(depth,0),value=-1)
    within=end%1001
    for i in range(depth):
        current=left[:,depth-i:depth-i+t,None]
        match=match & (within>=i) & (current!=1) & (stream[(end-i).clamp_min(0)]==current)
        length+=match.int()
    longest=length.amax(-1)
    support=(length==longest[...,None])&(length>=4)
    cnt=support.sum(-1)
    tokens=stream[end+1].long()
    return longest,cnt,support,tokens


def _change(lp,ids,features):
    # Length, exact multiplicity, and the empirical advantage of the last few matches.
    length,cnt,support,tok=features
    freq=support.float()/cnt.clamp_min(1)[...,None]
    nxt=F.pad(ids[:,1:],(0,1))
    hit=(freq*(tok==nxt[...,None])).sum(-1)
    p=lp.gather(2,nxt[...,None]).squeeze(-1).exp()
    # Previous log likelihood ratio with a conservative 20% match mixture.
    llr=torch.where(cnt>0,torch.log(.8+.2*hit/p.clamp_min(1e-12)),0.).clamp(-1,4)
    t=ids.shape[1]
    ix=torch.arange(t,device=p.device)
    gap=ix[:,None]-ix[None,:]
    d=(ids==1).int().cumsum(1)
    causal=(gap>0)&(d[:,:,None]==d[:,None,:])
    history=((causal.float()*(-gap.clamp_min(0)/48.).exp())@llr[...,None]).squeeze(-1)
    # Condition on how surprising the already matched prefix was. Each term
    # at query t is a past token ending no later than t.
    valid_length=(gap<=length[:,:,None])&causal
    surprisal=(valid_length.float()@(-p.clamp_min(1e-15).log())[...,None]).squeeze(-1)
    return freq,history,surprisal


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


def _phrase_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(path,h):
    if not path.is_file() or _phrase_sha(path)!=h:
        raise ValueError(f"Hash mismatch for {path}")


def _rebuild_index(n, tokenizer):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    import pyarrow.parquet as pq
    import numpy as np
    import torch
    filename = "data/train-00000-of-00004.parquet"
    cached = try_to_load_from_cache(DATA, filename, revision=DREV, repo_type="dataset")
    if not isinstance(cached, str):
        cached = hf_hub_download(DATA, filename, revision=DREV, repo_type="dataset", token=False)
    file = Path(cached)
    require(file,"1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766")
    arr=torch.empty((n,1001),dtype=torch.int16)
    i=0
    for b in pq.ParquetFile(file).iter_batches(batch_size=4000,columns=["tokens"]):
        take=min(n-i,len(b))
        row=b.column(0).flatten().to_numpy().reshape(len(b),1001)[:take]
        arr[i:i+take].numpy()[:]=row
        i+=take
        if i==n:break
    if i!=n:raise RuntimeError("Training shard ended early")
    device="cpu"
    keys=torch.empty((n,997),dtype=torch.int32,device=device)
    for j in range(0,n,4096):
        x=arr[j:j+4096].to(device)
        keys[j:j+len(x)]=hash4(x[:,:997],x[:,1:998],x[:,2:999],x[:,3:1000])
    values,order=keys.flatten().sort(stable=True)
    del keys
    bins=torch.arange((1<<25)+1,device=device,dtype=torch.int32)
    offset=torch.searchsorted(values,bins,out_int32=True).cpu()
    del values,bins
    pos=torch.empty(len(order),dtype=torch.int32)
    for j in range(0,len(pos),4000000):
        v=order[j:j+4000000].int()
        pos[j:j+len(v)]=v+4*(v//997)+3
    del order
    return dict(corpus=arr.flatten(),offset=offset,position=pos,invalid_bpe=torch.from_numpy(conflicts(tokenizer)))


def _index_digest(tables):
    # Recreate the original safetensors header and stream the bytes without
    # a second multi-GB allocation or a persistent copy of the training rows.
    import hashlib
    import json
    import struct
    meta, start = {}, 0
    for name, dtype in (("offset", "I32"), ("position", "I32"), ("corpus", "I16"), ("invalid_bpe", "BOOL")):
        v = tables[name]
        end = start + v.numel() * v.element_size()
        meta[name] = dict(dtype=dtype, shape=list(v.shape), data_offsets=[start, end])
        start = end
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    digest = hashlib.sha256(struct.pack("<Q", len(header)) + header)
    for name in meta:
        digest.update(memoryview(tables[name].numpy()).cast("B"))
    return digest.hexdigest()


def frases32_fijas(ids, lp, index, slots=96, depth=32):
    # Idéntico a Gate.forward(lp, feature_pack(ids, lp, index), mode="fixed") de la #284, con slots/depth explícitos.
    n = len(index["position"])
    f = lookup(ids, index["corpus"], index["offset"], index["position"], slots=slots, depth=depth)
    length, cnt, support, tok = f
    freq, history, surprisal = _change(lp, ids, f)
    x = length.float()
    odds = surprisal + cnt.clamp_min(1).log() - math.log(n)
    prior = .44 * odds.clamp(-13, 10) - 4.5 + .27 * (x - 4).clamp_max(15)
    w = prior.sigmoid().clamp_max(.91) * (cnt > 0)
    q = lp.exp() * (1 - w[..., None])
    return q.scatter_add(2, tok, w[..., None] * freq).clamp_min(1.e-35).log()


def frases32_mezcla(ids, lp, index, slots=96, depth=32):
    prohibido = lp < -1.0e4
    out = frases32_fijas(ids, lp, index, slots=slots, depth=depth).masked_fill(prohibido, -1.0e9)
    return out - out.logsumexp(dim=-1, keepdim=True)
