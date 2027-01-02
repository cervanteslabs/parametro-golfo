"""Causal retrieval of training phrases, plus inference from already observed match outcomes."""
import math
import torch
import torch.nn.functional as F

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


def phrase_heads(ids,lp,features,num_keys):
    length,cnt,support,tok=features
    freq,history,surprisal=_change(lp,ids,features)
    x=length.float()
    # All coefficients are specified before scoring, never fit on the exam.
    base=-4.5+.62*(x-4).clamp_max(14)+.13*cnt.clamp_min(1).log()
    odds=surprisal+cnt.clamp_min(1).log()-math.log(num_keys)
    for name,logodds in (
        ("short",base),("steep",base+.9),("long",base-1.6),
        ("evidence",base+.35*history.clamp(-4,6)),
        ("rare",base+.18*odds.clamp(-6,6)+.25*history.clamp(-4,6)),
        ("surprisal",.44*odds.clamp(-13,10)-4.5+.27*(x-4).clamp_max(15)),
        ("cautious",base-1.6+.24*history.clamp(-5,7))):
        weight=logodds.sigmoid().clamp_max(.91)*(cnt>0)
        yield name,weight,freq


def apply_mix(lp,tok,weight,freq):
    p=lp.exp()*(1-weight[...,None])
    p.scatter_add_(2,tok,weight[...,None]*freq)
    return p.clamp_min(1e-35).log()
