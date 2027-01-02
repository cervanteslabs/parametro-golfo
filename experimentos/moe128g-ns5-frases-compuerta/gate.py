"""PyTorch-only excerpt of modeling_w7ngj.py from the verified ck_050 export."""
import math

import torch
import torch.nn as nn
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


def feature_pack(ids,lp,index):
    n=len(index["position"])
    f=lookup(ids,index["corpus"],index["offset"],index["position"])
    length,cnt,support,tok=f
    freq,history,surprisal=_change(lp,ids,f)
    p=lp.exp()
    # Which candidate continuations have already been observed in this document?
    lag=torch.arange(ids.size(1),device=ids.device)
    d=(ids==1).int().cumsum(1)
    valid=(lag[:,None]>=lag[None,:])&(d[:,:,None]==d[:,None,:])
    seen=torch.zeros_like(p).scatter_add_(2,ids[:,None,:].expand(-1,ids.size(1),-1),valid.float()).clamp_max_(1.)
    prob=p.gather(2,tok)
    ent=-(lp*p).sum(-1)
    top=p.topk(2,-1)
    prob_match=(prob*freq).sum(-1)
    agreement=((top.indices[:,:,:1]==tok)*freq).sum(-1)
    repeated=(seen*p).sum(-1)
    vote=((tok==tok.gather(2,freq.argmax(-1,keepdim=True)))*freq).sum(-1)
    same=(seen.gather(2,tok)*freq).sum(-1)
    x=length.float()
    odds=surprisal+cnt.clamp_min(1).log()-math.log(n)
    prior=.44*odds.clamp(-13,10)-4.5+.27*(x-4).clamp_max(15)
    features=torch.stack((ent/4,top.values[...,0],top.values[...,1],repeated,
        torch.log1p(valid.sum(-1).float())/7.,x/10.,cnt.float().log1p()/4.,odds.clamp(-20,20)/8.,
        history.clamp(-10,10)/4.,(cnt>0).float(),agreement,vote,same,
        prob_match,-prob_match.clamp_min(1.e-9).log()/10.,surprisal.clamp_max(60)/30.),-1)
    return (features,prior,cnt,tok,freq,seen)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,24),nn.SiLU(),nn.Linear(24,3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def controls(self,pack):
        temp,seen,trust=self.net(pack[0]).unbind(-1)
        return .12*temp.tanh(),.7*seen.tanh(),4*torch.tanh(trust/3)

    def forward(self,lp,pack,mode="full"):
        features,prior,cnt,tok,freq,seen=pack
        temp,copy,bias=self.controls(pack)
        if mode in ("fixed","trust"):
            core=lp
        else:
            core=(lp*(1+temp[...,None])+(copy[...,None]*seen if mode!="temp" else 0)).log_softmax(-1)
        if mode in ("fixed","temp","core"):bias=0
        w=(prior+bias).sigmoid().clamp_max(.91)*(cnt>0)
        q=core.exp()*(1-w[...,None])
        return q.scatter_add(2,tok,w[...,None]*freq).clamp_min(1.e-35).log()
