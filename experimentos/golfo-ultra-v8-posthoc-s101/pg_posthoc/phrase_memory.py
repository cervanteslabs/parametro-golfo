"""Exact backward verification of evenly sampled four-token buckets (#283)."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def hash4(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, mask: int) -> torch.Tensor:
    return (((a.int() * 19009 + b.int()) * 33391 + c.int()) * 62003 + d.int()) & mask


def lookup_phrase(tables: dict, ids: torch.Tensor, width: int, slots: int = 512, depth: int = 32) -> tuple:
    stream, offset, position = (tables[k] for k in ("corpus", "offset", "position"))
    x = ids.to(stream.device)
    if not position.numel():
        z = torch.zeros_like(ids)
        return z, z, z.unsqueeze(-1), z.unsqueeze(-1).float()
    t = x.size(1)
    left = F.pad(x, (depth, 0), value=-1)
    key = hash4(*(left[:, depth - i:depth - i + t] for i in (3, 2, 1, 0)), len(offset) - 2).long()
    first = offset[key].long()
    count = offset[key + 1] - first
    j = torch.arange(slots, device=x.device)
    valid = count.unsqueeze(-1) > j
    idx = first.unsqueeze(-1) + count.clamp_min(slots).unsqueeze(-1) * j // slots
    end = position[idx.masked_fill(~valid, 0)].long()
    within = end % width
    length = torch.zeros_like(end, dtype=torch.int32)
    for i in range(min(t, depth)):
        current = left[:, depth - i:depth - i + t, None]
        valid = valid & (within >= i) & (current > 1) & (stream[(end - i).clamp_min(0)] == current)
        length += valid.int()
    # A hash collision matching fewer than four tokens cannot be evidence. Its bucket
    # may even depend on a previous document during the first three positions.
    longest = length.amax(-1)
    longest = torch.where(longest >= 4, longest, 0)
    support = (length >= 4) & (length == longest.unsqueeze(-1))
    cnt = support.sum(-1).to(ids.device)
    freq = support.to(ids.device).float() / cnt.clamp_min(1).unsqueeze(-1)
    return longest.to(ids.device), cnt, stream[end + 1].long().to(ids.device), freq


def phrase_pack(ids: torch.Tensor, lp: torch.Tensor, lookup: tuple, n: int) -> tuple:
    length, cnt, tok, freq = lookup
    nxt = F.pad(ids[:, 1:], (0, 1))
    p = lp.exp()
    observed = p.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
    hit = (freq * (tok == nxt.unsqueeze(-1))).sum(-1)
    llr = torch.where(cnt > 0, (.8 + .2 * hit / observed.clamp_min(1e-12)).log(), 0.).clamp(-1, 4)
    i = torch.arange(ids.size(1), device=ids.device)
    gap = i[:, None] - i
    doc = (ids <= 1).cumsum(-1)
    same_doc = doc[:, :, None] == doc[:, None, :]
    causal = (gap > 0) & same_doc
    history = ((causal * (-gap.clamp_min(0) / 48).exp()) @ llr.unsqueeze(-1)).squeeze(-1)
    prefix = causal & (gap <= length.unsqueeze(-1))
    surprise = (prefix.float() @ -observed.clamp_min(1e-15).log().unsqueeze(-1)).squeeze(-1)
    valid = (gap >= 0) & same_doc & (ids[:, None, :] > 1)
    seen = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand_as(valid), valid.float()).clamp_max_(1)
    ent = -(lp * p).sum(-1)
    top = p.topk(2, -1)
    prob = (p.gather(2, tok) * freq).sum(-1)
    agreement = ((top.indices[..., :1] == tok) * freq).sum(-1)
    vote = ((tok == tok.gather(2, freq.argmax(-1, keepdim=True))) * freq).sum(-1)
    same = (seen.gather(2, tok) * freq).sum(-1)
    odds = surprise + cnt.clamp_min(1).log() - math.log(max(n, 1))
    prior = .44 * odds.clamp(-13, 10) - 4.5 + .27 * (length.float() - 4).clamp_max(15)
    features = torch.stack((ent / 4, top.values[..., 0], top.values[..., 1], (seen * p).sum(-1),
                            valid.sum(-1).float().log1p() / 7, length.float() / 10, cnt.float().log1p() / 4,
                            odds.clamp(-20, 20) / 8, history.clamp(-10, 10) / 4, (cnt > 0).float(),
                            agreement, vote, same, prob, -prob.clamp_min(1e-9).log() / 10,
                            surprise.clamp_max(60) / 30), -1)
    return features, prior, cnt, tok, freq, seen


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, lp: torch.Tensor, pack: tuple) -> torch.Tensor:
        features, prior, cnt, tok, freq, seen = pack
        temp, copy, trust = self.net(features).unbind(-1)
        core = (lp * (1 + .12 * temp.tanh().unsqueeze(-1)) + .7 * copy.tanh().unsqueeze(-1) * seen).softmax(-1)
        w = ((prior + 4 * (trust / 3).tanh()).sigmoid().clamp_max(.91) * (cnt > 0)).unsqueeze(-1)
        # Reduce integer votes before mixing. Duplicate candidates have identical weight.
        votes = torch.zeros_like(lp, dtype=torch.int32).scatter_add_(2, tok, (freq > 0).int())
        p = core * (1 - w) + w * (votes.float() / cnt.clamp_min(1).unsqueeze(-1))
        return p.clamp_min(1e-35).log()


# BUILD
def build_phrase(rows: torch.Tensor, device: str, bits: int = 25) -> dict:
    stream = rows.to(device=device, dtype=torch.int16).contiguous()
    keys, positions = [], []
    width = rows.size(1)
    for chunk_id, batch in enumerate(stream.split(25000)):
        a, b, c, d, y = batch.unfold(1, 5, 1).unbind(-1)
        valid = (a > 1) & (b > 1) & (c > 1) & (d > 1) & (y > 1)
        keys.append(hash4(a, b, c, d, (1 << bits) - 1)[valid])
        i, j = valid.nonzero(as_tuple=True)
        positions.append(((i + chunk_id * 25000) * width + j + 3).int())
    key, order = torch.cat(keys).sort(stable=True)
    pos = torch.cat(positions)[order]
    counts = torch.bincount(key, minlength=1 << bits)
    offset = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    return {"corpus": stream.flatten().cpu(), "offset": offset.cpu(), "position": pos.cpu()}
