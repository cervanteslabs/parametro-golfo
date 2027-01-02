"""Concordance and the five sorted arrays per order (Paola-Golfo / #267 convention)."""
import torch
from torch import nn
import torch.nn.functional as F

ORDERS = range(3, 8)
LOW = (1 << 14) - 1
POLY = 0x9E3779B97F4A7C15 - (1 << 64)
M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
M2 = 0x94D049BB133111EB - (1 << 64)


def ng_hash(ids: torch.Tensor, c: int) -> torch.Tensor:
    """Signed sort order of the high 50 SplitMix64 bits, low bits reserved for y."""
    xp = F.pad(ids.long() + 1, (c - 1, 0))
    h = torch.full_like(ids, c, dtype=torch.long)
    for i in range(c):
        h = h * POLY + xp[:, i:i + ids.size(1)]
    for shift, factor in ((30, M1), (27, M2), (31, 1)):
        h = (h ^ ((h >> shift) & ((1 << (64 - shift)) - 1))) * factor
    return (h & ~LOW) ^ -(1 << 63)


def doc_run(ids: torch.Tensor) -> torch.Tensor:
    """Number of consecutive non-boundary tokens including the current position."""
    i = torch.arange(1, ids.size(1) + 1, device=ids.device)
    return i - torch.where(ids <= 1, i, 0).cummax(1).values


def lookup_ng(tables: dict, ids: torch.Tensor) -> tuple:
    """Look up integer counts on the table device. Do all floating math on the model."""
    dev = ids.device
    x = ids.to(tables["ng_ck3"].device)
    run = doc_run(x)
    nxt = F.pad(x[:, 1:], (0, 1))
    stats, entries = [], []
    for c in ORDERS:
        ck, cb, cs, pk, pa = (tables[f"ng_{name}{c}"] for name in ("ck", "cb", "cs", "pk", "pa"))
        if not ck.numel():
            stats.append(torch.zeros((*x.shape, 3), dtype=torch.int32, device=x.device))
            entries.append(None)
            continue
        h = ng_hash(x, c)
        j = torch.searchsorted(ck, h).clamp_max_(len(ck) - 1)
        valid = (run >= c) & (ck[j] == h)
        q = h | nxt
        p = torch.searchsorted(pk, q).clamp_max_(len(pk) - 1)
        hit = torch.where(valid & (pk[p] == q), pa[p], 0)
        stats.append(torch.stack((cb[j] * valid, cs[j] * valid, hit), -1))
        lo = torch.searchsorted(pk, h).flatten()
        hi = torch.searchsorted(pk, h | LOW, right=True).flatten()
        counts = (hi - lo) * valid.flatten()
        row = torch.repeat_interleave(counts)
        idx = torch.arange(row.numel(), device=x.device) + (lo - counts.cumsum(0) + counts)[row]
        entries.append((row.to(dev), (pk[idx] & LOW).to(dev), pa[idx].to(dev)))
    b, s, a = torch.stack(stats, -2).to(dev).float().unbind(-1)
    f = b > 0
    b = b.clamp_min(1)
    evidence = f * b.log1p() / 5
    past = torch.cat((a / b, evidence), -1)
    past = F.pad(past[:, :-1], (0, 0, 1, 0)) * (ids > 1).unsqueeze(-1)
    i = torch.arange(ids.size(1), device=dev)
    pos = i - torch.where(ids <= 1, i, 0).cummax(1).values
    features = torch.cat((pos.float().log1p().unsqueeze(-1) / 7, f, evidence, s / b, past), -1)
    return features, f, b, s / b, entries


class ConcordanceExact(nn.Module):
    def __init__(self, d: int, branches: int):
        super().__init__()
        self.proj = nn.Linear(d, 32, bias=False)
        self.net = nn.Sequential(nn.Linear(32 + branches + 26, 64), nn.SiLU(), nn.Linear(64, 6))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.fill_(-2)
            self.net[-1].bias[0] = 2

    def forward(self, lp: torch.Tensor, h: torch.Tensor, copy: torch.Tensor, lookup: tuple) -> torch.Tensor:
        features, available, b, frac, entries = lookup
        hn = F.rms_norm(h.float(), (h.size(-1),), eps=1e-6)
        raw = self.net(torch.cat((F.silu(self.proj(hn)), copy.float(), features), -1))
        w = raw.masked_fill(F.pad(~available, (1, 0)), -torch.inf).softmax(-1)
        net = w[..., 0] + (w[..., 1:] * (1 - frac)).sum(-1)
        p = (lp.exp() * net.unsqueeze(-1)).flatten(0, 1)
        # Within each order (row, token) is unique, so accumulation order is fixed.
        for j, entry in enumerate(entries):
            if entry is not None:
                row, tok, count = entry
                add = (w[..., j + 1] / b[..., j]).reshape(-1)[row] * count
                p[row, tok] = p[row, tok] + add
        return p.view_as(lp).clamp_min(1e-35).log()


# BUILD
from collections import Counter


def build_ngram(rows: torch.Tensor, device: str, chunk: int = 25000) -> dict:
    """Chunk hash generation, then sort globally so chunk singletons can combine."""
    result = {}
    for c in ORDERS:
        pairs = []
        for batch in rows.split(chunk):
            x = batch.to(device)
            valid = doc_run(x)[:, 1:] > c
            pairs.append((ng_hash(x[:, :-1], c) | x[:, 1:])[valid])
        keys = torch.cat(pairs).sort().values
        del pairs
        # The context count includes continuations that will be pruned.
        ck, cb = torch.unique_consecutive(keys & ~LOW, return_counts=True)
        pk, pa = torch.unique_consecutive(keys, return_counts=True)
        del keys
        keep = pa >= 2
        pk, pa = pk[keep], pa[keep].int()
        ctx, inv = torch.unique_consecutive(pk & ~LOW, return_inverse=True)
        total = torch.zeros_like(ctx).index_add_(0, inv, pa.long())
        b = cb[torch.searchsorted(ck, ctx)]
        result.update({f"ng_ck{c}": ctx.cpu(), f"ng_cb{c}": b.int().cpu(),
                       f"ng_cs{c}": total.minimum(b).int().cpu(), f"ng_pk{c}": pk.cpu(),
                       f"ng_pa{c}": pa.cpu()})
        del ck, cb, pk, pa, inv, ctx, keep, b, total
    return result


def reference_ngram(rows: torch.Tensor) -> dict:
    """Independent scalar oracle for small fixtures."""
    mask = (1 << 64) - 1
    out = {}
    for c in ORDERS:
        contexts, pairs, stored = Counter(), Counter(), Counter()
        for row in rows.tolist():
            for i in range(len(row) - c):
                gram = row[i:i + c + 1]
                if min(gram) <= 1:
                    continue
                h = c
                for token in gram[:-1]:
                    h = (h * POLY + token + 1) & mask
                for shift, factor in ((30, M1), (27, M2), (31, 1)):
                    h = ((h ^ (h >> shift)) * factor) & mask
                key = (h & ~LOW) - (1 << 63)
                contexts[key] += 1
                pairs[key | gram[-1]] += 1
        pk = sorted(k for k, n in pairs.items() if n >= 2)
        for k in pk:
            stored[k & ~LOW] += pairs[k]
        ck = sorted(stored)
        for name, vals in (("ck", ck), ("cb", [contexts[k] for k in ck]), ("cs", [stored[k] for k in ck]),
                           ("pk", pk), ("pa", [pairs[k] for k in pk])):
            out[f"ng_{name}{c}"] = torch.tensor(vals, dtype=torch.long if name.endswith("k") else torch.int32)
    return out
