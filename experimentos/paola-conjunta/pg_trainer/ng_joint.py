"""Joint n-gram memory for GolfoUltra v8 (Paola-Golfo, own code, Apache-2.0).

The exact n-gram memory of pg_posthoc/ngram_memory.py (orders 3..7, the #267 convention) is trained TOGETHER with the
network instead of only after it, as in #267: every micro-batch reads count tables built only from rows the network
already saw, never from the rows of its own tranche of 62,400 rows:
  first pass, tranche k (rows [62400k, 62400(k+1))): S_k = rows [0, 62400k)        (tranche 0: no memory)
  second pass, tranche k:                          L_k = the 500,000 rows minus tranche k
The gate is the same ConcordanceExact module the post-hoc package uses (gates["ng"]), so the exported weights go
straight into the unchanged inference code. Loss per target: (1 - a) * NLL(mixture) + a * NLL(network), a = 0.5.
Tables are built with the same build_ngram and read with the same hash/lookup as inference (see test_ng_joint.py).
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pg_posthoc"))
from ngram_memory import ORDERS, ConcordanceExact, build_ngram, doc_run, lookup_ng, ng_hash  # noqa: E402
from phrase_memory import Gate as PhraseGate, build_phrase, lookup_phrase, phrase_pack  # noqa: E402,F401

TRAMO = 62_400
N_DISTINCT = 500_000
N_FEATURES = 26


def table_name(g: int, tramo: int = TRAMO, n: int = N_DISTINCT):
    """Table set for global (run) row g: None (tranche 0 of the first pass), 'S<k>' or 'L<k>'."""
    ep, r = divmod(g, n)
    ch = r // tramo
    if ep == 0:
        return None if ch == 0 else f"S{ch}"
    assert ep == 1, "the joint memory supports one repeat pass"
    return f"L{ch}"


def table_ranges(name: str, tramo: int = TRAMO, n: int = N_DISTINCT) -> list:
    k = int(name[1:])
    if name[0] == "S":
        return [(0, min(n, tramo * k))]
    a, b = tramo * k, min(n, tramo * (k + 1))
    return [r for r in ((0, a), (b, n)) if r[1] > r[0]]


@torch.no_grad()
def train_lookup(tables: dict, x: torch.Tensor, y: torch.Tensor) -> tuple:
    """lookup_ng (ngram_memory.py) with explicit targets y (the last target is not in x) and without the full
    continuation lists. Returns (features [B,T,26], available [B,T,5], b, frac, a): the same features, availability,
    context counts and S/B that inference computes for these ids, plus a = stored count of (context, y)."""
    run = doc_run(x)
    stats = []
    for c in ORDERS:
        ck, cb, cs, pk, pa = (tables[f"ng_{name}{c}"] for name in ("ck", "cb", "cs", "pk", "pa"))
        if not ck.numel():
            stats.append(torch.zeros((*x.shape, 3), dtype=torch.int32, device=x.device))
            continue
        h = ng_hash(x, c)
        j = torch.searchsorted(ck, h).clamp_max_(len(ck) - 1)
        valid = (run >= c) & (ck[j] == h)
        q = h | y.long()
        p = torch.searchsorted(pk, q).clamp_max_(len(pk) - 1)
        hit = torch.where(valid & (pk[p] == q), pa[p], 0)
        stats.append(torch.stack((cb[j] * valid, cs[j] * valid, hit), -1))
    b, s, a = torch.stack(stats, -2).float().unbind(-1)
    f = b > 0
    b = b.clamp_min(1)
    evidence = f * b.log1p() / 5
    # inference reads a at t - 1 from the input token x[t] = y[t - 1]: identical
    past = torch.cat((a / b, evidence), -1)
    past = F.pad(past[:, :-1], (0, 0, 1, 0)) * (x > 1).unsqueeze(-1)
    i = torch.arange(x.size(1), device=x.device)
    pos = i - torch.where(x <= 1, i, 0).cummax(1).values
    features = torch.cat((pos.float().log1p().unsqueeze(-1) / 7, f, evidence, s / b, past), -1)
    return features, f, b, s / b, a


def empty_lookup(x: torch.Tensor) -> tuple:
    """No table (first tranche): nothing available, the gate puts all its weight on the network."""
    B, T = x.shape
    k = len(ORDERS)
    z = torch.zeros((B, T, k), device=x.device)
    return torch.zeros((B, T, N_FEATURES), device=x.device), z.bool(), z + 1.0, z.clone(), z.clone()


def joint_mix_nll(gate: ConcordanceExact, nll: torch.Tensor, hn: torch.Tensor, branch_w: torch.Tensor,
                  look: tuple, return_use: bool = False):
    """-log of the ConcordanceExact mixture at the target: p = p_net(y) * net + sum_c w_c a_c / b_c.
    With return_use, also the probability mass the gate moves to the memory (1 - coef), detached."""
    features, available, b, frac, a = look
    hf = F.rms_norm(hn.float(), (hn.size(-1),), eps=1e-6)
    raw = gate.net(torch.cat((F.silu(gate.proj(hf)), branch_w.float(), features), -1)).float()
    w = raw.masked_fill(F.pad(~available, (1, 0)), -torch.inf).softmax(-1)
    coef = w[..., 0] + (w[..., 1:] * (1 - frac)).sum(-1)
    qs = (w[..., 1:] * a / b).sum(-1)
    out = -torch.logaddexp(-nll.float() + coef.clamp_min(1e-30).log(), qs.clamp_min(1e-30).log())
    return (out, (1 - coef).detach()) if return_use else out


@torch.compiler.disable
def phrase_mix_nll(ng_gate: ConcordanceExact, phrase_gate: PhraseGate, lp: torch.Tensor, hn: torch.Tensor,
                   branch_w: torch.Tensor, look: dict, ids: torch.Tensor, targets: torch.Tensor) -> tuple:
    """[memoria de frases conjunta] The inference stack of the post-hoc package (hf_wrapper.py.inc,
    GolfoUltraForCausalLM.stack) on the training tables, before the BPE penalty: the n-gram gate mixes the full
    distribution, then the phrase gate works on that mixture. The phrase features are computed from the detached
    mixture (as in fit_posthoc_v9), the phrase gate's distribution keeps the gradient to both the network and the
    n-gram gate. Runs eagerly (variable-length continuation lists). Returns (-log p(target) [B,T], memory mass)."""
    ng_lp = ng_gate(lp, hn, branch_w, look["ng"])
    pack = phrase_pack(ids, ng_lp.detach(), look["phrase"], look["n"])
    final = phrase_gate(ng_lp, pack)
    out = -final.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():  # the probability mass the n-gram gate moves to the memory, as in joint_mix_nll
        features, available, b, frac, _ = look["ng"]
        hf = F.rms_norm(hn.float(), (hn.size(-1),), eps=1e-6)
        raw = ng_gate.net(torch.cat((F.silu(ng_gate.proj(hf)), branch_w.float(), features), -1)).float()
        w = raw.masked_fill(F.pad(~available, (1, 0)), -torch.inf).softmax(-1)
        use = 1 - (w[..., 0] + (w[..., 1:] * (1 - frac)).sum(-1))
    return out, use


class JointTables:
    """Builds the S_k / L_k tables on the training device when a micro-batch first needs them (one set resident).
    phrase=True also builds the phrase index (build_phrase) of the same rows and returns the inference lookups."""

    def __init__(self, np_tokens: np.ndarray, device, tramo: int = TRAMO, n: int = N_DISTINCT, log=print,
                 phrase: bool = False, bits: int = 25):
        assert np_tokens.shape[0] == n, "the joint memory reads the 500,000 distinct rows"
        self.tok, self.device, self.tramo, self.n, self.log = np_tokens, device, tramo, n, log
        self.phrase, self.bits, self.width = phrase, bits, int(np_tokens.shape[1])
        self.name, self.tabs, self.built = None, None, []

    def _build(self, name: str) -> dict:
        import time
        t0 = time.time()
        rows = torch.from_numpy(
            np.concatenate([self.tok[a:b] for a, b in table_ranges(name, self.tramo, self.n)]).astype(np.int16))
        tabs = build_ngram(rows, str(self.device))
        if self.phrase:
            tabs.update(build_phrase(rows, str(self.device), self.bits))
        tabs = {k: v.to(self.device) for k, v in tabs.items()}
        info = {"tabla": name, "filas": int(rows.shape[0]), "rangos": table_ranges(name, self.tramo, self.n),
                "segundos": round(time.time() - t0, 1),
                "pares": {c: int(tabs[f"ng_pk{c}"].numel()) for c in ORDERS}}
        if self.phrase:
            info["frases"] = int(tabs["position"].numel())
        self.built.append(info)
        self.log(f"[memoria] {info}")
        return tabs

    @torch.no_grad()
    def lookup(self, x: torch.Tensor, y: torch.Tensor, g0: int):
        name = table_name(g0, self.tramo, self.n)
        assert table_name(g0 + x.size(0) - 1, self.tramo, self.n) == name, \
            f"micro-batch {g0}..{g0 + x.size(0) - 1} crosses a tranche boundary"
        if name is None:
            return {"ng": None} if self.phrase else empty_lookup(x)
        if name != self.name:
            self.tabs = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.tabs, self.name = self._build(name), name
        if self.phrase:
            return {"ng": lookup_ng(self.tabs, x), "phrase": lookup_phrase(self.tabs, x, self.width),
                    "n": int(self.tabs["position"].numel())}
        return train_lookup(self.tabs, x, y)
