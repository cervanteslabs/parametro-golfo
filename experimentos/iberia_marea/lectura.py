"""Causal scores for a frozen concordance and a ByteLevel word graph."""
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def word_keys(x, ids, inner):
    h = ids[x]
    k = h.clone()
    ok = h.ne(0) & inner[x]
    for i in range(1, 4):
        prev = F.pad(x, (i, 0), value=0)[:, :x.size(1)]
        ok = ok & ids[prev].ne(0)
        if i <= 2:
            k = k | ((ids[prev] * ok.long()) << (14 * i))
        else:
            k = k | (ok.long() << 42)
        ok = ok & inner[prev]
    return k


def attested(x, lex, limit):
    """Fixed-cap sparse representation of word edges. Token zero denotes a stop."""
    keys, ends = lex["lex_keys"], lex["lex_ends"]
    k = word_keys(x, lex["lex_id"], lex["lex_inner"])
    ix = torch.searchsorted(keys, k).clamp_max(keys.numel()-1)
    right = ends[ix].long()
    left = torch.where(ix == 0, 0, ends[(ix-1).clamp_min(0)].long())
    offsets = left[..., None] + torch.arange(limit, device=x.device)
    valid = (keys[ix] == k)[..., None] & (offsets < right[..., None])
    take = torch.where(valid, offsets, 0)
    symbols = lex["lex_values"][take].long()
    counts = lex["lex_counts"][take].float() * valid.float()
    return symbols, counts


def forbidden(x, lex):
    packed = lex["forbid"][x]
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((packed[..., None] >> shifts) & 1).reshape(*x.shape, -1).bool()


def spelling(x, lex, cap=256, floor=1., exponent=0.):
    """Additive bonuses up to a row-wise constant. No target is consulted."""
    ids, counts = attested(x, lex, cap)
    bonus = (counts >= floor).float()
    if exponent:
        bonus = bonus * ((counts.log1p()/4.).clamp_max(1.) ** exponent)
    stop = torch.where(ids[..., 0] == 0, bonus[..., 0], 0.)
    dense = -stop[..., None] * lex["lex_inner"].float()
    dense.scatter_add_(-1, ids, torch.where(ids > 0, bonus, 0.))
    return dense


def past_weights(x, evidence, prior, power):
    """The posterior at t depends only on observed losses up to t-1.

    A row starts fresh. EOS also starts a fresh segment. Centering against
    the first code cancels terms common to all candidates in the softmax.
    """
    centered = evidence - evidence[..., :1]
    past = F.pad(centered[:, :-1].double().cumsum(1), (0, 0, 1, 0))
    pos = torch.arange(x.size(1), device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    past = past - past.gather(1, starts[..., None].expand_as(past))
    return (power * past + past.new_tensor(prior).log()).softmax(-1).float()


def seen_tokens(x, base):
    """Binary occurrence, counting only j after the separator and j <= t."""
    t = x.size(1)
    pos = torch.arange(t, device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    visible = (pos[None,None,:] <= pos[:,None]) & (pos[None,None,:] > starts[...,None])
    result = torch.zeros_like(base)
    return result.scatter_add_(-1, x[:,None].expand(-1,t,-1), visible.float()).clamp_max_(1.)


def domain_table(hist):
    """Eight fixed training histograms plus one neutral column."""
    total = hist.float().sum(0) + 1.
    general = total / total.sum()
    smooth = hist.float() + 10000. * general
    ratio = (smooth / smooth.sum(-1, keepdim=True)).log() - general.log()
    return torch.cat([torch.zeros_like(ratio[:1]), ratio.clamp(-4., 4.)], 0).T.contiguous()


def read_text(x, parts, lex, profile):
    """One finite mixture. The candidate scores are normalized over the vocabulary.

    Code is evaluated in two passes so the full product of candidate axes
    never needs to be stored for every token and vocabulary entry at once.
    """
    # (memory scale, direct copy, indirect copy, word bonus, prior)
    bank = [
        (1.0, 1.0, 1.0, 0.5, 0.3),
        (0.5, 1.0, 1.0, 0.5, 0.2),
        (0.5, 0.5, 1.0, 0.5, 0.15),
        (0.5, 1.0, 0.5, 0.5, 0.1),
        (1.0, 1.0, 1.0, 0.0, 0.05),
        (1.0, 1.0, 1.0, 1.0, 0.05),
        (0.25, 1.0, 1.0, 0.5, 0.1),
        (0.5, 0.5, 0.5, 0.5, 0.05),
    ]
    if profile != "low_r0.4":
        raise ValueError("Unsupported text profile")
    temperatures = [(0.9, 0.1), (0.95, 0.2), (1.0, 0.4), (1.05, 0.2), (1.1, 0.1)]
    domain_prior = [.5] + [.5/8]*8
    seen_prior = [.65, .35]
    rate = 0.4
    domain = domain_table(lex["hist"]) * .075
    tilt = domain.exp()
    # We model continuation inside a text. Keep a finite probability on
    # separators and invalid byte boundaries, even when they are unlikely.
    boundary = forbidden(x, lex).float().mul_(-5.545177444479562)
    boundary[..., :2] = -5.545177444479562
    bonus = spelling(x, lex)
    base, direct, following, memory = parts
    seen = seen_tokens(x, base)
    delta = 0.16183424272828312  # exp(.15) - 1
    # Observations are collected only to score past codes. past_weights
    # drops the last column and delays these quantities by one position.
    observed = F.pad(x[:, 1:], (0, 1))
    seen_y = seen.gather(-1, observed[..., None])
    tilt_y = domain[observed]

    def logits(m, d, c, strength):
        p = base.add(memory, alpha=m).add_(direct, alpha=d).add_(following, alpha=c)
        return p.clamp_min_(1.e-30).log_().add_(boundary).add_(bonus, alpha=strength)

    prior = []
    likelihood = []
    normalizers = []
    for m, d, c, strength, weight in bank:
        z = logits(m, d, c, strength)
        for inverse, prior_t in temperatures:
            pp = (z * inverse).softmax(-1)
            norm = pp @ tilt
            updated = norm + delta * ((pp * seen) @ tilt)
            normalizers.append((norm, updated))
            raw = pp.gather(-1, observed[..., None]).clamp_min(1.e-35).log() + tilt_y
            likelihood.extend([raw - norm.log(), raw + .15*seen_y - updated.log()])
            prior.extend([weight * prior_t * a * b for a in seen_prior for b in domain_prior])
    weights = past_weights(x, torch.cat(likelihood, -1), prior, rate)
    result = torch.zeros_like(base)
    i = 0
    shift = 1. + delta * seen
    for m, d, c, strength, _ in bank:
        z = logits(m, d, c, strength)
        for inverse, _ in temperatures:
            pp = (z * inverse).softmax(-1)
            norm, updated = normalizers[i]
            w0, w1 = weights[..., 18*i:18*(i+1)].split(9, -1)
            correction = (w0 / norm) @ tilt.T
            correction.addcmul_(shift, (w1 / updated) @ tilt.T)
            result.addcmul_(pp, correction)
            i += 1
    result.clamp_min_(1.e-35).log_()
    return result - result.logsumexp(-1, keepdim=True)


class ReadoutMixin:
    """Inference-only extension of the trained model. No learned parameters."""

    def __init__(self, config):
        super().__init__(config)
        types = {"forbid": torch.uint8, "lex_id": torch.int64, "lex_inner": torch.bool,
                 "lex_keys": torch.int64, "lex_ends": torch.int32,
                 "lex_values": torch.int16, "lex_counts": torch.int32, "hist": torch.int64}
        if set(config.lexical_shapes) != set(types):
            raise ValueError("Incorrect word graph schema")
        for k, dtype in types.items():
            self.register_buffer(k, torch.empty(config.lexical_shapes[k], dtype=dtype))

    def row_distribution(self, x, neural_only):
        """FP32 sources, with double-precision accumulation of colliding votes.

        A token can be copied from multiple positions. The order of floating
        point atomic additions on a GPU is not fixed, so guard those three
        reductions before returning to FP32 for the normalized scores.
        """
        h, w_lm, mos, w_mos, pi, ptr, null, suffix, cont, branches = self.distributions(
            x, aux=False, use_grouped_mm=False
        )
        l1, z1, l2, z2 = self._compute_gen_logprobs_chunk(h, w_lm, mos, w_mos, pi)
        p = pi[..., :1] * l1.softmax(-1) + pi[..., 1:] * l2.softmax(-1)
        wg = branches[..., :1]
        direct = torch.zeros_like(ptr[:, 0])
        for i in range(4):
            wi = branches[..., 1+i:2+i]
            wg = wg + wi * null[:, i].unsqueeze(-1)
            if i < 3:
                direct = direct + wi * ptr[:, i]
        following = branches[..., 4:5] * ptr[:, 3]
        for j, weights in enumerate(suffix):
            following = following + branches[..., 5+j:6+j] * weights
        # A separate accumulation per source gives deterministic reductions
        # and lets the finite reader apply different strengths to each one.
        def collect(index, weight):
            bucket = torch.zeros_like(p, dtype=torch.float64)
            bucket.scatter_add_(-1, index, weight.double())
            return bucket.float()

        base = p * wg
        copied = collect(x[:, None].expand_as(direct), direct)
        continued = collect(cont[:, None].expand_as(following), following)
        if not neural_only:
            mem = self.memory
            n, support, proposed, votes, mask = lookup_memory(x, mem.keys, mem.ends, mem.values)
            observed = F.pad(x[:, 1:], (0, 1))
            hits = (mask & votes[..., None, :].eq(observed[..., None, None])).sum(-1)
            lp, obs_lp = proposal_and_observation(l1, z1, l2, z2, pi, proposed, observed).unbind(-1)
            history = previous_observations(x, hits, n, obs_lp)
            w = mem(x, h, branches, n, support, history, lp).exp()
            base.mul_(w[..., :1])
            copied.mul_(w[..., :1])
            continued.mul_(w[..., :1])
            weights = w[..., 1:] / n.float().clamp_min(1.)
            mass = (mask * weights[..., None]).sum(-2)
            memory = collect(votes, mass)
        else:
            memory = torch.zeros_like(base)
        return base, copied, continued, memory

    def forward(self, input_ids, labels=None, neural_only=False, **kwargs):
        length = input_ids.size(1)
        capacity = self.config.max_position_embeddings
        if not 0 < length <= capacity:
            raise ValueError("Input length outside the configured context window")
        lex = {k: getattr(self, k) for k in self.config.lexical_shapes}
        rows = []
        # A fixed shape avoids a change of GEMM tiling when another example
        # is batched or a prefix is shortened. All future positions, including
        # the added separators, are invisible to earlier predictions.
        for x in input_ids.split(1, dim=0):
            if length < capacity:
                x = F.pad(x, (0, capacity - length), value=self.config.eos_token_id)
            parts = self.row_distribution(x, neural_only)
            result = read_text(x, parts, lex, self.config.lexical_profile)
            rows.append(result[:, :length].contiguous())
            del parts, result
        logits = rows[0] if len(rows) == 1 else torch.cat(rows, 0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)),
                              labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)
