"""Experimental, parameter-free output head. Paste into the reviewed HF model module.

Input: normalized log probabilities or logits [B,T,V] and matching, unpadded
input IDs [B,T]. Output: normalized log probabilities [B,T,V]. Column t
predicts x[t+1]. The official evaluator uses prefix token 1. No persistent state.
"""
import torch


@torch.no_grad()
def prefix_calibrate(logits, ids, *, eos=1, mode="full", chunk=64):
    """Frozen Bayesian mixture over a window. Run on actual tokens, before right padding.

    Modes 'temp' and 'repeat' are diagnostics. 'full' is the only proposed treatment.
    Left-padded inputs must first be sliced into valid rows by the caller.
    """
    if logits.ndim != 3 or logits.shape[:2] != ids.shape or ids.shape[1] == 0:
        raise ValueError("Expected logits [B,T,V] and matching non-empty ids [B,T]")
    if mode not in ("full", "repeat", "temp") or chunk < 1:
        raise ValueError("Bad calibration mode or chunk size")
    # (inverse temperature, additive log odds for an already seen token)
    settings = [(1., 0.)]
    if mode in ("full", "temp"):
        settings += [(0.94, 0.), (1.06, 0.)]
    if mode in ("full", "repeat"):
        settings += [(1., -0.40), (1., 0.40)]
    prior = logits.new_tensor([0.5] + [0.5 / (len(settings) - 1)] *
                              (len(settings) - 1), dtype=torch.float64).log()
    b, t, v = logits.shape
    last = torch.zeros((b, v), device=ids.device, dtype=torch.int32)
    pos = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32).expand(b, -1)
    reset = ids.eq(eos)
    boundary = torch.where(reset, pos, 0).cummax(1).values
    acc = prior.new_zeros((b, len(settings)))
    out = torch.empty_like(logits, dtype=torch.float32)
    for lo in range(0, t, chunk):
        hi = min(t, lo + chunk)
        x = ids[:, lo:hi].long()
        # Last appearance through current position, ignoring everything up to EOS.
        visits = last[:, None, :].expand(-1, hi - lo, -1).clone()
        visits.scatter_(2, x[..., None], pos[:, lo:hi, None])
        # cummax returns large int64 indices. Bound temporary storage by chunk.
        visits = visits.cummax(1).values
        last = visits[:, -1].clone()
        seen = (visits > boundary[:, lo:hi, None]).float()
        lp = logits[:, lo:hi].float().log_softmax(-1)
        experts = [(lp * beta + shift * seen).log_softmax(-1) for beta, shift in settings]
        # Score the prediction at k only if the next token is already present
        # at k+1. Shift evidence forward once, never use it at position k.
        nxt = ids[:, lo+1:min(hi+1, t)].long()
        scores = torch.stack([e[:, :nxt.size(1)].gather(-1, nxt[..., None]).squeeze(-1)
                              for e in experts], -1).double()
        # Prefix sums include the update from the preceding chunk. Subtract
        # all accumulated scores up to and including the last reset.
        sums = torch.cat([acc[:, None], scores], 1).cumsum(1)
        here = sums[:, :hi-lo]
        idx = torch.where(reset[:, lo:hi], pos[:, lo:hi] - lo, 0).cummax(1).values.long()
        base = torch.cat([acc.new_zeros((b, 1, len(settings))), here], 1)
        history = here - base.gather(1, idx[..., None].expand(-1, -1, len(settings)))
        weights = (history + prior).softmax(-1).float()
        if hi < t:
            acc = history[:, -1] + scores[:, -1]
        mixture = torch.zeros_like(lp)
        for k, e in enumerate(experts):
            mixture.addcmul_(weights[..., k:k+1], e.exp())
        out[:, lo:hi] = mixture.clamp_min(1e-30).log().log_softmax(-1)
    return out
