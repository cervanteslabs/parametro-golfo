# =====================================================================================================
# Inference extensions for joint-ns5-v1 (Apache-2.0):
# - Optional Baciyelmo v2 phrase & lexical memory (P), ported from #275 (EduardGilM) / #264-#265 (fj-blanco)
# - Optional parameter-free causal prefix calibration (C), from minigolfo_handoff/prefix_calibration.py
# - Optional row-isolated fixed-window FP32 eval dispatch for strict batch invariance (#275)
# Plain checkpoints with all switches disabled reproduce Gen27W7NGJForCausalLM (#267) identically.
# =====================================================================================================

_PHRASE_LENGTHS = (4, 5, 7, 11, 19)
_PHRASE_SHIFTS = (24, 21, 18, 16, 14)


def _ng_mix64(h: torch.Tensor) -> torch.Tensor:
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    return h ^ _ng_shr(h, 31)


def phrase_keys(ids: torch.Tensor):
    """Top 50 bits of the unsigned Baciyelmo v2 key, held in signed int64."""
    at = torch.arange(ids.size(1), device=ids.device)
    age = at - torch.where(ids <= 1, at, -1).cummax(1).values
    h = torch.zeros_like(ids)
    keys = torch.zeros_like(ids)
    high = 64
    for size in range(1, min(ids.size(1), _PHRASE_LENGTHS[-1]) + 1):
        x = F.pad(ids[:, : ids.size(1) - size + 1], (size - 1, 0))
        h = h * 1_000_003 + x + 1
        if size in _PHRASE_LENGTHS:
            low = _PHRASE_SHIFTS[_PHRASE_LENGTHS.index(size)]
            field = _ng_shr(_ng_mix64(h), 64 - (high - low)) << low
            keys |= torch.where(age >= size, field, 0)
            high = low
    return keys, age


def _intervals(starts: torch.Tensor, counts: torch.Tensor):
    """Enumerate indices in disjoint output rows, including zero-length rows."""
    counts = counts.reshape(-1)
    rows = torch.arange(counts.numel(), device=counts.device).repeat_interleave(counts)
    index = (starts.reshape(-1) + counts - counts.cumsum(0))[rows]
    return rows, index + torch.arange(rows.numel(), device=rows.device)


def phrase_matches(ids: torch.Tensor, table: torch.Tensor, pivot: int):
    """Search the longest suffix and coalesce repeated continuations before scatter."""
    keys, age = phrase_keys(ids)
    masks = ids.new_tensor([(1 << shift) - 1 for shift in _PHRASE_SHIFTS])
    lo, hi = keys[..., None] & ~masks, keys[..., None] | masks

    def locate(values, right):
        first = torch.searchsorted(table[:pivot], values, right=right)
        last = torch.searchsorted(table[pivot:], values, right=right)
        return torch.where(values < 0, last + pivot, first)

    starts = locate(lo, False)
    sizes = locate(hi, True) - starts
    hit = (sizes > 0) & (age[..., None] >= ids.new_tensor(_PHRASE_LENGTHS))
    depth = (hit.long() * ids.new_tensor([1, 2, 3, 4, 5])).amax(-1)
    col = (depth - 1).clamp_min(0).unsqueeze(-1)
    counts = sizes.gather(-1, col).squeeze(-1)
    counts = torch.where((depth > 0) & (counts <= 128), counts, 0)
    depth = torch.where(counts > 0, depth, 0)
    rows, ix = _intervals(starts.gather(-1, col).squeeze(-1), counts)
    pairs = (rows << 14) | (table[ix] & _NG_LOW)
    pairs, freq = torch.unique(pairs, return_counts=True)
    return depth, counts, pairs >> 14, pairs & _NG_LOW, freq


def lexical_probs(probs: torch.Tensor, ids: torch.Tensor, edges: torch.Tensor,
                  flags: torch.Tensor, bpe: torch.Tensor) -> torch.Tensor:
    """Apply the BPE mask and the frozen continuation dictionary of #264."""
    vocab = probs.size(-1)
    apostrophe, letters, more = flags.bool()
    safe = (ids > 1) & ~apostrophe[ids]
    allowed = torch.zeros_like(safe)
    allowed[:, 2:] = safe[:, :-2] & safe[:, 1:-1] & (ids[:, 2:] > 1)
    bits = bpe.new_tensor([128, 64, 32, 16, 8, 4, 2, 1])
    blocked = (bpe[ids].unsqueeze(-1) & bits).flatten(2)[..., :vocab].bool()
    q = torch.where(blocked & allowed.unsqueeze(-1), probs / 256, probs)

    cur = torch.where(letters[ids], ids, 0)
    key = cur
    for _ in range(3):
        prev = F.pad(key[:, :-1], (1, 0))
        key = torch.where(more[ids], (prev << 14) + cur, cur)
    key = torch.where(key < (1 << 42), key, 0).flatten()
    start = torch.searchsorted(edges, key << 14)
    end = torch.searchsorted(edges, (key + 1) << 14)
    row, index = _intervals(start, end - start)
    tokens = edges[index] & _NG_LOW
    stops = torch.zeros_like(key, dtype=torch.bool)
    stops[row[tokens == 0]] = True
    seen = stops[:, None] & ~more[None, :]
    continuing = tokens > 0
    seen[row[continuing], tokens[continuing]] = True
    q = torch.where(seen.view_as(q), 1.65 * q, q)
    return q / q.sum(-1, keepdim=True)


def quote_weights(ids: torch.Tensor, depth: torch.Tensor, counts: torch.Tensor,
                  observed: torch.Tensor, hits: torch.Tensor) -> torch.Tensor:
    """Probability of following a phrase, marginalized over two causal hypotheses."""
    if observed.shape != ids[:, 1:].shape or hits.shape != observed.shape:
        raise ValueError("Expected exactly the visible transitions")
    start = (0.0, 0.005, 0.014, 0.055, 0.17, 0.34)
    events = torch.stack((ids, depth, counts, F.pad(observed.double(), (0, 1)), F.pad(hits, (0, 1))), -1)
    result = []
    for sequence in events.detach().tolist():
        state = log_odds = 0.0
        row = []
        for t, (token, level, n, prob, count) in enumerate(sequence):
            if token <= 1:
                state = log_odds = 0.0
            onset = start[int(level)] / max(n, 1) ** 0.25
            rate = onset + 0.94 * (1 - onset) * state if n else 0.0
            z = math.exp(-abs(log_odds))
            posterior = (1.0 if log_odds >= 0 else z) / (1.0 + z)
            row.append(rate * posterior)
            if t + 1 < len(sequence) and sequence[t + 1][0] > 1:
                mass = rate * count / max(n, 1)
                proposal = max(mass + (1 - rate) * prob, 1e-100)
                state = mass / proposal
                log_odds += math.log(proposal / max(prob, 1e-100))
        result.append(row)
    return observed.new_tensor(result, dtype=torch.float64)


def phrase_probs(probs: torch.Tensor, ids: torch.Tensor, table: torch.Tensor, pivot: int,
                 edges: torch.Tensor, flags: torch.Tensor, bpe: torch.Tensor) -> torch.Tensor:
    q = lexical_probs(probs, ids, edges, flags, bpe)
    depth, counts, rows, tokens, freq = phrase_matches(ids, table, pivot)
    observed = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    seen = F.pad(ids[:, 1:], (0, 1)).reshape(-1)[rows] == tokens
    hits = torch.zeros_like(ids).flatten()
    hits[rows[seen]] = freq[seen]
    rate = quote_weights(ids, depth, counts, observed, hits.view_as(ids)[:, :-1])
    out = q * (1 - rate).to(q.dtype).unsqueeze(-1)
    flat = out.view(-1, q.size(-1))
    add = rate.flatten()[rows] * freq / counts.flatten()[rows]
    flat[rows, tokens] = flat[rows, tokens] + add.to(flat.dtype)
    return out


@torch.no_grad()
def prefix_calibrate(logits: torch.Tensor, ids: torch.Tensor, *, eos: int = 1,
                     mode: str = "full", chunk: int = 64) -> torch.Tensor:
    """Frozen Bayesian mixture over a window. Run on actual tokens, before right padding."""
    if logits.ndim != 3 or logits.shape[:2] != ids.shape or ids.shape[1] == 0:
        raise ValueError("Expected logits [B,T,V] and matching non-empty ids [B,T]")
    if mode not in ("full", "repeat", "temp") or chunk < 1:
        raise ValueError("Bad calibration mode or chunk size")
    settings = [(1.0, 0.0)]
    if mode in ("full", "temp"):
        settings += [(0.94, 0.0), (1.06, 0.0)]
    if mode in ("full", "repeat"):
        settings += [(1.0, -0.40), (1.0, 0.40)]
    prior = logits.new_tensor(
        [0.5] + [0.5 / (len(settings) - 1)] * (len(settings) - 1), dtype=torch.float64
    ).log()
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
        visits = last[:, None, :].expand(-1, hi - lo, -1).clone()
        visits.scatter_(2, x[..., None], pos[:, lo:hi, None])
        visits = visits.cummax(1).values
        last = visits[:, -1].clone()
        seen = (visits > boundary[:, lo:hi, None]).float()
        lp = logits[:, lo:hi].float().log_softmax(-1)
        experts = [(lp * beta + shift * seen).log_softmax(-1) for beta, shift in settings]
        nxt = ids[:, lo + 1 : min(hi + 1, t)].long()
        scores = torch.stack(
            [e[:, : nxt.size(1)].gather(-1, nxt[..., None]).squeeze(-1) for e in experts], -1
        ).double()
        sums = torch.cat([acc[:, None], scores], 1).cumsum(1)
        here = sums[:, : hi - lo]
        idx = torch.where(reset[:, lo:hi], pos[:, lo:hi] - lo, 0).cummax(1).values.long()
        base = torch.cat([acc.new_zeros((b, 1, len(settings))), here], 1)
        history = here - base.gather(1, idx[..., None].expand(-1, -1, len(settings)))
        weights = (history + prior).softmax(-1).float()
        if hi < t:
            acc = history[:, -1] + scores[:, -1]
        mixture = torch.zeros_like(lp)
        for k, e in enumerate(experts):
            mixture.addcmul_(weights[..., k : k + 1], e.exp())
        out[:, lo:hi] = mixture.clamp_min(1e-30).log().log_softmax(-1)
    return out


class Gen27W7NGJPlusConfig(Gen27W7NGJConfig):
    model_type = "gen27_w7_golfo_ngj_plus"

    def __init__(
        self,
        use_phrase_memory: bool = False,
        br_records: int = 0,
        br_edges: int = 0,
        br_pivot: int = 0,
        br_rows: int = 0,
        br_source: str | None = None,
        br_sha256: str | None = None,
        use_prefix_calibration: bool = False,
        prefix_calibration_mode: str = "full",
        final_weight_average: list[float] | None = None,
        eval_row_isolated: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_phrase_memory = bool(use_phrase_memory)
        self.br_records = int(br_records)
        self.br_edges = int(br_edges)
        self.br_pivot = int(br_pivot)
        self.br_rows = int(br_rows)
        self.br_source = br_source
        self.br_sha256 = br_sha256
        self.use_prefix_calibration = bool(use_prefix_calibration)
        self.prefix_calibration_mode = str(prefix_calibration_mode)
        self.final_weight_average = final_weight_average
        self.eval_row_isolated = bool(eval_row_isolated)


class Gen27W7NGJPlusForCausalLM(Gen27W7NGJForCausalLM):
    config_class = Gen27W7NGJPlusConfig

    def __init__(self, config: Gen27W7NGJPlusConfig):
        super().__init__(config)
        if config.use_phrase_memory or config.br_records > 0:
            self.register_buffer("br_index", torch.zeros(config.br_records, dtype=torch.int64))
            self.register_buffer("br_edges", torch.zeros(config.br_edges, dtype=torch.int64))
            self.register_buffer(
                "br_bpe", torch.zeros(config.vocab_size, (config.vocab_size + 7) // 8, dtype=torch.uint8)
            )
            self.register_buffer("br_flags", torch.zeros(3, config.vocab_size, dtype=torch.uint8))

    def _ng_tabs(self):
        return {n: b for n, b in self.named_buffers() if n.startswith("ng_")}

    def _predict_ngj(self, input_ids: torch.Tensor) -> torch.Tensor:
        lp, x_final, mix = w7_dist_full(self, input_ids)
        lp = lp.float()
        tabs = self._ng_tabs()
        if tabs:
            (f, B, S, _), hs = ng_feats(tabs, self.ng_orders, input_ids)
            w = self.ng_gate(f, B, S, x_final, mix)
            b, t, V = lp.shape
            p = lp.exp()
            coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(-1)
            out = p * coef[..., None]
            flat = out.view(b * t, V)
            for i, o in enumerate(self.ng_orders):
                pk, pa = tabs[f"ng_pk{o}"], tabs[f"ng_pa{o}"]
                h, fi = hs[i], f[..., i]
                lo = torch.searchsorted(pk, h)
                hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
                n = torch.where(fi, hi - lo, 0).flatten()
                tot = int(n.sum())
                if tot == 0:
                    continue
                rows = torch.repeat_interleave(torch.arange(b * t, device=input_ids.device), n)
                start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                idx = lo.flatten()[rows] + (torch.arange(tot, device=input_ids.device) - start)
                tok = pk[idx] & _NG_LOW
                val = pa[idx].float() * (w[..., 1 + i] / B[..., i]).flatten()[rows]
                flat.index_put_((rows, tok), val, accumulate=True)
            lp = out.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        if getattr(self.config, "use_phrase_memory", False):
            probs = phrase_probs(
                lp.exp(),
                input_ids,
                self.br_index,
                int(getattr(self.config, "br_pivot", 0)),
                self.br_edges,
                self.br_flags,
                self.br_bpe,
            )
            lp = probs.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        return lp

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        length = input_ids.size(1)
        window = self.config.max_position_embeddings
        if not 0 < length <= window:
            raise ValueError(f"Expected 1..{window} input tokens, got {length}")
        if (not self.training) and getattr(self.config, "eval_row_isolated", False):
            rows = []
            for row in input_ids.split(1):
                orig = row.contiguous()
                padded = (
                    F.pad(orig, (0, window - length), value=self.config.eos_token_id)
                    if length < window
                    else orig
                )
                lp_row = self._predict_ngj(padded)[:, :length]
                if getattr(self.config, "use_prefix_calibration", False):
                    lp_row = prefix_calibrate(
                        lp_row,
                        orig,
                        eos=self.config.eos_token_id,
                        mode=getattr(self.config, "prefix_calibration_mode", "full"),
                    )
                rows.append(lp_row)
            lp = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
        else:
            lp = self._predict_ngj(input_ids)
            if getattr(self.config, "use_prefix_calibration", False):
                lp = prefix_calibrate(
                    lp,
                    input_ids,
                    eos=self.config.eos_token_id,
                    mode=getattr(self.config, "prefix_calibration_mode", "full"),
                )
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


Gen27W7NGJPlusConfig.register_for_auto_class()
Gen27W7NGJPlusForCausalLM.register_for_auto_class("AutoModelForCausalLM")
