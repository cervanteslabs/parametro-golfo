

# =====================================================================================================
# Memoria de conteos de n-gramas sobre las filas de entreno (Paola-Golfo, codigo propio, Apache-2.0).
#
# Se anade a la salida de alberti-v4 / moe128 (codigo de Iznardo y Neorichi, arriba, sin cambios).
# Tablas: para cada orden c = 3..7, el numero de veces B que se vio cada contexto de c tokens en las filas de
# entreno y, para los pares (contexto, siguiente) vistos al menos 2 veces, su cuenta A. Una compuerta pequena
# (ajustada en filas de entreno que no estan en las tablas, nunca con el examen) reparte la probabilidad:
#   p = p_red * (w0 + sum_c w_c (1 - S_c/B_c)) + sum_c w_c A_c/B_c
# donde S_c es la suma de las A guardadas del contexto. Suma 1 por construccion. Estrictamente causal: solo usa
# ids[..t] y las tablas fijas del checkpoint.
# =====================================================================================================
_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_SIGN = -(1 << 63)


def _ng_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def ng_hash(ids: torch.Tensor, c: int) -> torch.Tensor:
    """Clave del contexto de c tokens que acaba en t (ids[t-c+1..t]); valida para t >= c-1."""
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c)
    for k in range(c):
        h = h * _NG_P + xp[:, k:k + t]
    h = h ^ _ng_shr(h, 30)
    h = h * _NG_M1
    h = h ^ _ng_shr(h, 27)
    h = h * _NG_M2
    h = h ^ _ng_shr(h, 31)
    return (h & ~_NG_LOW) ^ _NG_SIGN


def _ng_find(keys: torch.Tensor, q: torch.Tensor):
    i = torch.searchsorted(keys, q)
    ic = i.clamp_max(keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def rms_norm_ng(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def w7_dist_full(model, input_ids):
    """La misma cuenta que Gen27W7ForCausalLM.forward (sin cambios), devolviendo tambien el estado final y los pesos
    de las 11 ramas de salida, que la compuerta de la memoria puede mirar."""
    out_pkg = model.distributions(input_ids, aux=False, use_grouped_mm=False)
    x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
    t = input_ids.size(1)
    l1, _, l2, _ = model._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
    p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)
    w_gen = mix_probs[..., 0:1]
    cpy_total = None
    for hi in range(3):
        w_h = mix_probs[..., 1 + hi : 2 + hi]
        w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
        term = w_h * ptr_w[:, hi]
        cpy_total = term if cpy_total is None else (cpy_total + term)
    w_ind = mix_probs[..., 4:5]
    w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
    cont_w_total = w_ind * ptr_w[:, 3]
    for idx_k, wk in enumerate(suf_w_list):
        cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk
    probs = w_gen * p_gen_vocab
    probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
    probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)
    logprobs = probs.clamp_min(1e-30).log()
    logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
    return logprobs, x_final, mix_probs


class Gen27W7NGConfig(Gen27W7Config):
    model_type = "gen27_w7_golfo_ng"

    def __init__(self, ngram_cmin: int = 3, ngram_cmax: int = 0, ngram_sizes: dict | None = None,
                 ngram_gate_hidden: int = 64, ngram_gate_state: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.ngram_cmin = ngram_cmin
        self.ngram_cmax = ngram_cmax
        self.ngram_sizes = ngram_sizes or {}
        self.ngram_gate_hidden = ngram_gate_hidden
        self.ngram_gate_state = ngram_gate_state  # la compuerta mira tambien el estado final de la red


class Gen27W7NGForCausalLM(Gen27W7ForCausalLM):
    config_class = Gen27W7NGConfig

    def __init__(self, config: Gen27W7NGConfig):
        super().__init__(config)
        c = config
        self.ng_orders = list(range(c.ngram_cmin, c.ngram_cmax + 1)) if c.ngram_cmax else []
        for o in self.ng_orders:
            n_ctx, n_par = c.ngram_sizes[str(o)]
            self.register_buffer(f"ng_ck{o}", torch.zeros(n_ctx, dtype=torch.int64))  # claves de contexto
            self.register_buffer(f"ng_cb{o}", torch.zeros(n_ctx, dtype=torch.int32))  # veces visto
            self.register_buffer(f"ng_cs{o}", torch.zeros(n_ctx, dtype=torch.int32))  # suma de siguientes guardados
            self.register_buffer(f"ng_pk{o}", torch.zeros(n_par, dtype=torch.int64))  # claves (contexto, siguiente)
            self.register_buffer(f"ng_pa{o}", torch.zeros(n_par, dtype=torch.int32))  # veces visto
        if self.ng_orders:
            nf = 3 * len(self.ng_orders) + 3
            self.ng_g1 = nn.Linear(nf, c.ngram_gate_hidden)
            self.ng_g2 = nn.Linear(c.ngram_gate_hidden, 1 + len(self.ng_orders))
            if getattr(c, "ngram_gate_state", False):
                self.ng_gh = nn.Linear(c.hidden_size + 11, 1 + len(self.ng_orders), bias=False)
                nn.init.zeros_(self.ng_gh.weight)

    def ng_context(self, ids):
        t = ids.size(1)
        pos = torch.arange(t, device=ids.device)
        res = []
        for o in self.ng_orders:
            h = ng_hash(ids, o)
            ic, f = _ng_find(getattr(self, f"ng_ck{o}"), h)
            f = f & (pos >= o - 1)[None]
            B = torch.where(f, getattr(self, f"ng_cb{o}")[ic], 0).float()
            S = torch.where(f, getattr(self, f"ng_cs{o}")[ic], 0).float()
            f = f & (S > 0)
            res.append((h, f, B.clamp_min(1.0), torch.minimum(S, B)))
        return res

    def ng_weights(self, ctxs, ent, lmax, hs=None):
        t = ent.size(-1)
        pos = torch.log1p(torch.arange(t, device=ent.device, dtype=torch.float32))[None].expand_as(ent)
        fs, masks = [ent, lmax, pos], []
        for h, f, B, S in ctxs:
            ff = f.float()
            fs += [ff, ff * torch.log1p(B), ff * S / B]
            masks.append(f)
        x = torch.stack(fs, -1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x.to(self.ng_g1.weight.dtype)))).float()
        if hs is not None and hasattr(self, "ng_gh"):
            lg = lg + self.ng_gh(hs.to(self.ng_gh.weight.dtype)).float()
        m = torch.stack([torch.ones_like(masks[0])] + masks, -1)
        return lg.masked_fill(~m, float("-inf")).softmax(-1)

    def _ngram_mix(self, ids, logp, hs=None):
        b, t, V = logp.shape
        p = logp.exp()
        ctxs = self.ng_context(ids)
        ent = -(p * logp).sum(-1)
        lmax = logp.amax(-1)
        w = self.ng_weights(ctxs, ent, lmax, hs)
        coef = w[..., 0]
        for i, (h, f, B, S) in enumerate(ctxs):
            coef = coef + w[..., 1 + i] * (1.0 - S / B)
        out = p * coef[..., None]
        flat = out.view(b * t, V)
        for i, (o, (h, f, B, S)) in enumerate(zip(self.ng_orders, ctxs)):
            pk, pa = getattr(self, f"ng_pk{o}"), getattr(self, f"ng_pa{o}")
            lo = torch.searchsorted(pk, h)
            hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
            n = torch.where(f, hi - lo, 0).flatten()
            tot = int(n.sum())
            if tot == 0:
                continue
            rows = torch.repeat_interleave(torch.arange(b * t, device=ids.device), n)
            start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            idx = lo.flatten()[rows] + (torch.arange(tot, device=ids.device) - start)
            tok = pk[idx] & _NG_LOW
            val = pa[idx].float() * (w[..., 1 + i] / B).flatten()[rows]
            flat.index_put_((rows, tok), val, accumulate=True)
        return out.clamp_min(1e-30).log()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        hs = None
        if self.ng_orders and hasattr(self, "ng_gh"):
            lp, x_final, mix = w7_dist_full(self, input_ids)
            hs = torch.cat([rms_norm_ng(x_final.float()), mix.float()], -1)
        else:
            lp = super().forward(input_ids).logits
        lp = lp.float()
        if self.ng_orders:
            lp = self._ngram_mix(input_ids, lp, hs)
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


Gen27W7NGConfig.register_for_auto_class()
Gen27W7NGForCausalLM.register_for_auto_class("AutoModelForCausalLM")
