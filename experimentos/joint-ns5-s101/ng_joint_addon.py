


# =====================================================================================================
# Memoria de conteos de n-gramas ENTRENADA A LA VEZ que la red (Paola-Golfo, codigo propio, Apache-2.0).
#
# Se anade a moe128-sobre-alberti-v4 (codigo de Iznardo y Neorichi, arriba, sin cambios).
# Tablas: para cada orden c = 3..7, cuantas veces B se vio cada contexto de c tokens en filas YA VISTAS por la red
# (en la primera pasada, solo las filas anteriores; en la segunda, todas menos el tramo que se esta entrenando) y,
# para los pares (contexto, siguiente) vistos al menos 2 veces, su cuenta A. Una compuerta pequena reparte:
#   p = p_red * (w0 + sum_c w_c (1 - S_c/B_c)) + sum_c w_c A_c/B_c
# con S_c la suma de las A guardadas del contexto. Suma 1 por construccion y solo usa ids[..t].
# Entreno: perdida = 0,5 * mezcla + 0,5 * red sola (receta del n. 8: sin la parte de la red sola, la red se vuelve
# perezosa y en textos nuevos queda floja).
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
    if keys.numel() == 0:
        z = torch.zeros_like(q)
        return z, torch.zeros_like(q, dtype=torch.bool)
    i = torch.searchsorted(keys, q)
    ic = i.clamp_max(keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def ng_feats(tabs: dict, orders, ids: torch.Tensor, y: torch.Tensor | None = None):
    """Rasgos de conteo por orden para cada posicion: f (bool), B, S y, si se da y, A del objetivo. [b, t, k]."""
    t = ids.size(1)
    pos = torch.arange(t, device=ids.device)[None]
    fs, Bs, Ss, As, hs = [], [], [], [], []
    for o in orders:
        h = ng_hash(ids, o)
        ic, f = _ng_find(tabs[f"ng_ck{o}"], h)
        f = f & (pos >= o - 1)
        B = torch.where(f, tabs[f"ng_cb{o}"][ic], 0).float()
        S = torch.where(f, tabs[f"ng_cs{o}"][ic], 0).float()
        f = f & (S > 0)
        fs.append(f)
        Bs.append(B.clamp_min(1.0))
        Ss.append(torch.minimum(S, B))
        hs.append(h)
        if y is not None:
            ip, fp = _ng_find(tabs[f"ng_pk{o}"], h | y.long())
            As.append(torch.where(f & fp, tabs[f"ng_pa{o}"][ip], 0).float())
    out = [torch.stack(fs, -1), torch.stack(Bs, -1), torch.stack(Ss, -1)]
    out.append(torch.stack(As, -1) if y is not None else None)
    return out, hs


def w7_dist_full(model, input_ids):
    """La misma cuenta que Gen27W7ForCausalLM.forward (sin cambios), devolviendo tambien el estado final y los pesos
    de las 11 ramas de salida, que la compuerta de la memoria mira."""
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


class Gen27W7NGJConfig(Gen27W7Config):
    model_type = "gen27_w7_golfo_ngj"

    def __init__(self, ngram_cmin: int = 3, ngram_cmax: int = 7, ngram_sizes: dict | None = None,
                 ngram_gate_hidden: int = 64, ngram_net_w: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.ngram_cmin = ngram_cmin
        self.ngram_cmax = ngram_cmax
        self.ngram_sizes = ngram_sizes or {}
        self.ngram_gate_hidden = ngram_gate_hidden
        self.ngram_net_w = ngram_net_w


class Gen27W7NGJForCausalLM(Gen27W7ForCausalLM):
    config_class = Gen27W7NGJConfig

    def __init__(self, config: Gen27W7NGJConfig):
        super().__init__(config)
        c = config
        self.ng_orders = list(range(c.ngram_cmin, c.ngram_cmax + 1))
        k = len(self.ng_orders)
        self.ng_g1 = nn.Linear(1 + 3 * k, c.ngram_gate_hidden)
        self.ng_g2 = nn.Linear(c.ngram_gate_hidden, 1 + k)
        self.ng_gh = nn.Linear(c.hidden_size + 11, 1 + k, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.ng_gh.weight)
            nn.init.zeros_(self.ng_g2.weight)
            self.ng_g2.bias.fill_(-2.0)
            self.ng_g2.bias[0] = 2.0
        # tablas fijas (solo en los checkpoints empaquetados para el examen)
        for o in self.ng_orders:
            if str(o) not in c.ngram_sizes:
                continue
            n_ctx, n_par = c.ngram_sizes[str(o)]
            self.register_buffer(f"ng_ck{o}", torch.zeros(n_ctx, dtype=torch.int64))
            self.register_buffer(f"ng_cb{o}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_cs{o}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_pk{o}", torch.zeros(n_par, dtype=torch.int64))
            self.register_buffer(f"ng_pa{o}", torch.zeros(n_par, dtype=torch.int32))

    def ng_gate(self, f, B, S, x_final, mix_probs):
        """Pesos de la mezcla [b, t, 1+k]: rasgos de conteo + estado final de la red + pesos de sus 11 ramas."""
        b, t = f.shape[:2]
        pos = torch.log1p(torch.arange(t, device=f.device, dtype=torch.float32))[None, :, None].expand(b, t, 1)
        ff = f.float()
        x = torch.cat([pos, ff, ff * torch.log1p(B), ff * S / B], -1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x.to(self.ng_g1.weight.dtype)))).float()
        xf = x_final.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        hs = torch.cat([xf, mix_probs.float()], -1)
        lg = lg + self.ng_gh(hs.to(self.ng_gh.weight.dtype)).float()
        m = torch.cat([torch.ones_like(f[..., :1]), f], -1)
        return lg.masked_fill(~m, float("-inf")).softmax(-1)

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = True,
        z_loss_scale: float | torch.Tensor = 1.0,
        router_row_weights: torch.Tensor | None = None,
        lex_drop: torch.Tensor | float = 0.0,
        engram_drop: torch.Tensor | float = 0.0,
        resid_drop: torch.Tensor | float = 0.0,
        routed_drop: torch.Tensor | float = 0.0,
        use_grouped_mm: bool = True,
        ng_f: torch.Tensor | None = None,
        ng_B: torch.Tensor | None = None,
        ng_S: torch.Tensor | None = None,
        ng_A: torch.Tensor | None = None,
    ):
        """Igual que Gen27W7ForCausalLM.objective; con ng_* anade la mezcla con la memoria y devuelve [2, b, t]
        (nll de la mezcla y de la red sola)."""
        out_pkg, balance, bal_loads = self.distributions(
            ids, aux=True, router_row_weights=router_row_weights, lex_drop=lex_drop, engram_drop=engram_drop,
            resid_drop=resid_drop, routed_drop=routed_drop, use_grouped_mm=use_grouped_mm,
        )
        x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]
        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi in range(4):
            w_h = mix_probs[..., 1 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi]
            eq_m = id_eq if hi < 3 else cont_eq
            p_non_gen = p_non_gen + w_h * (ptr_w[:, hi] * eq_m).sum(dim=-1)
        for idx_k, wk in enumerate(suf_w_list):
            p_non_gen = p_non_gen + mix_probs[..., 5 + idx_k] * (wk * cont_eq).sum(dim=-1)

        b, t, d = x_final.shape
        n_pos = b * t
        n_chunks = max(1, min(self.config.loss_chunks, n_pos))
        x_flat = x_final.reshape(n_pos, d)
        mh_flat = mos_h.reshape(n_pos, -1)
        pi_flat = mos_pi.reshape(n_pos, 2)
        y_flat = y.reshape(n_pos)
        wg_flat = w_gen.reshape(n_pos)
        png_flat = p_non_gen.reshape(n_pos)
        nll_chunks: list[torch.Tensor] = []
        z_loss_sum = x_final.new_zeros((), dtype=torch.float32)
        chunk_sz = (n_pos + n_chunks - 1) // n_chunks
        for s0 in range(0, n_pos, chunk_sz):
            s1 = min(n_pos, s0 + chunk_sz)
            l1, lz1, l2, lz2 = self._compute_gen_logprobs_chunk(
                x_flat[s0:s1], w_lm, mh_flat[s0:s1], w_mos, pi_flat[s0:s1]
            )
            yc = y_flat[s0:s1].unsqueeze(-1)
            lp1 = l1.gather(-1, yc).squeeze(-1) - lz1
            lp2 = l2.gather(-1, yc).squeeze(-1) - lz2
            log_pi1 = pi_flat[s0:s1, 0].clamp_min(1e-30).log()
            log_pi2 = pi_flat[s0:s1, 1].clamp_min(1e-30).log()
            log_p_gen_tok = torch.logaddexp(log_pi1 + lp1, log_pi2 + lp2)
            log_p_gen_mix = wg_flat[s0:s1].clamp_min(1e-30).log() + log_p_gen_tok
            log_p_cpy = png_flat[s0:s1].clamp_min(1e-30).log()
            nll_chunks.append(-torch.logaddexp(log_p_gen_mix, log_p_cpy))
            z_loss_sum = z_loss_sum + lz1.square().sum()
        tok_nll = torch.cat(nll_chunks, dim=0).view(b, t)

        def _red(v):
            if row_weights is None:
                return v.mean()
            rw = row_weights.float()
            if global_rw_norm:
                return (v.mean(dim=-1) * rw).mean()
            return (v.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)

        if ng_f is not None:
            w = self.ng_gate(ng_f, ng_B, ng_S, x_final, mix_probs)
            coef = w[..., 0] + (w[..., 1:] * (1.0 - ng_S / ng_B)).sum(-1)
            qs = (w[..., 1:] * (ng_A / ng_B)).sum(-1)
            mix_nll = -torch.logaddexp(-tok_nll + coef.clamp_min(1e-30).log(), qs.clamp_min(1e-30).log())
            a = float(self.config.ngram_net_w)
            main_loss = (1.0 - a) * _red(mix_nll) + a * _red(tok_nll)
            nll_out = torch.stack([mix_nll, tok_nll], 0).detach()
        else:
            main_loss = _red(tok_nll)
            nll_out = tok_nll.detach()
        loss = main_loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * (z_loss_sum / float(n_pos))
        return loss, nll_out, bal_loads

    def _ng_tabs(self):
        return {n: b for n, b in self.named_buffers() if n.startswith("ng_")}

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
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
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


Gen27W7NGJConfig.register_for_auto_class()
Gen27W7NGJForCausalLM.register_for_auto_class("AutoModelForCausalLM")
