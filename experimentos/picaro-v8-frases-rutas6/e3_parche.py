

# =====================================================================================================================
# E3 (Neorichi, enero de 2027): dos cambios de inferencia sobre picaro-v8 (ArthurOstapenko, PR #315/#316), sin tocar
# ni un peso, ni una tabla, ni un módulo calibrado de V8. Todo lo anterior a este bloque es el modeling_picaro_v8.py de
# Mindcraft/picaro-v8@ae0d9b43 byte a byte, más el módulo frases32 (CalvoSeko, #283/#284) justo encima.
#  1) Inner6 (config.e3_inner6): la mezcla interna de rutas MoE de V8 (Inner3: 0,5·top-6 + 0,25·6->7 + 0,25·top-7) pasa
#     a 6 rutas con la receta "todas@0,5" de VictorUceda (#304/#306): 0,5·top-6 + 0,1·(6->7) + 0,1·(6->7 si el margen
#     6.º-7.º < 0,5) + 0,1·top-7 + 0,1·top-8 + 0,1·top-5. Como en Inner3, se mezclan las probabilidades, el estado final y
#     las probabilidades de mezcla, y la pila r3..r7/HDCM/OGRD/DT-CLDA/GBMC/EG-CLR V2 corre una sola vez.
#  2) frases32 (config.e3_frases_slots > 0): la capa de frases de la #284 en modo fijo (ningún parámetro ajustado),
#     aplicada a la distribución final de V8. El índice de las 500.000 filas de entreno se reconstruye al cargar y se
#     comprueba con la huella SHA-256 de la #284/#296 antes de usarlo.
# Con e3_inner6 = false y e3_frases_slots = 0 el modelo es exactamente picaro-v8.
# =====================================================================================================================
_E3_RUTA_V8 = PicaroV5Block._route_moe  # la _v8_route_moe de V8
_E3_K = {"top8": 8, "top5": 5}


def _e3_route_moe(self, z: torch.Tensor, tok_bal_w: torch.Tensor | None, use_grouped_mm: bool):
    mode = getattr(self, "_v8_route_override", None)
    if self.training or mode not in ("top8", "top5", "swap67t"):
        return _E3_RUTA_V8(self, z, tok_bal_w, use_grouped_mm)  # top-6, 6->7 y top-7: el código de V8 sin cambios
    x = z.flatten(0, 1)
    k = _E3_K.get(mode, self.moe_topk)
    if x.is_cuda:
        with torch.autocast("cuda", enabled=False):
            scores = F.linear(x.float(), self.router.weight.float())
    else:
        scores = F.linear(x.float(), self.router.weight.float())
    sel_scores = scores + self.router_bias.float()
    if mode == "swap67t":
        v, idx = sel_scores.topk(k + 1, dim=-1)
        top_idx = idx[:, :k].clone()
        cambia = (v[:, k - 1] - v[:, k]) < 0.5
        top_idx[:, k - 1] = torch.where(cambia, idx[:, k], top_idx[:, k - 1])
    else:
        _, top_idx = sel_scores.topk(k, dim=-1)
    raw_top = scores.gather(-1, top_idx)
    raw_sig = raw_top.sigmoid()
    top_w = raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    flat_idx = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1)
    order = flat_idx.argsort()
    counts = torch.bincount(flat_idx[order], minlength=self.moe_experts).tolist()
    sorted_tok = order // k
    sorted_w = flat_w[order]

    xf = x.float()
    out = torch.zeros_like(xf)
    off = 0
    for ei, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tids = sorted_tok[off : off + cnt]
        we = sorted_w[off : off + cnt].unsqueeze(-1)
        h = self._apply_moe_act(F.linear(xf.index_select(0, tids), self.w_up[ei].float()))
        y = F.linear(h, self.w_down[ei].float()) * we
        out.index_add_(0, tids, y)
        off += cnt
    return out.to(x.dtype).view_as(z), z.new_zeros(()), None


PicaroV5Block._route_moe = _e3_route_moe

_E3_BASE_V8 = PicaroV8ForCausalLM._base_dist_v8
_E3_RUTAS = ((None, 0.5), ("swap67", 0.1), ("swap67t", 0.1), ("top7", 0.1), ("top8", 0.1), ("top5", 0.1))


def _e3_base_dist_v8(self, input_ids: torch.Tensor):
    c = self.config
    if self.training or not getattr(c, "use_inner_route_blend", False) or not getattr(c, "e3_inner6", False):
        return _E3_BASE_V8(self, input_ids)  # Inner3 de V8 o una sola pasada
    pb = xf = mp = None
    try:
        for mode, w in _E3_RUTAS:
            self._set_route_override(mode)
            lb_i, x_i, m_i = self._base_dist_full_v6(input_ids)
            p_i = w * lb_i.float().exp()
            pb = p_i if pb is None else pb + p_i
            xf = w * x_i if xf is None else xf + w * x_i
            mp = w * m_i if mp is None else mp + w * m_i
    finally:
        self._set_route_override(None)
    lb = pb.clamp_min(1e-35).log()
    lb = lb - lb.logsumexp(dim=-1, keepdim=True)
    return lb, xf, mp


PicaroV8ForCausalLM._base_dist_v8 = _e3_base_dist_v8

_E3_FORWARD_V8 = PicaroV8ForCausalLM.forward
_E3_INDICES: dict = {}


def _e3_indice(model, device) -> dict:
    # Tablas inmutables, construidas una vez a partir del fichero de entreno fijado (nunca con los tokens de entrada).
    key = str(device)
    if key not in _E3_INDICES:
        if "cpu" not in _E3_INDICES:
            tok = Path(model.config._name_or_path) / "tokenizer.json"
            if not tok.is_file():
                raise FileNotFoundError("Usa el directorio local ck_100 con el tokenizer.json oficial")
            tablas = _rebuild_index(INDICE_FILAS, tok)
            if _index_digest(tablas) != INDICE_HUELLA:
                raise ValueError("El índice reconstruido no coincide con el de la #284/#296")
            tablas.pop("invalid_bpe")
            _E3_INDICES["cpu"] = tablas
        _E3_INDICES[key] = {k: v.to(device) for k, v in _E3_INDICES["cpu"].items()}
    return _E3_INDICES[key]


def _e3_forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
    lp = _E3_FORWARD_V8(self, input_ids).logits
    slots = int(getattr(self.config, "e3_frases_slots", 0) or 0)
    if slots > 0 and not self.training:
        lp = frases32_mezcla(input_ids, lp.float(), _e3_indice(self, input_ids.device), slots=slots, depth=32)
    loss = None
    if labels is not None:
        loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
    return CausalLMOutput(loss=loss, logits=lp)


PicaroV8ForCausalLM.forward = _e3_forward
