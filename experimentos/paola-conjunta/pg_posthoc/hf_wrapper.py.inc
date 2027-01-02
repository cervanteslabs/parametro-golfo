"""Appended after v8 and the inference portions of the four post-hoc modules."""


class GolfoUltraForCausalLM(_V8ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        if hasattr(config, "posthoc_buffers"):
            self.init_gates()
            for name, (shape, dtype) in config.posthoc_buffers.items():
                self.register_buffer(name, torch.empty(shape, dtype=getattr(torch, dtype)))

    def init_gates(self):
        c = self.config
        self.gates = nn.ModuleDict({
            "ng": ConcordanceExact(c.hidden_size, c.num_mix_branches if self.mixture is not None else 0),
            "phrase": Gate(),
        })

    def tables_on_cpu(self, device):
        policy = self.config.posthoc_table_device
        return (policy == "cpu" or device.type == "cpu" or
                (policy == "auto" and device.type == "cuda" and
                 torch.cuda.get_device_properties(device).total_memory < 40 * 10**9))

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # lm-eval can request a whole-model CUDA map before Module.to() runs.
        config = kwargs.get("config")
        mapping = kwargs.get("device_map")
        if (getattr(config, "posthoc_enabled", False) and mapping is not None and
                torch.cuda.is_available() and (config.posthoc_table_device == "cpu" or
                (config.posthoc_table_device == "auto" and
                 torch.cuda.get_device_properties(0).total_memory < 40 * 10**9))):
            target = mapping.get("") if isinstance(mapping, dict) else mapping
            if target == "auto":
                target = "cuda"
            if target is not None and str(target) != "cpu":
                kwargs.pop("device_map")
                loaded = super().from_pretrained(*args, **kwargs)
                model = loaded[0] if isinstance(loaded, tuple) else loaded
                model.to(target)
                return loaded
        return super().from_pretrained(*args, **kwargs)

    def _apply(self, fn, recurse=True):
        # Hold the integer indexes out of Module._apply even transiently on small cards.
        names = getattr(self.config, "posthoc_buffers", {})
        held = {k: self._buffers.pop(k) for k in names if k in self._buffers}
        try:
            super()._apply(fn, recurse)
        finally:
            self._buffers.update(held)
        if held:
            device = self.embed_tokens.weight.device
            if device.type != "meta" and self.tables_on_cpu(device):
                device = torch.device("cpu")
            for name, buf in held.items():
                self._buffers[name] = buf.to(device)
        return self

    def install(self, tables, width, mode, policy):
        c = self.config
        c.posthoc_enabled = True
        c.posthoc_rutas_mode = mode
        c.posthoc_table_device = policy
        c.posthoc_width = width
        c.posthoc_buffers = {k: [list(v.shape), str(v.dtype).split(".")[-1]] for k, v in tables.items()}
        for name, value in tables.items():
            self.register_buffer(name, value)
        return self.to(self.embed_tokens.weight.device)

    @torch.no_grad()
    def frozen(self, ids, route="normal"):
        token = ROUTE.set(route)
        try:
            pc, gen, _, h = self.mixture_pieces(ids, posthoc_hidden=True)
        finally:
            ROUTE.reset(token)
        if pc is None:
            return gen.float().log_softmax(-1), h, h[..., :0]
        return OutputMixture.log_probs(pc, ids).float().log_softmax(-1), h, pc.branch_w

    def retrieve(self, ids):
        return (lookup_ng(self._buffers, ids),
                lookup_phrase(self._buffers, ids, self.config.posthoc_width))

    def stack(self, ids, cached, lookup, gates, fit=False):
        lp, h, branches = cached
        ng, phrase = lookup
        ng_lp = gates["ng"](lp, h, branches, ng)
        base = ng_lp.detach() if fit else ng_lp
        pack = phrase_pack(ids, base, phrase, self.position.numel())
        final = gates["phrase"](base, pack)
        return ng_lp, penalize(final, ids, self.bpe_pairs)

    def blend(self, ids, lookup, gates, first):
        routes = ROUTES[self.config.posthoc_rutas_mode]
        if len(routes) == 1:
            return first
        out = first + math.log(routes[0][1])
        for route, weight in routes[1:]:
            _, lp = self.stack(ids, self.frozen(ids, route), lookup, gates)
            out = torch.logaddexp(out, lp + math.log(weight))
        return out - out.logsumexp(-1, keepdim=True)

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if not getattr(self.config, "posthoc_enabled", False):
            return super().forward(input_ids, attention_mask, labels, **kwargs)
        # Limit the dense [batch, time, vocabulary] intermediates on maintainer cards.
        small = input_ids.is_cuda and self.tables_on_cpu(input_ids.device)
        outputs = []
        for ids in input_ids.split(1 if small else 8):
            lookup = self.retrieve(ids)
            _, lp = self.stack(ids, self.frozen(ids), lookup, self.gates)
            outputs.append(self.blend(ids, lookup, self.gates, lp))
        logits = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
        loss = None if labels is None else F.nll_loss(
            logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=logits)


GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")
