"""Cauce con memoria condicional de n-gramas: Engram (DeepSeek 2026) y N-gram PLE (2026)."""
import json
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def build_canon_table(tokenizer_path, vocab_size=16384, eos_token_id=1, bos_token_id=0):
    """Construye tabla de canonicalización determinista del tokenizador oficial.

    Agrupa variantes superficiales (mayúsculas, NFKC, prefijos de espacio) para
    aumentar la densidad semántica de 2-gramas y 3-gramas en 4 idiomas.
    """
    tok_data = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    vocab = tok_data["model"]["vocab"]
    id_to_tok = {idx: tok for tok, idx in vocab.items()}
    table = list(range(vocab_size))
    seen = {}
    next_id = 2  # 0=bos, 1=eos reservados
    for idx in range(vocab_size):
        if idx in (bos_token_id, eos_token_id):
            table[idx] = idx
            continue
        raw = id_to_tok.get(idx, "")
        # Quitar marcadores habituales de espacio BPE/SentencePiece y normalizar
        clean = raw.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
        clean = unicodedata.normalize("NFKC", clean).strip().lower()
        key = clean if clean else f"\x00raw:{raw}"
        if key not in seen:
            seen[key] = next_id
            next_id += 1
        table[idx] = seen[key]
    return table


class CauceNgramConfig(PretrainedConfig):
    model_type = "cauce_ngram"

    def __init__(self, **kw):
        defaults = dict(
            vocab_size=16384,
            hidden_size=768,
            num_hidden_layers=12,
            intermediate_size=1920,
            head_dim=64,
            pointer=64,
            xsa=True,
            gated=True,
            expertos=True,
            ngram_mode="engram",  # "engram" | "ple"
            bigram_buckets=(49157, 49169),
            trigram_buckets=(49171, 49177),
            ngram_head_dim=32,
            engram_layers=(1, 5),
            ple_dim=48,
            max_position_embeddings=1000,
            bos_token_id=0,
            eos_token_id=1,
            use_cache=False,
            tie_word_embeddings=False,
        )
        super().__init__(**(defaults | kw))


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


class MultiHeadNgramMemory(nn.Module):
    """Memoria de 2-gramas y 3-gramas con canonicalización y multi-head hashing primo."""

    # Constantes impares grandes para hashes multiplicativos-XOR independientes
    BI_SEEDS = ((64513, 92821), (131071, 524287))
    TRI_SEEDS = ((64513, 92821, 196613), (131071, 524287, 393241))

    def __init__(self, c):
        super().__init__()
        self.eos = c.eos_token_id
        self.bi_buckets = tuple(c.bigram_buckets)
        self.tri_buckets = tuple(c.trigram_buckets)
        self.head_dim = c.ngram_head_dim
        self.bi_tables = nn.ModuleList(nn.Embedding(b, self.head_dim) for b in self.bi_buckets)
        self.tri_tables = nn.ModuleList(nn.Embedding(b, self.head_dim) for b in self.tri_buckets)
        self.out_dim = (len(self.bi_buckets) + len(self.tri_buckets)) * self.head_dim
        # Tabla de canonicalización guardada como buffer (viaja en safetensors)
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)

    def set_canon_table(self, table_list):
        t = torch.tensor(table_list, dtype=torch.long, device=self.canon_table.device)
        if t.shape != self.canon_table.shape:
            raise ValueError(f"canon_table shape {t.shape} != {self.canon_table.shape}")
        self.canon_table.copy_(t)

    def lookup(self, ids, dtype):
        # Canonicalizar ids manteniendo estricto aislamiento intra-documento en <eos>
        t = ids.size(1)
        c0 = self.canon_table[ids]
        eos = self.eos
        is_eos0 = ids.eq(eos)
        # t-1 (si t es eos o t=0 -> eos)
        ids_m1 = F.pad(ids, (1, 0), value=eos)[:, :t]
        is_eos1 = is_eos0 | ids_m1.eq(eos)
        c1 = F.pad(c0, (1, 0), value=eos)[:, :t].masked_fill(is_eos1, eos)
        # t-2 (si t, t-1 o t-2 es eos -> eos)
        ids_m2 = F.pad(ids, (2, 0), value=eos)[:, :t]
        is_eos2 = is_eos1 | ids_m2.eq(eos)
        c2 = F.pad(c0, (2, 0), value=eos)[:, :t].masked_fill(is_eos2, eos)

        parts = []
        for idx, (tbl, buckets) in enumerate(zip(self.bi_tables, self.bi_buckets)):
            s0, s1 = self.BI_SEEDS[idx % len(self.BI_SEEDS)]
            h = ((c1 * s0) ^ (c0 * s1)) % buckets
            parts.append(tbl(h).to(dtype))
        for idx, (tbl, buckets) in enumerate(zip(self.tri_tables, self.tri_buckets)):
            s0, s1, s2 = self.TRI_SEEDS[idx % len(self.TRI_SEEDS)]
            h = ((c2 * s0) ^ (c1 * s1) ^ (c0 * s2)) % buckets
            parts.append(tbl(h).to(dtype))
        return norm(torch.cat(parts, dim=-1))


class EngramInject(nn.Module):
    """Inyección condicional estilo DeepSeek Engram: compuerta contextual + conv causal corta."""

    def __init__(self, d_mem, d_model):
        super().__init__()
        self.d_model = d_model
        self.w_k = nn.Linear(d_mem, d_model, bias=False)
        self.w_v = nn.Linear(d_mem, d_model, bias=False)
        # Peso depthwise causal de kernel 4 (t, t-1, t-2, t-3), inicializado a 0
        self.conv_w = nn.Parameter(torch.zeros(4, d_model))
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))

    def forward(self, h, mem, doc):
        k = self.w_k(mem)
        v = self.w_v(mem)
        # Compuerta contextual escalar con RMSNorm en Q y K
        score = (norm(h) * norm(k)).sum(dim=-1, keepdim=True) * (self.d_model ** -0.5)
        alpha = (score + self.gate_bias.to(score.dtype)).sigmoid()
        gv = alpha * v
        # Convolución causal corta depthwise (kernel=4) con aislamiento estricto por documento
        t = gv.size(1)
        w = self.conv_w.to(gv.dtype)
        conv = gv * w[0]
        for lag in (1, 2, 3):
            shifted = F.pad(gv, (0, 0, lag, 0))[:, :t]
            same_doc = (doc == F.pad(doc, (lag, 0), value=-1)[:, :t]).unsqueeze(-1)
            conv = conv + shifted * same_doc.to(gv.dtype) * w[lag]
        return h + gv + F.silu(conv)


class PLEInject(nn.Module):
    """Inyección por capa estilo N-gram PLE: lectura ligera + compuerta por canal."""

    def __init__(self, d_mem, d_model, d_ple, num_layers):
        super().__init__()
        self.w_read = nn.Linear(d_mem, d_ple, bias=False)
        self.w_gate = nn.Linear(d_model, d_ple, bias=False)
        self.w_out = nn.Linear(d_ple, d_model, bias=False)
        nn.init.normal_(self.w_out.weight, std=0.02 / (2 * num_layers) ** 0.5)

    def forward(self, h, mem):
        m = norm(self.w_read(mem))
        g = F.silu(self.w_gate(norm(h)))
        return h + self.w_out(g * m)


class Block(nn.Module):
    def __init__(self, c, sparse):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.heads = d // c.head_dim
        self.xsa = c.xsa
        self.gate = nn.Parameter(torch.zeros(self.heads ** 2)) if c.gated else None
        self.qkv, self.proj = nn.Linear(d, 3 * d, False), nn.Linear(d, d, False)
        self.router = None
        if sparse:
            h //= 2
            self.router = nn.Linear(d, 4, False)
            self.expand = nn.ModuleList(nn.Linear(d, h, False) for _ in range(4))
            self.reduce = nn.ModuleList(nn.Linear(h, d, False) for _ in range(4))
        self.up, self.down = nn.Linear(d, h, False), nn.Linear(h, d, False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))

    def route(self, z):
        x = z.flatten(0, 1)
        scores = self.router(x).float()
        value, idx = scores.max(-1)
        order = idx.argsort()
        load = (idx[:, None] == torch.arange(4, device=x.device)).sum(0)
        if x.dtype == torch.bfloat16 and (x.is_cuda or self.training) and hasattr(F, "grouped_mm"):
            def project(y, modules):
                w = torch.stack([m.weight for m in modules]).to(x.dtype)
                return F.grouped_mm(y.to(w.dtype), w.mT, offs=offsets)
            offsets = load.cumsum(0, dtype=torch.int32)
            y = project(F.relu(project(x[order], self.expand)).square(), self.reduce)
        else:
            chunks = x[order].split(load.tolist())
            y = torch.cat([b(F.relu(a(t)).square()) for t, a, b in zip(chunks, self.expand, self.reduce)])
        balance = (scores.softmax(-1).mean(0) * (4 * load / x.size(0))).sum()
        out = torch.empty_like(y).index_copy_(0, order, y)
        return (out * (2 * value.sigmoid()).to(x.dtype)[:, None]).view_as(z), balance

    def forward(self, x, start, cos, sin):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype) * start
        z = norm(x)
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        a = F.scaled_dot_product_attention(q, rotate(k, cos, sin), v, is_causal=True)
        if self.xsa:
            u = F.normalize(v, dim=-1)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2 * gate.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        z = norm(x)
        x = x + self.down(F.relu(self.up(z)).square())
        if self.router is None:
            return x, 0.0
        extra, balance = self.route(z)
        return x + extra, balance


class CauceNgramLM(PreTrainedModel):
    config_class = CauceNgramConfig
    _supports_sdpa = True
    _tied_weights_keys = ["head.weight"]

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = None if c.tie_word_embeddings else nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Block(c, c.expertos and i % 2) for i in range(c.num_hidden_layers))
        self.read = nn.Linear(d, d, False) if c.tie_word_embeddings else nn.Identity()
        self.head = nn.Linear(d, c.vocab_size, False)
        self.pointer = nn.Linear(d, 3 * c.pointer, False)
        self.gate = nn.Linear(d, 1, False)

        # Módulo de memoria condicional de n-gramas
        self.ngram_mem = MultiHeadNgramMemory(c)
        self.engram_map = {}
        self.engram_injects = nn.ModuleList()
        self.ple_injects = nn.ModuleList()
        if c.ngram_mode == "engram":
            for idx, layer_id in enumerate(c.engram_layers):
                self.engram_map[int(layer_id)] = idx
                self.engram_injects.append(EngramInject(self.ngram_mem.out_dim, d))
        elif c.ngram_mode == "ple":
            for _ in range(c.num_hidden_layers):
                self.ple_injects.append(PLEInject(self.ngram_mem.out_dim, d, c.ple_dim, c.num_hidden_layers))
        else:
            raise ValueError(f"ngram_mode no soportado: {c.ngram_mode}")

        self.post_init()
        for layer in self.layers:
            for proj in (layer.proj, layer.down, *getattr(layer, "reduce", ())):
                nn.init.normal_(proj.weight, std=0.02 / (2 * c.num_hidden_layers) ** 0.5)
        nn.init.zeros_(self.gate.weight)
        for inj in self.engram_injects:
            nn.init.zeros_(inj.conv_w)
            nn.init.normal_(inj.w_v.weight, std=0.02 / (2 * c.num_hidden_layers) ** 0.5)
        for inj in self.ple_injects:
            nn.init.normal_(inj.w_out.weight, std=0.02 / (2 * c.num_hidden_layers) ** 0.5)
        if not c.tie_word_embeddings:
            nn.init.normal_(self.head.weight, std=0.007)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def distributions(self, ids, aux=False):
        pos = torch.arange(ids.size(1), device=ids.device)
        half = self.config.head_dim // 2
        phase = pos[:, None] * 10000.0 ** (-torch.arange(half, device=ids.device) / half)
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        if self.lag is not None:
            prev = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.lag.to(x.dtype) * prev * ids.ne(self.config.eos_token_id).unsqueeze(-1)

        doc = ids.eq(self.config.eos_token_id).cumsum(-1)
        mem = self.ngram_mem.lookup(ids, x.dtype)

        start = x
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        balance = 0.0
        for i, layer in enumerate(self.layers):
            x, penalty = layer(x, start, cos, sin)
            balance = balance + penalty
            if self.config.ngram_mode == "engram" and i in self.engram_map:
                x = self.engram_injects[self.engram_map[i]](x, mem, doc)
            elif self.config.ngram_mode == "ple":
                x = self.ple_injects[i](x, mem)

        x = norm(x)
        q, before, current = self.pointer(x).chunk(3, -1)
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0))
        score = (norm(q) @ norm(key).mT).float() * self.config.pointer ** -0.5
        score = 1.65 * score
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        copy = score.masked_fill(~allowed, -torch.inf).softmax(-1)
        result = self.head(norm(self.read(x))), copy, self.gate(x).squeeze(-1).float() - 2
        return (*result, balance) if aux else result

    def objective(self, ids, y):
        logits, copy, gate, balance = self.distributions(ids, True)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        return 0.001 * balance - torch.logaddexp(
            F.logsigmoid(-gate) - ce,
            F.logsigmoid(gate) + match.clamp_min(1e-30).log(),
        ).mean()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha")
        logits, copy, gate = self.distributions(input_ids)
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, input_ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)


CauceNgramConfig.register_for_auto_class()
CauceNgramLM.register_for_auto_class("AutoModelForCausalLM")
