"""KAN v4 (v4_fusion_mhc2): Two-stream doubly-stochastic Lexical Cross-SplineKAN.

Unites all 4 H200-verified megaswarm winners (106.28M params, -21.8M vs kan_v3,
100% FlashAttention is_causal=True SDPA, fits all 500M tokens under 3e17 FLOPs):
  - Track D (rot_bank_linear): EOS-clean signed-ramp conv, headwise attn gate,
    rotary local head offsets, compressed uncollided lexical bank + bank gate,
    pre-readout residual KAN, exact suffix-match + empirical prefix cache +
    3-knot KAN evidence copy pointer.
  - Track B (cross_kan): EOS-clean 5-knot spline + gated cross-time partner product.
  - Track C (mhc2_pool): exact 2x2 doubly-stochastic two-stream residual routing.
  - Track E (even prior): z^2/sqrt(2) spline initialization (paired with Headwise-64 NS=3).
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class KANv4Config(PretrainedConfig):
    model_type = "lexical_mhc2_cross_splinekan"

    def __init__(self, width=704, layers=12, hidden=2528, buckets=131072, **kwargs):
        super().__init__(**kwargs)
        if width % 64 != 0 or hidden % 2 != 0:
            raise ValueError("width must be divisible by 64 and hidden must be even")
        self.width = width
        self.layers = layers
        self.hidden = hidden
        self.buckets = buckets
        self.vocab_size = 16384
        self.max_position_embeddings = 1000
        self.bos_token_id = 0
        self.eos_token_id = 1
        self.use_cache = False


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return (x * c + torch.cat((-b, a), -1) * s).to(x.dtype)


def spline7(x, coeff):
    a, b, c, d, e, f, g, h, i = coeff.float().unbind()
    z = x.float()
    y = z * (a + b * z.relu() + c * (-z).relu())
    y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
    y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
    y = y + h * (z - 3.0).relu().square() + i * (-z - 3.0).relu().square()
    return y.to(x.dtype)


def spline5(x, coeff):
    a, b, c, d, e, f, g = coeff.float().unbind()
    z = x.float()
    y = z * (a + b * z.relu() + c * (-z).relu())
    y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
    y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
    return y.to(x.dtype)


def cross_spline(z, coeff, coupling, scale, one):
    """EOS-clean 5-knot spline + gated cross-time partner product."""
    x = z.float()
    p = F.pad(x[:, :-1], (0, 0, 1, 0)) * one.float()
    left, right = p.chunk(2, dim=-1)
    r = torch.cat((right, left), dim=-1)
    shifted = x + coupling.float() * r
    cross = scale.float() * x * r * (1.0 + 0.5 * p.tanh())
    return (spline5(shifted, coeff) + cross).to(z.dtype)


def delta3(x, coeff):
    """3-knot residual C1 spline on bounded log-count evidence."""
    z = x.float().clamp(-4.0, 4.0)
    a, b, c, e, f = coeff.float().unbind()
    v = a * z + b * z.relu().square() + c * (-z).relu().square()
    return v + e * (z - 1.0).relu().square() + f * (-z - 1.0).relu().square()


class StreamRead(nn.Module):
    """Exact 2x2 doubly-stochastic two-stream transport (no Sinkhorn needed)."""

    def __init__(self, width, idx):
        super().__init__()
        pre = torch.full((2,), -1.0)
        post = torch.full((2,), -0.5)
        pre[idx % 2] = 1.0
        post[(idx + 1) % 2] = 0.5
        self.bias = nn.Parameter(torch.cat([pre, post, torch.tensor([2.0])]))
        self.proj = nn.Linear(width, 5, bias=False)
        self.alpha = nn.Parameter(torch.full((3,), 0.01))

    def forward(self, streams):
        token = norm(streams.mean(-2)).to(self.proj.weight.dtype)
        dr, dw, dm = self.proj(token).float().split([2, 2, 1], dim=-1)
        pre, post, mix = self.bias.split([2, 2, 1])
        read = (pre + self.alpha[0] * dr).sigmoid()
        write = 2.0 * (post + self.alpha[1] * dw).sigmoid()
        p = (mix + self.alpha[2] * dm).squeeze(-1).sigmoid()
        q = 1.0 - p
        matrix = torch.stack([p, q, q, p], -1).unflatten(-1, (2, 2))
        with torch.autocast(streams.device.type, enabled=False):
            carry = matrix @ streams.float()
        branch = (read[..., None] * streams).sum(-2)
        return branch.to(self.proj.weight.dtype), carry, write[..., None]


class KANv4Block(nn.Module):
    def __init__(self, cfg, first):
        super().__init__()
        d, m = cfg.width, cfg.hidden
        h = d // 64
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)

        # Even prior z^2/sqrt(2) + Track B gated cross-time partner product
        self.coeff = nn.Parameter(
            torch.tensor([0.0, 2.0**-0.5, -(2.0**-0.5), 0.0, 0.0, 0.0, 0.0])[:, None].repeat(1, m)
        )
        self.coupling = nn.Parameter(torch.full((m,), 0.15))
        self.scale = nn.Parameter(torch.full((m,), 0.50))

        # Track D rotary local head offsets + EOS-clean signed-ramp conv + head gate
        self.gain = nn.Parameter(torch.linspace(1.75, 0.25, h).view(-1, 1, 1))
        self.mix = None if first else nn.Parameter(torch.full((h, 1, 1), 0.15))
        self.local = nn.Parameter(
            torch.stack((torch.linspace(-0.45, 0.65, d), torch.linspace(0.25, -0.2, d)))
        )
        self.skip = nn.Parameter(torch.zeros(d))
        self.gate_proj = nn.Parameter(torch.zeros(h, d))
        amp = (1.15 * torch.linspace(0.0, 1.5, h)).sqrt().view(-1, 1, 1).repeat(1, 1, 64)
        amp = amp * (torch.arange(32) < 16).float().repeat(2)
        self.aux_cos_q = nn.Parameter(amp.clone())
        self.aux_cos_k = nn.Parameter(amp.clone())

    def forward(self, streams, x0, v0, c, s, one, two, attn_read, ffn_read):
        streams = streams + (self.skip * x0).unsqueeze(-2)
        x, carry, w = attn_read(streams)
        B, T, D = x.shape
        a = norm(x)
        lag = F.pad(a, (0, 0, 2, 0))
        a = a + self.local[0] * (lag[:, 1:-1] * one) + self.local[1] * (lag[:, :-2] * two)
        q, k, v = [t.view(B, T, -1, 64).transpose(1, 2) for t in self.qkv(a).chunk(3, -1)]
        if self.mix is not None:
            v = v + self.mix.to(v.dtype) * (v0 - v)
        q = rotate(norm(q), c, s) * self.gain.to(v.dtype)
        k = rotate(norm(k), c, s)
        q = q + rotate(self.aux_cos_q.to(q.dtype), c, s)
        k = k + rotate(self.aux_cos_k.to(k.dtype), c, s)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        gate = 2.0 * F.linear(a, self.gate_proj).float().sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1).to(y.dtype)
        val = self.out(y.transpose(1, 2).reshape(B, T, D))
        streams = carry + w * val.float().unsqueeze(-2)

        x, carry, w = ffn_read(streams)
        hidden = cross_spline(self.up(norm(x)), self.coeff, self.coupling, self.scale, one)
        return carry + w * self.down(hidden).float().unsqueeze(-2), v


class KANv4LM(PreTrainedModel):
    config_class = KANv4Config

    def __init__(self, config):
        super().__init__(config)
        d = config.width
        n = config.buckets
        u = min(n, config.vocab_size)
        self.emb = nn.Embedding(config.vocab_size, d)
        self.pairs = nn.Embedding(n + 2 * u, 96)
        self.lex = nn.Linear(288, d, bias=False)
        self.blocks = nn.ModuleList(KANv4Block(config, i == 0) for i in range(config.layers))
        self.reads = nn.ModuleList(StreamRead(d, i) for i in range(2 * config.layers))
        self.collapse = nn.Parameter(torch.zeros(2))
        self.final = nn.RMSNorm(d, eps=1e-6)
        self.kan_read = nn.Parameter(torch.zeros(9, d))
        self.readout = nn.Linear(d, config.vocab_size, bias=False)

        self.proj_lex_gate = nn.Parameter(torch.zeros(3, d))
        self.temp = nn.Parameter(torch.tensor([0.25, 0.4]))
        self.router = nn.Linear(d, 2)
        self.pointer = nn.Linear(d, 384, bias=False)
        self.gate = nn.Linear(d, 1)
        self.aux_suffix = nn.Parameter(torch.tensor([[0.0, 2.5], [1.0, 4.0], [1.5, 2.0]]))
        self.proj_cache = nn.Parameter(torch.zeros(1, d))
        self.aux_cache = nn.Parameter(torch.tensor([-1.5, 2.0, 1.0]))
        self.aux_vote = nn.Parameter(torch.tensor([0.2, 0.8, 0.8]))
        self.kan_evidence = nn.Parameter(torch.zeros(5, 3))
        self.proj_evidence = nn.Parameter(torch.zeros(3, d))

        nn.init.constant_(self.gate.bias, -2.5)
        nn.init.normal_(self.emb.weight, std=0.04)
        nn.init.zeros_(self.readout.weight)
        nn.init.normal_(self.pairs.weight, std=0.01)
        for block in self.blocks:
            nn.init.zeros_(block.out.weight)
            nn.init.zeros_(block.down.weight)

        pos = torch.outer(
            torch.arange(config.max_position_embeddings).float(),
            10000.0 ** (-torch.arange(32).float() / 32.0),
        ).repeat(1, 2)
        self.register_buffer("cos", pos.cos(), persistent=False)
        self.register_buffer("sin", pos.sin(), persistent=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, targets=None, **kwargs):
        ids = input_ids
        t = ids.shape[1]
        doc = (ids == 1).long().cumsum(1)
        one = (F.pad(doc, (1, 0), value=-1)[:, :t] == doc).unsqueeze(-1)
        two = (F.pad(doc, (2, 0), value=-1)[:, :t] == doc).unsqueeze(-1)
        prev = F.pad(ids[:, :-1], (1, 0), value=1)
        older = F.pad(prev[:, :-1], (1, 0), value=1)
        n = self.config.buckets
        u = min(n, self.config.vocab_size)
        pair = torch.stack(
            (
                (prev * 40503 + ids) % n,
                n + prev % n,
                n + u + older % n,
            ),
            -1,
        )
        token = self.emb(ids)
        memory = self.pairs(pair)
        bank = F.linear(norm(token), self.proj_lex_gate)
        gain = 2.0 * bank.float().sigmoid()
        memory = memory * gain.unsqueeze(-1).to(memory.dtype)
        x0 = norm(token + self.lex(memory.flatten(-2)))

        streams = x0.float().unsqueeze(-2).expand(-1, -1, 2, -1)
        v0 = None
        c_slice, s_slice = self.cos[:t], self.sin[:t]
        for i, block in enumerate(self.blocks):
            streams, v = block(
                streams, x0, v0, c_slice, s_slice, one, two, self.reads[2 * i], self.reads[2 * i + 1]
            )
            if v0 is None:
                v0 = v

        x = (streams * self.collapse.float().softmax(0)[:, None]).sum(-2)
        x = self.final(x.to(self.final.weight.dtype))
        head = x + spline7(x.clamp(-5.0, 5.0), self.kan_read)
        logits = self.readout(head)

        q, k, context = self.pointer(x).chunk(3, -1)
        k = k + F.pad(context[:, :-1], (0, 0, 1, 0)) * (ids != 1).unsqueeze(-1)
        q, k = [norm(a.reshape(*ids.shape, 2, 64).transpose(1, 2)) for a in (q, k)]
        scores = (q @ k.transpose(-2, -1)).float() * self.temp[None, :, None, None]
        valid = (doc[:, :, None] == doc[:, None, :]).tril()
        matched = valid
        longest = torch.zeros_like(valid)
        counts = []
        for r in range(1, 4):
            earlier = F.pad(ids, (r, 0), value=1)[:, :t]
            query = F.pad(ids, (r - 1, 0), value=1)[:, :t]
            within = F.pad(doc, (r, 0), value=-1)[:, :t] == doc
            matched = matched & within[:, None, :] & (query[:, :, None] == earlier[:, None, :])
            count_r = matched.sum(-1).float()
            counts.append(count_r)
            longest = torch.where((count_r > 0).unsqueeze(-1), matched, longest)
            scores = scores + self.aux_suffix[r - 1, :, None, None] * matched[:, None]
        heads = scores.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        weights = self.router(x).float().softmax(-1)
        copy = (heads * weights.transpose(1, 2).unsqueeze(-1)).sum(1)
        count = torch.stack(counts, -1)
        distribution = longest.float()
        distribution = distribution / distribution.sum(-1, keepdim=True).clamp_min(1e-7)
        trust = self.aux_cache * count.clamp_max(1.0)
        z = F.linear(x, self.proj_cache).float() + trust.sum(-1, keepdim=True)
        share = z.sigmoid() * (count[..., :1] > 0)
        copy = (1.0 - share) * copy + share * distribution
        evidence = self.aux_vote * count.clamp_max(1.0)
        evidence = evidence + delta3(count.log1p(), self.kan_evidence)
        query_score = F.linear(x, self.proj_evidence).float()
        evidence = evidence + query_score * count.clamp_max(1.0)
        gate = self.gate(x).float() + evidence.sum(-1, keepdim=True)

        if targets is not None:
            ll = -F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="none").view_as(ids)
            mass = (copy * (ids[:, None, :] == targets[:, :, None])).sum(-1)
            g = gate.squeeze(-1)
            return -torch.logaddexp(
                ll + F.logsigmoid(-g), mass.clamp_min(1e-35).log() + F.logsigmoid(g)
            ).mean()

        probs = logits.float().softmax(-1) * torch.sigmoid(-gate)
        probs = probs.scatter_add(-1, ids[:, None, :].expand_as(copy), copy * gate.sigmoid())
        return CausalLMOutput(logits=probs.clamp_min(1e-35).log())


KANv4Config.register_for_auto_class()
KANv4LM.register_for_auto_class("AutoModelForCausalLM")
