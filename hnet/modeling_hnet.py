"""H-Net de una etapa para el vocabulario de Minigolfo. Agrupamiento causal y coste fijo."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class HNetConfig(PretrainedConfig):
    model_type = "minigolfo_hnet"

    def __init__(self, **kw):
        super().__init__(**(dict(vocab_size=16384, hidden_size=640, inner=768, outer_layers=4,
                                 inner_layers=10, ff=2560, inner_ff=3168, lexical=128,
                                 buckets=131072, pointer=128, max_position_embeddings=1000,
                                 eos_token_id=1, bos_token_id=0, tie_word_embeddings=False,
                                 is_decoder=True, use_cache=False) | kw))


def linear(i, o, gain=1.):
    m = nn.Linear(i, o, bias=False)
    nn.init.normal_(m.weight, std=.02*gain)
    return m


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cs):
    x, y = x.chunk(2, -1)
    co, si = cs
    return torch.cat((x*co-y*si, x*si+y*co), -1)


class Block(nn.Module):
    def __init__(self, d, ff, depth):
        super().__init__()
        scale = (2*depth)**-.5
        self.qkv, self.proj = linear(d, 3*d), linear(d, d, scale)
        self.up, self.down = linear(d, ff), linear(ff, d, scale)
        self.gain = nn.Parameter(torch.full((d//64, 1, 1), 1.5))
        self.mix = nn.Parameter(torch.zeros(d))

    def forward(self, x, start, cs):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype)*start
        q, k, v = self.qkv(norm(x)).view(b, t, 3, d//64, 64).transpose(1, 3).unbind(2)
        q = rotate(norm(q), cs)*self.gain.to(q.dtype)
        a = F.scaled_dot_product_attention(q, rotate(norm(k), cs), v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.relu(self.up(norm(x))).square())


def boundaries(score):
    # Cada grupo de 20 tiene diez plazas. El prefijo indica si una decisión ya es obligatoria.
    positive = score > 0
    positive = positive | (torch.arange(score.size(1), device=score.device) == 0)
    vote = positive.view(len(score), -1, 20)
    n = vote.int().cumsum(-1, dtype=torch.int32)
    negative = torch.arange(1, 21, device=score.device) - n
    return torch.where(vote, n <= 10, negative > 10).view_as(score)


def ema(x, p):
    # Forma matricial por bloques de y[i] = p[i] x[i] + (1 - p[i]) y[i-1].
    b, k, d = x.shape
    with torch.autocast(x.device.type, enabled=False):
        z = F.pad(x.float(), (0, 0, 0, -k % 32)).view(b, -1, 32, d)
        q = F.pad(p.float().clamp(1e-4, 1-1e-4), (0, -k % 32)).view(b, -1, 32)
        s = (-q).log1p().cumsum(-1)

        def weights(u):
            i = torch.arange(u.size(-1), device=u.device)
            return (u[..., None] - u[..., None, :]).masked_fill(i[:, None] < i, -torch.inf).exp()

        y = weights(s) @ (q[..., None]*z)
        ends = weights(s[:, :, -1].cumsum(-1)) @ y[:, :, -1]
        y = y + s.exp()[..., None]*F.pad(ends[:, :-1], (0, 0, 1, 0))[:, :, None]
        return y.flatten(1, 2)[:, :k].to(x.dtype)


def gather(x, pos):
    return x.gather(1, pos[..., None].expand(-1, -1, x.size(-1)))


class HNetLM(PreTrainedModel):
    config_class = HNetConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.pairs = nn.Embedding(c.buckets, c.lexical)
        for e in (self.tokens, self.pairs):
            nn.init.normal_(e.weight, std=.02)
        self.lex, self.lex_gate = linear(c.lexical, d), linear(d, 1, 0)
        self.encoder, self.decoder = [nn.ModuleList(Block(d, c.ff, 2*c.outer_layers)
                                      for _ in range(c.outer_layers)) for _ in range(2)]
        self.skip = nn.Parameter(torch.full((c.outer_layers, d), .1))
        self.qk, self.anticipate = linear(d, 2*d), linear(d, 1, 0)
        self.register_buffer("threshold", torch.zeros(()))
        self.reduce, self.expand = linear(d, c.inner), linear(c.inner, d)
        self.inner = nn.ModuleList(Block(c.inner, c.inner_ff, c.inner_layers) for _ in range(c.inner_layers))
        self.bypass = linear(d, d)
        self.head = linear(d, c.vocab_size, .4)
        self.copy_qkv, self.copy_gate = linear(d, 3*c.pointer), linear(d, 1, 0)
        with torch.no_grad():
            self.qk.weight.copy_(torch.eye(d).repeat(2, 1))
            nn.init.eye_(self.bypass.weight)
        self.post_init()

    def _init_weights(self, module):
        pass  # Las capas ya se inicializan según su función y profundidad.

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def features(self, ids):
        b, t = ids.shape
        prev = F.pad(ids[:, :-1], (1, 0), value=1)
        pair = ((prev*64513) ^ (ids*92821)) % self.config.buckets
        w = norm(self.tokens(ids))
        z = self.lex(norm(self.pairs(pair)))
        x = w.to(z.dtype) + (self.lex_gate(w)-1.5).sigmoid()*z
        pos = torch.arange(t, device=x.device)
        phase = pos[:, None] * 10000.**(-torch.arange(32, device=x.device)/32)
        cs = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        start, saved = x, []
        for layer in self.encoder:
            saved.append(x)
            x = layer(x, start, cs)
        x = norm(x)
        q, k = F.normalize(self.qk(x).float().view(b, t, 2, -1), dim=-1).unbind(2)
        score = self.anticipate(x).squeeze(-1).float() - 2*F.pad((q[:, :-1]*k[:, 1:]).sum(-1), (1, 0))
        keep = boundaries(score-self.threshold)
        p = (score-self.threshold).sigmoid().masked_fill(pos == 0, 1.)
        index = (pos+t*(~keep).int()).argsort(-1)[:, :t//2]
        slow = origin = self.reduce(gather(x, index))
        inner_cs = cs[0][:t//2], cs[1][:t//2]
        for layer in self.inner:
            slow = layer(slow, origin, inner_cs)
        slow = ema(self.expand(norm(slow)), p.gather(1, index))
        restored = gather(slow, keep.long().cumsum(1)-1)
        confidence = torch.where(keep, p, 1-p)
        ste = 1 + (confidence-confidence.detach())
        x = self.bypass(x) + restored*ste[..., None].to(restored.dtype)
        start = x
        for i, layer in enumerate(self.decoder):
            x = layer(x + saved[-1-i]*self.skip[i].to(x.dtype), start, cs)
        return norm(x), score, keep

    def readout(self, ids):
        t = ids.size(1)
        x, score, keep = self.features(F.pad(ids, (0, -t % 20), value=1))
        x = x[:, :t]
        # El valor en la posición i es el ID ya leído. Su clave usa también el prefijo anterior.
        q, k, v = self.copy_qkv(x).chunk(3, -1)
        key = v + F.pad(k[:, :-1], (0, 0, 1, 0))
        a = (norm(q) @ norm(key).mT).float() * q.size(-1)**-.5
        pos = torch.arange(t, device=x.device)
        copy = a.masked_fill(pos[:, None] < pos, -torch.inf).softmax(-1)
        gate = self.copy_gate(x).squeeze(-1).float() - 2.
        return self.head(x), copy, gate, score[:, :t], keep[:, :t]

    def objective(self, ids, y):
        logits, copy, gate, score, keep = self.readout(ids)
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        matched = (copy*(y[..., None] == ids[:, None, :])).sum(-1)
        loss = -torch.logaddexp(F.logsigmoid(-gate)-ce, F.logsigmoid(gate)+matched.clamp_min(1e-30).log())
        # Esta señal de dificultad solo interviene tras la predicción.
        surprise = (loss.detach()/(2*loss.detach().mean().clamp_min(.01))).clamp(0, 1)
        aux = F.binary_cross_entropy_with_logits(score, surprise)
        return loss.mean()+.06*aux, loss.detach().mean(), score.detach(), keep.detach()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno por la derecha")
        logits, copy, gate, _, _ = self.readout(input_ids)
        prob = logits.float().softmax(-1)*(-gate).sigmoid()[..., None]
        idx = input_ids[:, None, :].expand_as(copy)
        out = prob.scatter_add(-1, idx, copy*gate.sigmoid()[..., None]).clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(out[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=out)


HNetConfig.register_for_auto_class()
HNetLM.register_for_auto_class("AutoModelForCausalLM")
