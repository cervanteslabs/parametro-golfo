"""Paola-Golfo: Transformer causal con atencion de ventana deslizante y memoria de copia de documento.

Codigo original para Parametro MiniGolfo.

Idea central
------------
* Se entrena con filas de 1.000 tokens, pero la atencion es de ventana deslizante de 1.000 tokens
  (cada token ve como mucho los 999 anteriores del mismo documento). Por ser RoPE relativo, un
  token en la posicion 5.000 ve exactamente lo mismo que vio en el entreno: no hay extrapolacion.
  Asi el modelo admite contextos largos en inferencia (max_position_embeddings = 16.384) y cada
  token del examen dispone de 999 tokens de contexto en lugar de los ~500 de media que deja
  el ventaneo de 1.000 de lm-eval.
* Memoria de copia del documento: un puntero aprendido sobre todo el documento anterior
  (q.k de dimension 64) con un sesgo exacto por longitud de coincidencia de sufijos (1..K tokens).
  La distribucion final mezcla la del vocabulario y la del puntero con una puerta aprendida que
  tambien ve la longitud maxima de coincidencia. En inferencia la memoria abarca el documento
  entero que entra en la ventana de lm-eval, no solo los ultimos 1.000 tokens.
* Entrada lexica: embedding de token + embedding hash de bigramas (consulta sin matmul).
* Bloques: pre-RMSNorm, QK-norm, RoPE, GQA, mezcla residual de valores con la capa 0,
  re-inyeccion aprendida de x0 en cada capa, MLP ReLU^2, cabeza no atada con softcap.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class PaolaGolfoConfig(PretrainedConfig):
    model_type = "paola_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 14,
        num_attention_heads: int = 10,
        num_key_value_heads: int = 5,
        intermediate_size: int = 2560,
        window: int = 1000,
        max_position_embeddings: int = 16384,
        rope_theta: float = 10000.0,
        bigram_buckets: int = 65521,
        bigram_dim: int = 64,
        trigram_buckets: int = 0,
        trigram_dim: int = 64,
        cache_dim: int = 64,
        match_max: int = 8,
        softcap: float = 30.0,
        block_q: int = 1024,
        share_embed: bool = False,
        unet: bool = False,
        head_zero: bool = False,
        moe_experts: int = 0,
        moe_topk: int = 2,
        moe_width: int = 576,
        moe_shared: int = 1152,
        moe_center: bool = False,
        ngram_cmin: int = 3,
        ngram_cmax: int = 0,
        ngram_sizes: dict | None = None,
        ngram_gate_hidden: int = 64,
        ngram_joint: bool = False,
        lex_tables: int = 0,
        lex_buckets: int = 131072,
        lex_dim: int = 96,
        lex_ple_rank: int = 48,
        lex_mid_inject: bool = True,
        engram_layers: list | None = None,
        engram_post: bool = True,
        engram_tables: int = 6,
        engram_buckets: int = 65536,
        engram_dim: int = 32,
        rosa0: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kw,
    ):
        kw.setdefault("tie_word_embeddings", False)
        kw.setdefault("use_cache", False)
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kw)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.window = window
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.bigram_buckets = bigram_buckets
        self.bigram_dim = bigram_dim
        self.trigram_buckets = trigram_buckets
        self.trigram_dim = trigram_dim
        self.cache_dim = cache_dim
        self.match_max = match_max
        self.softcap = softcap
        self.block_q = block_q
        self.share_embed = share_embed
        self.unet = unet
        self.head_zero = head_zero
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_width = moe_width
        self.moe_shared = moe_shared
        self.moe_center = moe_center
        # memoria de n-gramas (0 = apagada): tablas de conteo de las filas de entreno vistas, ver ngram_tablas.py
        self.ngram_cmin = ngram_cmin
        self.ngram_cmax = ngram_cmax
        self.ngram_sizes = ngram_sizes or {}
        self.ngram_gate_hidden = ngram_gate_hidden
        self.ngram_joint = ngram_joint  # compuerta entrenada con la red (mira su estado oculto)
        # memoria lexica de alberti-v4 (Iznardo, Apache-2.0): lex_v6 + PLE + inyeccion media + Engram + ROSA capa 0
        self.lex_tables = lex_tables
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.lex_ple_rank = lex_ple_rank
        self.lex_mid_inject = lex_mid_inject
        self.engram_layers = list(engram_layers or [])
        self.engram_post = engram_post
        self.engram_tables = engram_tables
        self.engram_buckets = engram_buckets
        self.engram_dim = engram_dim
        self.rosa0 = rosa0


# ------------------------------------------------------------------------------------------- memoria de n-gramas
# Mismas constantes que ngram_tablas.py, escritas como int64 (la multiplicacion de int64 da los mismos 64 bits bajos
# que la de uint64). Las claves se guardan con el bit 63 cambiado, asi el orden con signo es el orden sin signo.
_NG_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG_M2 = 0x94D049BB133111EB - (1 << 64)
_NG_LOW = (1 << 14) - 1
_NG_SIGN = -(1 << 63)


def _shr(x: torch.Tensor, k: int) -> torch.Tensor:
    """Desplazamiento logico a la derecha sobre int64."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def ng_hash(ids: torch.Tensor, c: int) -> torch.Tensor:
    """Clave del contexto de c tokens que acaba en cada posicion t (ids[t-c+1..t]); valida para t >= c-1."""
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c)
    for k in range(c):
        h = h * _NG_P + xp[:, k:k + t]
    h = h ^ _shr(h, 30)
    h = h * _NG_M1
    h = h ^ _shr(h, 27)
    h = h * _NG_M2
    h = h ^ _shr(h, 31)
    return (h & ~_NG_LOW) ^ _NG_SIGN


def _ng_find(keys: torch.Tensor, q: torch.Tensor):
    i = torch.searchsorted(keys, q)
    ic = i.clamp_max(keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


def doc_ids(ids: torch.Tensor, eos: int) -> torch.Tensor:
    # Cada <eos> abre documento (en el examen el prefijo <eos> precede al texto, igual que en el entreno).
    return torch.cumsum((ids == eos).int(), dim=-1)


def block_mask(doc: torch.Tensor, q0: int, q1: int, k0: int, k1: int, window: int, strict: bool) -> torch.Tensor:
    """Mascara [B, q, k]: mismo documento, causal (estricta o no) y dentro de la ventana."""
    dev = doc.device
    qi = torch.arange(q0, q1, device=dev)[:, None]
    kj = torch.arange(k0, k1, device=dev)[None, :]
    causal = (kj < qi) if strict else (kj <= qi)
    if window > 0:
        causal = causal & (kj > qi - window)
    same = doc[:, q0:q1, None] == doc[:, None, k0:k1]
    return same & causal[None]


# ------------------------------------------------------------------ memoria lexica copiada de alberti-v4 (Iznardo)
# Origen: Iznardo/parametro-golfo@f2c477a (modeling_w7.py, Apache-2.0), via Neorichi@f8849b3. Copiado con permiso de la
# licencia; cambios: solo lo necesario para encajarlo en Paola-Golfo (sin MorphEmbed).
def _gpt2_unicode_to_bytes() -> dict:
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_lex_tables(vocab: dict) -> dict:
    """Tablas canonica / sufijo3 / prefijo3 / sufijo4 por token (ByteLevel UTF-8 estricto), como alberti-v4."""
    import unicodedata
    v_size = len(vocab)
    u2b = _gpt2_unicode_to_bytes()
    maps = [dict(), dict(), dict(), dict()]
    nxt = [2, 2, 2, 2]
    tbls = [[0] * v_size for _ in range(4)]
    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            for tb in tbls:
                tb[tid] = tid
            continue
        try:
            decoded = bytes(u2b[ch] for ch in tok_s).decode("utf-8", errors="strict")
            c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
            if not c:
                c = decoded.casefold()
            keys = [c, c[-3:] if len(c) >= 3 else c, c[:3] if len(c) >= 3 else c, c[-4:] if len(c) >= 4 else c]
        except (KeyError, UnicodeDecodeError):
            keys = [f"__raw_frag_{tid}"] * 4
        for j, k in enumerate(keys):
            if k not in maps[j]:
                maps[j][k] = nxt[j]
                nxt[j] += 1
            tbls[j][tid] = maps[j][k]
    names = ("canon_table", "suffix_table", "prefix_table", "suffix4_table")
    return {nm: torch.tensor(tb, dtype=torch.long) for nm, tb in zip(names, tbls)}


def _top_primes_below(limit: int, k: int) -> list:
    primes = []
    n = max(3, int(limit) - 1)
    if n % 2 == 0:
        n -= 1
    while len(primes) < k and n >= 3:
        is_p = True
        d = 3
        while d * d <= n:
            if n % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            primes.append(n)
        n -= 2
    while len(primes) < k:
        primes.append(max(2, limit))
    return primes


def apply_dyn_dropout(x: torch.Tensor, p, training: bool) -> torch.Tensor:
    """Dropout con probabilidad en tensor 0-D (sin recompilar al cambiar el calendario)."""
    if not training:
        return x
    if isinstance(p, (int, float)):
        return F.dropout(x, p=float(p), training=True) if p > 0.0 else x
    keep = (1.0 - p).clamp_min(1e-4)
    mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) >= p).to(x.dtype)
    return x * (mask / keep.to(x.dtype))


class CausalCanonConv(nn.Module):
    """Convolucion causal por canal (inicio identidad) que se corta en <eos>."""

    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x, doc_id):
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = F.pad(doc_id[:, off:] == doc_id[:, :-off], (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class EngramModule(nn.Module):
    """Memoria Engram por profundidad (6 tablas hash, signo +-1, compuerta por producto con el contexto, conv k=4)."""

    def __init__(self, d: int, n_tables: int = 6, buckets: int = 65536, dim: int = 32, salt: int = 0):
        super().__init__()
        self.n_tables = n_tables
        self.salt = salt
        self.mods = _top_primes_below(buckets - salt * 131, n_tables)
        self.embs = nn.ModuleList(nn.Embedding(m, dim) for m in self.mods)
        in_d = n_tables * dim
        self.k_proj = nn.Linear(in_d, d, bias=False)
        self.v_proj = nn.Linear(in_d, d, bias=False)
        self.conv = CausalCanonConv(d, k=4)
        self.scale = nn.Parameter(torch.zeros(d))

    def forward(self, h, ids, cid, doc_id, eos: int, drop_p=0.0):
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        s = self.salt + 1
        h_raw = [
            cprev1 * (32771 + 17 * s) + cid,
            cid * (40503 + 29 * s) + cprev1 * 131,
            cprev2 * (68917 + 31 * s) + cprev1 * 31337 + cid,
            cprev2 * (92821 + 37 * s) + cprev1 * 17923 + cid * 7,
            cprev2 * (104729 + 41 * s) + cid,
            prev1 * (52433 + 43 * s) + ids,
        ]
        parts = []
        for i, (tbl, hv) in enumerate(zip(self.embs, h_raw[: self.n_tables])):
            e = rms(tbl(hv % self.mods[i]))
            sgn = 1.0 - 2.0 * (((hv * 2654435761 + 17 * (i + 1)) >> 16) & 1).to(e.dtype)
            parts.append(e * sgn.unsqueeze(-1))
        cat = apply_dyn_dropout(torch.cat(parts, dim=-1), drop_p, self.training)
        k_vec = rms(self.k_proj(cat))
        v_vec = self.v_proj(cat)
        dot = (rms(h) * k_vec).sum(dim=-1, keepdim=True) / math.sqrt(h.size(-1))
        g = torch.sigmoid(dot - 1.5).to(h.dtype)
        return h + self.scale.to(h.dtype) * self.conv(v_vec * g, doc_id)


def doubling_suffix_lengths(seq_ids, strict_prev, eos: int):
    """Longitud exacta del sufijo comun mas largo (hasta 16) entre t y cada j<t del mismo documento."""
    t = seq_ids.size(1)
    length = (strict_prev & (seq_ids[:, :, None] == seq_ids[:, None, :]) & (seq_ids[:, :, None] != eos)).to(torch.int32)
    for span in (1, 2, 4, 8):
        if span < t:
            prev = F.pad(length[:, :-span, :-span], (span, 0, span, 0))
            length = torch.where(length == span, length + prev, length)
    return length


_FLEX = None


def _flex():
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def train_block_mask(doc: torch.Tensor, window: int):
    """Mascara de bloques para flex attention, equivalente a block_mask(..., strict=False)."""
    from torch.nn.attention.flex_attention import create_block_mask
    b, t = doc.shape

    def mask_mod(bi, h, q, k):
        return (k <= q) & (k > q - window) & (doc[bi, q] == doc[bi, k])
    return create_block_mask(mask_mod, b, None, t, t, device=doc.device, BLOCK_SIZE=128)


class Attention(nn.Module):
    def __init__(self, c: PaolaGolfoConfig, layer: int):
        super().__init__()
        d = c.hidden_size
        self.h, self.kvh = c.num_attention_heads, c.num_key_value_heads
        self.hd = d // self.h
        self.window = c.window
        self.block_q = c.block_q
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * self.kvh * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.qgain = nn.Parameter(torch.full((self.h, 1, 1), 1.0))
        self.vmix = nn.Parameter(torch.tensor(0.5)) if layer > 0 else None

    def forward(self, x, cos, sin, doc, v0, bm=None):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k, v = self.kv(x).view(b, t, 2, self.kvh, self.hd).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        if v0 is None:
            v0 = v
        elif self.vmix is not None:
            lam = self.vmix.to(v.dtype)
            v = (1 - lam) * v + lam * v0
        q = rope(rms(q), cos, sin) * self.qgain.to(q.dtype)
        k = rope(rms(k), cos, sin)
        if bm is not None:
            # entreno: flex attention con mascara de bloques (misma mascara: documento + causal + ventana)
            y = _flex()(q, k, v, block_mask=bm, enable_gqa=True)
            return self.o(y.transpose(1, 2).reshape(b, t, d)), v0
        rep = self.h // self.kvh
        k = k.repeat_interleave(rep, dim=1)
        vv = v.repeat_interleave(rep, dim=1)
        if t <= self.window:
            m = block_mask(doc, 0, t, 0, t, 0, strict=False)
            y = F.scaled_dot_product_attention(q, k, vv, attn_mask=m[:, None])
        else:
            outs = []
            for s in range(0, t, self.block_q):
                e = min(t, s + self.block_q)
                ks = max(0, s - self.window + 1)
                m = block_mask(doc, s, e, ks, e, self.window, strict=False)
                outs.append(F.scaled_dot_product_attention(q[:, :, s:e], k[:, :, ks:e], vv[:, :, ks:e], attn_mask=m[:, None]))
            y = torch.cat(outs, dim=2)
        y = y.transpose(1, 2).reshape(b, t, d)
        return self.o(y), v0


class MLP(nn.Module):
    def __init__(self, c: PaolaGolfoConfig, width: int | None = None):
        super().__init__()
        w = width or c.intermediate_size
        self.up = nn.Linear(c.hidden_size, w, bias=False)
        self.down = nn.Linear(w, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())


class MoE(nn.Module):
    """Experto compartido + top-k de E expertos ReLU^2 pequenos.

    Router lineal con puntuacion sigmoide; la eleccion usa puntuacion + sesgo de reparto (buffer `bal`, sin
    gradiente, lo ajusta el entreno segun la carga) y los pesos de mezcla son las puntuaciones elegidas
    normalizadas (sin el sesgo). En entreno deja en `_aux` una perdida de equilibrio pequena.
    Los expertos se ejecutan juntos con bmm sobre huecos de capacidad fija.
    """

    def __init__(self, c: PaolaGolfoConfig):
        super().__init__()
        d, E, w, S = c.hidden_size, c.moe_experts, c.moe_width, c.moe_shared
        self.E, self.k = E, c.moe_topk
        self.cap = 1.25
        # Router centrado: se resta la media de los logits de cada token. Sin esto, en las primeras capas
        # todos los logits suben a la vez (~+20), la sigmoide se satura, las puntuaciones quedan iguales y
        # el reparto deja de depender del token (visto en el entreno n. 6, capas 0-4).
        self.center = bool(getattr(c, "moe_center", False))
        self.shared = None
        if S > 0:
            self.shared = MLP(c, S)
        self.router = nn.Linear(d, E, bias=False)
        self.w_up = nn.Parameter(torch.randn(E, d, w) * 0.02)
        self.w_down = nn.Parameter(torch.zeros(E, w, d))
        self.register_buffer("bal", torch.zeros(E))
        self.register_buffer("load", torch.zeros(E), persistent=False)

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1])
        n = xf.size(0)
        # puntuacion sigmoide (acotada en (0,1): el sesgo de reparto pesa lo mismo durante todo el entreno)
        lg = self.router(xf).float()
        if self.center:
            lg = lg - lg.mean(-1, keepdim=True)
        s = torch.sigmoid(lg)  # [n, E]
        sel = (s + self.bal).topk(self.k, dim=-1).indices  # [n, k]
        gs = s.gather(-1, sel)
        gate = gs / gs.sum(-1, keepdim=True).clamp_min(1e-9)  # [n, k]
        fe = sel.reshape(-1)
        ones = torch.ones_like(fe, dtype=torch.float32)
        if self.training:
            with torch.no_grad():
                self.load.index_add_(0, fe, ones)
                f = torch.zeros(self.E, device=xf.device).index_add_(0, fe, ones) / fe.numel()
            # perdida auxiliar de equilibrio: E * sum_e (fraccion de asignaciones) * (probabilidad media)
            pmean = (s / s.sum(-1, keepdim=True).clamp_min(1e-9)).mean(0)
            self._aux = self.E * (f * pmean).sum()
        # Reparto con capacidad fija (formas estaticas, sin sincronizar con la CPU): cada experto tiene C huecos.
        # Entreno: C = 1,25 x la carga media (lo que no cabe se queda solo con el experto compartido y su otro
        # experto). Inferencia: C = n, no se descarta ningun token.
        E, k = self.E, self.k
        M_ = n * k
        C = int(math.ceil(M_ / E * self.cap)) if self.training else n
        C = min(C, n)
        order = torch.argsort(fe, stable=True)
        fs = fe[order]
        counts = torch.zeros(E, device=xf.device, dtype=torch.long).index_add_(0, fe, torch.ones_like(fe))
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(M_, device=xf.device) - start[fs]
        keep = pos < C
        dump = E * C
        slot = torch.where(keep, fs * C + pos, torch.full_like(pos, dump))
        tok = order // k
        # mapa hueco -> token (los huecos vacios apuntan a una fila de ceros)
        tokmap = torch.full((dump + 1,), n, device=xf.device, dtype=torch.long).index_copy_(0, slot, tok)[:dump]
        dt = torch.bfloat16 if xf.is_cuda else xf.dtype
        xpad = torch.cat([xf.to(dt), xf.new_zeros(1, shp[-1], dtype=dt)], 0)
        xb = xpad[tokmap].view(E, C, -1)
        h = torch.bmm(xb, self.w_up.to(dt))
        h = F.relu(h).square().to(dt)
        yb = torch.bmm(h, self.w_down.to(dt)).view(dump, -1)
        ypad = torch.cat([yb, yb.new_zeros(1, yb.size(-1))], 0)
        ys = ypad[slot]  # [M_, d] en el orden ordenado; descartados = 0
        gw = gate.reshape(-1)[order]
        ys = ys * gw[:, None].to(ys.dtype)
        out = torch.zeros(n, shp[-1], device=xf.device, dtype=ys.dtype).index_add_(0, tok, ys)
        if self.shared is not None:
            out = out + self.shared(xf).to(out.dtype)
        return out.reshape(shp)


class Block(nn.Module):
    def __init__(self, c: PaolaGolfoConfig, layer: int):
        super().__init__()
        self.attn = Attention(c, layer)
        self.mlp = MoE(c) if getattr(c, "moe_experts", 0) > 0 else MLP(c)
        self.x0mix = nn.Parameter(torch.zeros(c.hidden_size))

    def forward(self, x, x0, cos, sin, doc, v0, bm=None):
        x = x + self.x0mix.to(x.dtype) * x0
        a, v0 = self.attn(rms(x), cos, sin, doc, v0, bm)
        x = x + a
        x = x + self.mlp(rms(x))
        return x, v0


class PaolaGolfoForCausalLM(PreTrainedModel):
    config_class = PaolaGolfoConfig
    base_model_prefix = "paola"
    _no_split_modules = ["Block"]
    _supports_sdpa = True

    def __init__(self, config: PaolaGolfoConfig):
        super().__init__(config)
        c = config
        d = c.hidden_size
        self.embed = nn.Embedding(c.vocab_size, d)
        self.bigram = nn.Embedding(c.bigram_buckets, c.bigram_dim)
        self.bigram_proj = nn.Linear(c.bigram_dim, d, bias=False)
        if c.trigram_buckets:
            self.trigram = nn.Embedding(c.trigram_buckets, c.trigram_dim)
            self.trigram_proj = nn.Linear(c.trigram_dim, d, bias=False)
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.num_hidden_layers))
        if getattr(c, "unet", False):
            self.skip_w = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if getattr(c, "share_embed", False):
            # salida = entrada compartida (cuenta 10,5 M parametros menos); escala aprendida en log
            if getattr(c, "head_zero", False):
                self.head_scale = nn.Parameter(torch.tensor(0.0))  # logits 0 al empezar, como la cabeza a cero
            else:
                self.head_lgain = nn.Parameter(torch.tensor(-0.5 * math.log(d)))
        else:
            self.head = nn.Linear(d, c.vocab_size, bias=False)
        # memoria de copia
        self.cq = nn.Linear(d, c.cache_dim, bias=False)
        self.ck = nn.Linear(d, c.cache_dim, bias=False)
        self.ctemp = nn.Parameter(torch.tensor(math.log(8.0)))
        self.match_bias = nn.Parameter(torch.linspace(0.5, 3.0, c.match_max))  # bonus acumulado por longitud >= k
        self.null_bias = nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Linear(d, 1, bias=True)
        self.gate_len = nn.Parameter(torch.zeros(c.match_max + 1))
        # memoria de n-gramas: tablas congeladas (buffers) + compuerta pequena que reparte la probabilidad
        self.ng_orders = list(range(c.ngram_cmin, c.ngram_cmax + 1)) if getattr(c, "ngram_cmax", 0) else []
        self.ng_joint = bool(getattr(c, "ngram_joint", False))
        self.ng_tables = bool(getattr(c, "ngram_sizes", None))  # en el entreno conjunto las tablas van aparte
        for o in (self.ng_orders if self.ng_tables else []):
            n_ctx, n_par = c.ngram_sizes[str(o)]
            self.register_buffer(f"ng_ck{o}", torch.zeros(n_ctx, dtype=torch.int64))  # claves de contexto
            self.register_buffer(f"ng_cb{o}", torch.zeros(n_ctx, dtype=torch.int32))  # veces visto (todas)
            self.register_buffer(f"ng_cs{o}", torch.zeros(n_ctx, dtype=torch.int32))  # suma de siguientes guardados
            self.register_buffer(f"ng_pk{o}", torch.zeros(n_par, dtype=torch.int64))  # claves (contexto, siguiente)
            self.register_buffer(f"ng_pa{o}", torch.zeros(n_par, dtype=torch.int32))  # veces visto
        if self.ng_orders:
            nf = 3 * len(self.ng_orders) + (1 if self.ng_joint else 3)
            self.ng_g1 = nn.Linear(nf, c.ngram_gate_hidden)
            self.ng_g2 = nn.Linear(c.ngram_gate_hidden, 1 + len(self.ng_orders))
            if self.ng_joint:
                self.ng_gh = nn.Linear(d, 1 + len(self.ng_orders), bias=False)
        # memoria lexica de alberti-v4 (Iznardo): lex_v6 + PLE + inyeccion media + Engram + ROSA capa 0
        # probabilidad de dropout de la memoria lexica (0-D; el entreno la cambia en sitio, sin recompilar)
        self.register_buffer("lex_drop_t", torch.zeros(()), persistent=False)
        L = c.num_hidden_layers
        if getattr(c, "lex_tables", 0):
            self.lex_mods = _top_primes_below(c.lex_buckets, c.lex_tables)
            self.lex_embs = nn.ModuleList(nn.Embedding(m, c.lex_dim) for m in self.lex_mods)
            cat_d = c.lex_tables * c.lex_dim
            self.lex_proj = nn.Linear(cat_d, d, bias=False)
            self.lex_gates = nn.Linear(d, c.lex_tables, bias=False)
            if c.lex_mid_inject:
                self.lex_mid_proj = nn.Linear(cat_d, d, bias=False)
                self.lex_mid_gates = nn.Linear(d, c.lex_tables, bias=False)
            self.lex_ple_down = nn.Linear(cat_d, c.lex_ple_rank, bias=False)
            self.lex_ple_gates = nn.ModuleList(nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(L - 1))
            self.lex_ple_ups = nn.ModuleList(nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(L - 1))
            for nm in ("canon_table", "suffix_table", "prefix_table", "suffix4_table"):
                self.register_buffer(nm, torch.arange(c.vocab_size, dtype=torch.long))
        eng_l = list(getattr(c, "engram_layers", None) or [])
        if eng_l or getattr(c, "engram_post", False) and getattr(c, "lex_tables", 0):
            self.engram_layer_map = {int(li): i for i, li in enumerate(eng_l)}
            n_eng = len(eng_l) + (1 if c.engram_post else 0)
            self.engrams = nn.ModuleList(EngramModule(d, c.engram_tables, c.engram_buckets, c.engram_dim, salt=i)
                                         for i in range(n_eng))
        if getattr(c, "rosa0", False):
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        self.post_init()

    def load_lex_tables(self, tables: dict):
        for nm, v in tables.items():
            getattr(self, nm).copy_(v.to(getattr(self, nm).device))

    # ---------------------------------------------------------------- init
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    @torch.no_grad()
    def reset_for_training(self):
        for blk in self.layers:
            nn.init.zeros_(blk.attn.o.weight)
            if isinstance(blk.mlp, MoE):
                nn.init.zeros_(blk.mlp.w_down)
                nn.init.normal_(blk.mlp.w_up, 0.0, 0.02)
                if blk.mlp.shared is not None:
                    nn.init.zeros_(blk.mlp.shared.down.weight)
                blk.mlp.bal.zero_()
            else:
                nn.init.zeros_(blk.mlp.down.weight)
        if not getattr(self.config, "share_embed", False):
            nn.init.zeros_(self.head.weight)
        nn.init.normal_(self.embed.weight, 0.0, 1.0)
        nn.init.normal_(self.bigram.weight, 0.0, 1.0)
        nn.init.zeros_(self.bigram_proj.weight)
        if self.config.trigram_buckets:
            nn.init.normal_(self.trigram.weight, 0.0, 1.0)
            nn.init.zeros_(self.trigram_proj.weight)
        # memoria lexica: el mismo inicio que alberti-v4
        res_std = 0.02 / math.sqrt(2 * self.config.num_hidden_layers)
        if hasattr(self, "lex_embs"):
            for tbl in self.lex_embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.normal_(self.lex_proj.weight, 0.0, 0.02)
            nn.init.zeros_(self.lex_gates.weight)
            if hasattr(self, "lex_mid_proj"):
                nn.init.zeros_(self.lex_mid_gates.weight)
                nn.init.normal_(self.lex_mid_proj.weight, 0.0, res_std)
            nn.init.normal_(self.lex_ple_down.weight, 0.0, 0.02)
            for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
                nn.init.zeros_(gm.weight)
                nn.init.normal_(um.weight, 0.0, res_std)
        if hasattr(self, "engrams"):
            for eng in self.engrams:
                for tbl in eng.embs:
                    nn.init.normal_(tbl.weight, 0.0, 0.01)
                nn.init.normal_(eng.k_proj.weight, 0.0, 0.02)
                nn.init.normal_(eng.v_proj.weight, 0.0, res_std)
                nn.init.zeros_(eng.scale)
                eng.conv.weight.data.zero_()
                eng.conv.weight.data[0] = 1.0
        if hasattr(self, "rosa_scale"):
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.0)
        if self.ng_orders and self.ng_joint:
            nn.init.zeros_(self.ng_g2.weight)
            nn.init.constant_(self.ng_g2.bias, -2.0)
            self.ng_g2.bias.data[0] = 2.0
            nn.init.zeros_(self.ng_gh.weight)

    # ------------------------------------------------------------ features
    def _match_len(self, ids, doc, q0, q1, k0, k1):
        """Longitud de coincidencia de sufijos L[t, j] (0..K) entre el sufijo que acaba en t y el que acaba en j<t."""
        K = self.config.match_max
        b = ids.size(0)
        allowed = block_mask(doc, q0, q1, k0, k1, 0, strict=True)
        run = allowed & (ids[:, q0:q1, None] == ids[:, None, k0:k1])
        L = run.to(torch.int8)
        for s in range(1, K):
            # eq[t-s, j-s] con t in [q0,q1), j in [k0,k1); fuera de rango -> False
            qi = torch.arange(q0, q1, device=ids.device) - s
            kj = torch.arange(k0, k1, device=ids.device) - s
            qv, kv = qi >= 0, kj >= 0
            qi_c, kj_c = qi.clamp_min(0), kj.clamp_min(0)
            eq = (ids[:, qi_c, None] == ids[:, None, kj_c]) & (doc[:, qi_c, None] == doc[:, q0:q1, None]) & (doc[:, None, kj_c] == doc[:, None, k0:k1])
            eq = eq & qv[None, :, None] & kv[None, None, :]
            run = run & eq
            if not self.training and not bool(run.any()):
                break
            L = L + run.to(torch.int8)
        return L, allowed

    def _features(self, ids, seg=None):
        c = self.config
        x = self.embed(ids)
        prev = F.pad(ids[:, :-1], (1, 0), value=c.eos_token_id)
        if seg is not None:
            start = F.pad(seg[:, 1:] != seg[:, :-1], (1, 0), value=True)
            prev = torch.where(start, torch.full_like(prev, c.eos_token_id), prev)
        bi = (prev.long() * 16411 + ids.long()) % c.bigram_buckets
        x = rms(x) + self.bigram_proj(rms(self.bigram(bi)))
        if c.trigram_buckets:
            prev2 = F.pad(ids[:, :-2], (2, 0), value=c.eos_token_id)
            prev2 = torch.where(prev == c.eos_token_id, torch.full_like(prev2, c.eos_token_id), prev2)
            if seg is not None:
                start1 = F.pad(start[:, :-1], (1, 0), value=True)
                prev2 = torch.where(start1, torch.full_like(prev2, c.eos_token_id), prev2)
            tri = (prev2.long() * 268_435_399 + prev.long() * 16411 + ids.long()) % c.trigram_buckets
            x = x + self.trigram_proj(rms(self.trigram(tri)))
        return x

    def hidden(self, ids, seg=None, bm=None):
        c = self.config
        b, t = ids.shape
        doc = doc_ids(ids, c.eos_token_id)
        if seg is not None:
            # segmentos de entreno encadenado: filas que no continuan a la anterior no se ven entre si
            doc = doc + seg.to(doc.dtype) * (t + 1)
        pos = torch.arange(t, device=ids.device, dtype=torch.float32)
        half = (c.hidden_size // c.num_attention_heads) // 2
        inv = c.rope_theta ** (-torch.arange(half, device=ids.device, dtype=torch.float32) / half)
        ph = pos[:, None] * inv[None, :]
        x = self._features(ids, seg)
        lex = None
        if hasattr(self, "lex_embs"):
            assert seg is None, "la memoria lexica va con --stitch 1"
            x, lex = self._lex_in(ids, x)
        if hasattr(self, "rosa_scale"):
            x = self._rosa0(ids, x, doc)
        cos, sin = ph.cos()[None, None].to(x.dtype), ph.sin()[None, None].to(x.dtype)
        x0 = x
        v0 = None
        unet = getattr(c, "unet", False)
        nl = len(self.layers)
        ne = nl // 2
        saved = []
        eng = getattr(self, "engrams", None)
        for i, blk in enumerate(self.layers):
            if lex is not None:
                parts, u_ple, cid = lex
                if i >= 1:
                    g = torch.sigmoid(self.lex_ple_gates[i - 1](rms(x)) - 2.0)
                    x = x + self.lex_ple_ups[i - 1](u_ple * g)
                if hasattr(self, "lex_mid_proj") and i == ne:
                    gm = torch.sigmoid(self.lex_mid_gates(rms(x)) - 2.0)
                    x = x + self.lex_mid_proj(torch.cat([p * gm[..., k:k + 1] for k, p in enumerate(parts)], -1))
            if unet and i >= nl - ne:
                x = x + self.skip_w[nl - 1 - i].to(x.dtype) * saved[nl - 1 - i]
            x, v0 = blk(x, x0, cos, sin, doc, v0, bm)
            if eng is not None and i in self.engram_layer_map:
                x = eng[self.engram_layer_map[i]](x, ids, lex[2], doc, c.eos_token_id, self.lex_drop_t)
            if unet and i < ne:
                saved.append(x)
        if eng is not None and c.engram_post:
            x = eng[-1](x, ids, lex[2], doc, c.eos_token_id, self.lex_drop_t)
        return rms(x), doc

    def _lex_in(self, ids, x):
        """lex_v6 de alberti-v4: 10 tablas hash de n-gramas (crudos, canonicos, sufijos/prefijos) con compuerta."""
        eos = self.config.eos_token_id
        e = ids == eos
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(e, eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill(e | (prev1 == eos), eos)
        prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(e | (prev1 == eos) | (prev2 == eos), eos)
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(e, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill(e | (prev1 == eos), eos)
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(e | (prev1 == eos) | (prev2 == eos), eos)
        cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
            e | (prev1 == eos) | (prev2 == eos) | (prev3 == eos), eos)
        suf3, pref3, suf4 = self.suffix_table[ids], self.prefix_table[ids], self.suffix4_table[ids]
        suf4_prev1 = F.pad(suf4[:, :-1], (1, 0), value=eos).masked_fill(e, eos)
        m = self.lex_mods
        idxs = [
            (prev1 * 40503 + ids) % m[0],
            (cid * 32771 + cprev1) % m[1],
            (cprev2 * 68917 + cprev1 * 31337 + cid) % m[2],
            (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % m[3],
            (cprev2 * 92821 + cid) % m[4],
            (cprev1 * 65599 + suf3) % m[5],
            (prev2 * 104729 + prev1 * 40503 + ids) % m[6],
            (cprev1 * 92821 + pref3 * 31337 + suf3) % m[7],
            (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % m[8],
            (suf4_prev1 * 65599 + suf4) % m[9],
        ]
        parts = [apply_dyn_dropout(rms(tbl(ix)), self.lex_drop_t, self.training) for tbl, ix in zip(self.lex_embs, idxs)]
        g = torch.sigmoid(self.lex_gates(x) - 1.5)
        x = x + self.lex_proj(torch.cat([p * g[..., k:k + 1] for k, p in enumerate(parts)], -1))
        u_ple = rms(self.lex_ple_down(torch.cat(parts, -1)))
        return x, (parts, u_ple, cid)

    def _rosa0(self, ids, x, doc):
        """ROSA de alberti-v4 en la capa 0: embedding del token que siguio a la coincidencia de sufijo mas larga."""
        eos = self.config.eos_token_id
        t = ids.size(1)
        tri = torch.ones(t, t, dtype=torch.bool, device=ids.device).tril(-1)
        strict_prev = (doc[:, :, None] == doc[:, None, :]) & tri
        cont = F.pad(ids[:, 1:], (0, 1), value=0)
        with torch.no_grad():
            length = doubling_suffix_lengths(ids, strict_prev, eos).clamp(max=16)
            pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32)[None, None, :]
            prio = torch.where(length >= 2, (length - 1) * (t + 2) + pos_idx, torch.zeros_like(length))
            best_val, best_j = prio.max(dim=-1)
            has_b = best_val > 0
        pred = torch.where(has_b, cont.gather(-1, best_j.long()), ids)
        emb = rms(F.embedding(pred, self.embed.weight))
        gate = torch.sigmoid(self.rosa_gate(x) - 1.5).to(x.dtype)
        return x + (self.rosa_scale.to(x.dtype) * gate * has_b.unsqueeze(-1).to(x.dtype)) * emb

    def _gen_logits(self, h):
        if getattr(self.config, "share_embed", False):
            sc = self.head_scale if getattr(self.config, "head_zero", False) else self.head_lgain.exp()
            z = (F.linear(h, self.embed.weight.to(h.dtype)) * sc.to(h.dtype)).float()
        else:
            z = self.head(h).float()
        cap = self.config.softcap
        return cap * torch.tanh(z / cap)

    def _copy_block(self, h, ids, doc, q0, q1, k0, k1):
        """Para las consultas [q0,q1): pesos de copia sobre claves [k0,k1) (j<t) y masa nula. float32."""
        c = self.config
        L, allowed = self._match_len(ids, doc, q0, q1, k0, k1)
        q = rms(self.cq(h[:, q0:q1])).float()
        k = rms(self.ck(h[:, k0:k1])).float()
        s = (q @ k.transpose(1, 2)) * self.ctemp.exp()
        cum = torch.cumsum(self.match_bias, 0)
        bonus = torch.cat([cum.new_zeros(1), cum])[L.long()]
        s = (s + bonus).masked_fill(~allowed, float("-inf"))
        maxlen = L.amax(dim=-1) if L.size(-1) > 0 else torch.zeros(L.shape[:2], dtype=L.dtype, device=L.device)
        return s, maxlen, allowed

    # ---------------------------------------------------------- n-gramas
    def ng_context(self, ids):
        """Por orden: clave, encontrado, B (veces visto el contexto), S (suma de siguientes guardados). [b, t] cada uno."""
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

    def ng_weights(self, ctxs, ent, lmax):
        """Pesos de la mezcla [b, t, 1+ordenes]: red y cada orden presente. Sin mirar el objetivo."""
        t = ent.size(-1)
        pos = torch.log1p(torch.arange(t, device=ent.device, dtype=torch.float32))[None].expand_as(ent)
        fs, masks = [ent, lmax, pos], []
        for h, f, B, S in ctxs:
            ff = f.float()
            fs += [ff, ff * torch.log1p(B), ff * S / B]
            masks.append(f)
        x = torch.stack(fs, -1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x))).float()
        m = torch.stack([torch.ones_like(masks[0])] + masks, -1)
        return lg.masked_fill(~m, float("-inf")).softmax(-1)

    def ng_weights_joint(self, h, f, B, S):
        """Compuerta del modo conjunto: rasgos de conteo + estado oculto de la red. f, B, S [b, t, k]; B >= 1."""
        b, t = f.shape[:2]
        pos = torch.log1p(torch.arange(t, device=f.device, dtype=torch.float32))[None, :, None].expand(b, t, 1)
        ff = f.float()
        x = torch.cat([pos, ff, ff * torch.log1p(B), ff * S / B], -1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x.to(h.dtype)))).float() + self.ng_gh(h).float()
        m = torch.cat([torch.ones_like(f[..., :1]), f], -1)
        return lg.masked_fill(~m, float("-inf")).softmax(-1)

    def ng_target(self, ctxs, y):
        """A/B del objetivo para cada orden [b, t, n] (0 si no esta)."""
        out = []
        for o, (h, f, B, S) in zip(self.ng_orders, ctxs):
            ip, fp = _ng_find(getattr(self, f"ng_pk{o}"), h | y.long())
            out.append(torch.where(f & fp, getattr(self, f"ng_pa{o}")[ip], 0).float() / B)
        return torch.stack(out, -1)

    def _ngram_mix(self, ids, logp, h=None):
        """logp [b, t, V] de la red -> log de la mezcla con la memoria de n-gramas (distribucion normalizada)."""
        b, t, V = logp.shape
        p = logp.exp()
        ctxs = self.ng_context(ids)
        if self.ng_joint:
            f = torch.stack([c[1] for c in ctxs], -1)
            B = torch.stack([c[2] for c in ctxs], -1)
            S = torch.stack([c[3] for c in ctxs], -1)
            w = self.ng_weights_joint(h, f, B, S)
        else:
            ent = -(p * logp).sum(-1)
            lmax = logp.amax(-1)
            w = self.ng_weights(ctxs, ent, lmax)
        # la parte de cada orden que corresponde a siguientes no guardados (vistos 1 vez) vuelve a la red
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

    # --------------------------------------------------------------- train
    def loss_terms(self, ids, y, row_w=None, seg=None, tok_w=None, bm=None, ngf=None):
        """Devuelve (loss media ponderada, nll por token [B,T]) para entreno con filas de <= window tokens.

        ngf [B, T, 3k] (modo conjunto): por orden (B, S, A) de las tablas de filas ya vistas (ngram_feed.py)."""
        c = self.config
        h, doc = self.hidden(ids, seg, bm)
        z = self._gen_logits(h)
        logz = torch.logsumexp(z, -1)
        lp_gen = z.gather(-1, y[..., None]).squeeze(-1) - logz
        t = ids.size(1)
        s, maxlen, allowed = self._copy_block(h, ids, doc, 0, t, 0, t)
        nxt = F.pad(ids[:, 1:], (0, 1), value=-1)  # token que siguio a la clave j
        # nxt[j] = ids[j+1]; para j = t-1 desconocido en entreno -> y[t-1]; pero j<t estricto, nunca se usa j=t-1 en la fila t-1
        nb = torch.full_like(s[..., :1], 0.0) + self.null_bias.float()
        full = torch.cat([s, nb], -1).log_softmax(-1)
        hit = (nxt[:, None, :] == y[:, :, None])
        lp_copy = torch.logsumexp(torch.where(hit & allowed, full[..., :-1], -1e30), -1)
        lp_null = full[..., -1]
        g = self.gate(h).squeeze(-1).float() + self.gate_len[maxlen.long()]
        has = torch.isfinite(s).any(-1)
        g = g.masked_fill(~has, -1e4)
        lg, l1g = F.logsigmoid(g), F.logsigmoid(-g)
        # p = (1-g) pgen + g (p_null pgen + sum_hit a_j)
        lp_genmix = torch.logaddexp(l1g, lg + lp_null) + lp_gen
        lp = torch.logaddexp(lp_genmix, lg + lp_copy)
        extra = None
        if ngf is not None and self.ng_orders:
            # Si la red solo ve la perdida de la mezcla se vuelve perezosa: deja a la memoria lo que la memoria acierta
            # en el entreno (texto web repetido) y en textos nuevos queda floja (n. 7: red sola +3 % peor al 25 %).
            # ng_net_w > 0 suma la perdida propia de la red con ese peso; ng_detach corta el gradiente de la mezcla
            # hacia la red (la compuerta aprende sola).
            det = bool(getattr(self, "ng_detach", False))
            if getattr(self, "ng_net_w", 0.0) > 0:
                extra = -lp
            Bn, Sn, An = ngf[..., 0::3].float(), ngf[..., 1::3].float(), ngf[..., 2::3].float()
            fn = (Bn > 0) & (Sn > 0)
            Bn = Bn.clamp_min(1.0)
            w = self.ng_weights_joint(h.detach() if det else h, fn, Bn, Sn)
            coef = w[..., 0] + (w[..., 1:] * (1.0 - Sn / Bn)).sum(-1)
            qs = (w[..., 1:] * (An / Bn)).sum(-1)
            lp_mix = torch.logaddexp((lp.detach() if det else lp) + coef.clamp_min(1e-30).log(), qs.clamp_min(1e-30).log())
            if det and extra is None:
                extra = -lp
            lp = lp_mix
        nll = -lp

        def _red(v):
            if tok_w is not None:
                return (v * tok_w).sum() / tok_w.sum()
            if row_w is None:
                return v.mean()
            return (v.mean(-1) * row_w).sum() / row_w.sum()

        loss = _red(nll)
        if extra is not None:
            a = float(getattr(self, "ng_net_w", 0.0)) or 0.5
            loss = (1.0 - a) * loss + a * _red(extra)
        aux_w = getattr(self, "moe_aux_w", 0.0)
        if aux_w > 0:
            loss = loss + aux_w * sum(blk.mlp._aux for blk in self.layers if isinstance(blk.mlp, MoE))
        return loss, nll.detach(), logz

    # ----------------------------------------------------------- inference
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, attention_mask=None, **_):
        c = self.config
        dev = input_ids.device
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
        with ctx:
            h, doc = self.hidden(input_ids)
        h = h.float()
        b, t = input_ids.shape
        nxt = F.pad(input_ids[:, 1:], (0, 1), value=0)
        out = torch.empty(b, t, c.vocab_size, device=dev, dtype=torch.float32)
        for q0 in range(0, t, c.block_q):
            q1 = min(t, q0 + c.block_q)
            hq = h[:, q0:q1]
            pg = self._gen_logits(hq).softmax(-1)
            s, maxlen, _ = self._copy_block(h, input_ids, doc, q0, q1, 0, q1)
            nb = torch.zeros_like(s[..., :1]) + self.null_bias.float()
            full = torch.cat([s, nb], -1).softmax(-1)
            a, pnull = full[..., :-1], full[..., -1:]
            g = (self.gate(hq).squeeze(-1).float() + self.gate_len[maxlen.long()])
            has = torch.isfinite(s).any(-1)
            g = torch.sigmoid(g.masked_fill(~has, -1e4))[..., None]
            p = ((1 - g) + g * pnull) * pg
            p.scatter_add_(-1, nxt[:, None, :q1].expand(-1, q1 - q0, -1), (g * a).to(p.dtype))
            out[:, q0:q1] = p.clamp_min(1e-30).log()
        if self.ng_orders and self.ng_tables:
            out = self._ngram_mix(input_ids, out, h)
        loss = None
        if labels is not None:
            loss = F.nll_loss(out[:, :-1].reshape(-1, c.vocab_size), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=out)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return getattr(self, "head", None)
