# CalvoSeko, 2026. Based on #267. This edition rebuilds and checks the four
# phrase buffers on first use. The probability calculation is unchanged.
# Modified by Golfo Lab. Added a frozen training phrase index and causal readout. See NOTICE.
"""Self-contained Wave 7 Hugging Face causal LM (`alberti-v4` flagship).

Combines the best of Generacion del 27 Wave 6 (`alberti-v3`, `machado-eco`) with
Wave 7 frontier upgrades engineered for the strict <= 500k-distinct-row Minigolfo rule:
- 18L x d=512 with decoupled attention Q=384 / KV=128 (GQA 6/2, hd=64) -> frees ~22 PF!
- 18/18 native 3D MoE-64 x 320 top-3 + gated shared (512 or 576), 7-knot C1 Spline-KAN
  on compiled BF16 F.grouped_mm (zero ModuleList stack, zero graph breaks, true FP32 router)
- Metric-weighted dual router balancing (wRouter 40/20/20/20 x byte^0.70 from step 0)
- Soft-XSA, GatedAttn, ValueRes v0, U-Net skips per channel, Canon-A/C (k=8),
  ReadoutSkip + backout (h_17 + a5*RMS(h_5) + a8*RMS(h_8) - b12*h_12), optional symmetric VE
- lex_v6 (10 x 262k x 96 strict ByteLevel UTF-8) + PLE-48 in all layers + mid-layer inject
- 3-depth independent Engram (layers 5, 12 + post_backbone, 6 x 65k x 32, +-1 count-sketch sign,
  context-dot gate, causal conv k=4, WITH epoch-scheduled engram_dropout!)
- MorphEmbed (48) + genuine 2-head MoS-Morph (48) over full 512 -> 16384 LM head (4-chunk loss)
- 2-depth ROSA (L0 raw up to 16g via O(4*T^2) doubling + L9 canonical h_{j+1})
- CausalDeltaReadoutV2 (dim=128, 2 heads + learned contextual write-gate W_write)
- 11-branch CopyAbstain output: MoS-Morph gen + 4-head multi-layer pointer (3 copy + 1 induction)
  + 4 exact-discount Kneser-Ney suffix orders (1..4g) + long 5..16g+1skip + canonical ByteLevel branch

Strictly causal, zero persistent cross-call state, deterministic FP32 eval dispatch
passing PR #149 (<1e-5 future causality, <1e-5 batch independence, <1e-5 logsumexp_err).
"""
from __future__ import annotations

import math
import unicodedata
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_tokenizer_tables(vocab: dict[str, int]) -> dict[str, torch.Tensor]:
    """Build all deterministic lookup & morphological CSR tables from tokenizer.json vocab.

    Uses strict ByteLevel UTF-8 decoding (recovering accented Iberian pairs á/Á, ó/Ó, ñ/Ñ)
    while keeping incomplete UTF-8 byte fragments distinct and preserving bos=0, eos=1.
    """
    v_size = len(vocab)
    u2b = _gpt2_unicode_to_bytes()
    canon_map: dict[str, int] = {}
    suf3_map: dict[str, int] = {}
    pref3_map: dict[str, int] = {}
    suf4_map: dict[str, int] = {}
    morph_map: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    nxt_c, nxt_s3, nxt_p3, nxt_s4 = 2, 2, 2, 2

    c_tbl = [0] * v_size
    s3_tbl = [0] * v_size
    p3_tbl = [0] * v_size
    s4_tbl = [0] * v_size
    morph_offsets = [0]
    morph_indices: list[int] = []

    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            c_tbl[tid] = tid
            s3_tbl[tid] = tid
            p3_tbl[tid] = tid
            s4_tbl[tid] = tid
            morph_indices.append(1 if tid == 0 else 2)
            morph_offsets.append(len(morph_indices))
            continue

        try:
            raw_b = bytes(u2b[ch] for ch in tok_s)
            decoded = raw_b.decode("utf-8", errors="strict")
            c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
            if not c:
                c = decoded.casefold()
            sf3 = c[-3:] if len(c) >= 3 else c
            pf3 = c[:3] if len(c) >= 3 else c
            sf4 = c[-4:] if len(c) >= 4 else c
            # Character 2,3,4-grams over <c> for MorphEmbed
            wrapped = f"<{c}>"
            ngrams: list[str] = []
            for n_g in (2, 3, 4):
                if len(wrapped) >= n_g:
                    for pos in range(len(wrapped) - n_g + 1):
                        ngrams.append(wrapped[pos : pos + n_g])
            if not ngrams:
                ngrams = [wrapped]
        except (KeyError, UnicodeDecodeError):
            c = f"__raw_frag_{tid}"
            sf3 = c
            pf3 = c
            sf4 = c
            ngrams = [c]

        if c not in canon_map:
            canon_map[c] = nxt_c
            nxt_c += 1
        if sf3 not in suf3_map:
            suf3_map[sf3] = nxt_s3
            nxt_s3 += 1
        if pf3 not in pref3_map:
            pref3_map[pf3] = nxt_p3
            nxt_p3 += 1
        if sf4 not in suf4_map:
            suf4_map[sf4] = nxt_s4
            nxt_s4 += 1

        c_tbl[tid] = canon_map[c]
        s3_tbl[tid] = suf3_map[sf3]
        p3_tbl[tid] = pref3_map[pf3]
        s4_tbl[tid] = suf4_map[sf4]

        # Deduplicate per token preserving order
        seen_ng: set[str] = set()
        for ng in ngrams:
            if ng in seen_ng:
                continue
            seen_ng.add(ng)
            if ng not in morph_map:
                morph_map[ng] = len(morph_map)
            morph_indices.append(morph_map[ng])
        morph_offsets.append(len(morph_indices))

    return {
        "canon_table": torch.tensor(c_tbl, dtype=torch.long),
        "suffix_table": torch.tensor(s3_tbl, dtype=torch.long),
        "prefix_table": torch.tensor(p3_tbl, dtype=torch.long),
        "suffix4_table": torch.tensor(s4_tbl, dtype=torch.long),
        "morph_indices": torch.tensor(morph_indices, dtype=torch.long),
        "morph_offsets": torch.tensor(morph_offsets, dtype=torch.long),
        "morph_vocab_size": len(morph_map),
        "morph_nnz": len(morph_indices),
    }


def _top_primes_below(limit: int, k: int) -> list[int]:
    primes: list[int] = []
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


class Gen27W7Config(PretrainedConfig):
    model_type = "gen27_w7_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        attn_dim: int = 384,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        # MoE
        moe_experts: int = 64,
        moe_topk: int = 3,
        moe_expert_dim: int = 320,
        moe_shared_dim: int = 512,
        moe_aux_weight: float = 0.005,
        moe_weighted_balance: bool = True,
        # Block features
        canon_kernel: int = 8,
        soft_xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_per_channel: bool = True,
        intra_doc_mask: bool = True,
        readout_layers: tuple[int, ...] = (5, 8),
        backout_layer: int = 12,
        value_embeds: int = 0,  # 0 (Arm A) or 2 (Arm B symmetric VE on (0,L-1) and (1,L-2))
        # Lexical & Engram memory
        lex_tables: int = 10,
        lex_buckets: int = 262144,
        lex_dim: int = 96,
        lex_ple_rank: int = 48,
        lex_mid_inject: bool = True,
        engram_layers: tuple[int, ...] = (5, 12),
        engram_post: bool = True,
        engram_tables: int = 6,
        engram_buckets: int = 65536,
        engram_dim: int = 32,
        engram_signed: bool = True,
        # MorphEmbed & MoS-Morph
        morph_dim: int = 48,
        morph_vocab_size: int = 21000,
        morph_nnz: int = 285000,
        mos_rank: int = 48,
        loss_chunks: int = 4,
        # Retrieval & Readout
        rosa_layer0: bool = True,
        rosa_mid_canon: bool = True,
        delta_dim: int = 128,
        delta_heads: int = 2,
        delta_write_gate: bool = True,
        pointer_dim: int = 128,
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        suffix_max_order: int = 16,
        suffix_recency_decay: float = 0.5,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Standard HF fields
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        self.num_attention_heads = attn_dim // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_dim = moe_shared_dim
        self.moe_aux_weight = moe_aux_weight
        self.moe_weighted_balance = moe_weighted_balance
        self.canon_kernel = canon_kernel
        self.soft_xsa = soft_xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_per_channel = unet_per_channel
        self.intra_doc_mask = intra_doc_mask
        self.readout_layers = tuple(int(x) for x in readout_layers)
        self.backout_layer = int(backout_layer)
        self.value_embeds = int(value_embeds)
        self.lex_tables = lex_tables
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.lex_ple_rank = lex_ple_rank
        self.lex_mid_inject = lex_mid_inject
        self.engram_layers = tuple(int(x) for x in engram_layers)
        self.engram_post = bool(engram_post)
        self.engram_tables = engram_tables
        self.engram_buckets = engram_buckets
        self.engram_dim = engram_dim
        self.engram_signed = bool(engram_signed)
        self.morph_dim = morph_dim
        self.morph_vocab_size = int(morph_vocab_size)
        self.morph_nnz = int(morph_nnz)
        self.mos_rank = mos_rank
        self.loss_chunks = loss_chunks
        self.rosa_layer0 = rosa_layer0
        self.rosa_mid_canon = rosa_mid_canon
        self.delta_dim = delta_dim
        self.delta_heads = delta_heads
        self.delta_write_gate = delta_write_gate
        self.pointer_dim = pointer_dim
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_dist_buckets = pointer_dist_buckets
        self.suffix_max_order = suffix_max_order
        self.suffix_recency_decay = suffix_recency_decay
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_dyn_dropout(x: torch.Tensor, p: torch.Tensor | float, training: bool) -> torch.Tensor:
    """Compile-friendly dropout accepting a 0-D tensor prob (zero Dynamo recompiles on schedule!)."""
    if not training:
        return x
    if isinstance(p, (int, float)):
        return F.dropout(x, p=float(p), training=True) if p > 0.0 else x
    keep = (1.0 - p).clamp_min(1e-4)
    mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) >= p).to(x.dtype)
    return x * (mask / keep.to(x.dtype))


def apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """7-knot C1 quadratic spline per channel (exact ReLU^2 at init)."""
    z = x.float()
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(dim=0)
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = (
        out
        + d1 * (z - 0.75).relu().square()
        + d2 * (z - 1.75).relu().square()
        + d3 * (z - 3.0).relu().square()
        - e1 * (-z - 0.75).relu().square()
        - e2 * (-z - 1.75).relu().square()
        - e3 * (-z - 3.0).relu().square()
    )
    return out.to(x.dtype)


def _init_spline7(h: int) -> nn.Parameter:
    init = torch.zeros((9, h), dtype=torch.float32)
    init[1] = 1.0
    return nn.Parameter(init)


def _grouped_mm_fn():
    if hasattr(F, "grouped_mm"):
        return F.grouped_mm
    if hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm
    return None


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=8 or k=4, identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 8):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class EngramModule(nn.Module):
    """Independent depth-specific Engram memory (6 x 65k x 32, +-1 count-sketch sign,
    context-dot gate, causal conv k=4, AND scheduled engram_dropout).
    """

    def __init__(self, d: int, n_tables: int = 6, buckets: int = 65536, dim: int = 32, signed: bool = True, salt: int = 0):
        super().__init__()
        self.n_tables = n_tables
        self.signed = signed
        self.salt = salt
        # Distinct prime sets per depth so the 3 Engram layers never collide identically
        all_p = _top_primes_below(buckets - salt * 131, n_tables)
        self.mods = all_p
        self.embs = nn.ModuleList(nn.Embedding(m, dim) for m in self.mods)
        in_d = n_tables * dim
        self.k_proj = nn.Linear(in_d, d, bias=False)
        self.v_proj = nn.Linear(in_d, d, bias=False)
        self.conv = CausalCanonConv(d, k=4)
        self.scale = nn.Parameter(torch.zeros(d))

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        cid: torch.Tensor,
        doc_id: torch.Tensor,
        eos: int,
        drop_p: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        s = self.salt + 1
        h_raw = [
            cprev1 * (32771 + 17 * s) + cid,                          # canon 2g A
            cid * (40503 + 29 * s) + cprev1 * 131,                    # canon 2g B
            cprev2 * (68917 + 31 * s) + cprev1 * 31337 + cid,         # canon 3g A
            cprev2 * (92821 + 37 * s) + cprev1 * 17923 + cid * 7,     # canon 3g B
            cprev2 * (104729 + 41 * s) + cid,                         # canon skip-2g
            prev1 * (52433 + 43 * s) + ids,                           # raw 2g
        ]
        parts = []
        for idx_t, (tbl, hv) in enumerate(zip(self.embs, h_raw[: self.n_tables])):
            bkt = hv % self.mods[idx_t]
            e = rms_norm(tbl(bkt))
            if self.signed:
                # Independent hash bit for count-sketch +-1 sign
                sgn = 1.0 - 2.0 * (((hv * 2654435761 + 17 * (idx_t + 1)) >> 16) & 1).to(e.dtype)
                e = e * sgn.unsqueeze(-1)
            parts.append(e)
        cat = torch.cat(parts, dim=-1)
        cat = apply_dyn_dropout(cat, drop_p, self.training)
        k_vec = rms_norm(self.k_proj(cat))
        v_vec = self.v_proj(cat)
        h_norm = rms_norm(h)
        # Context-conditioned dot-product gate
        dot = (h_norm * k_vec).sum(dim=-1, keepdim=True) / math.sqrt(h.size(-1))
        g = torch.sigmoid(dot - 1.5).to(h.dtype)
        out = self.conv(v_vec * g, doc_id)
        return h + self.scale.to(h.dtype) * out


class CausalDeltaReadoutV2(nn.Module):
    """Causal residual-prediction reader with Wave 7 contextual write-gate W_write.

    For each strictly earlier same-doc position j < t (with x_{j+1} != eos):
      r_j = W_v RMS(E[x_{j+1}]) - W_p h_j
      s_{t,j}^{(a)} = temp_a * <q_t, k_j> - decay_a * log(1 + t - j) + logsigmoid(W_write h_j)
    Null-key column allows abstention. Zero persistent state; strictly causal.
    """

    def __init__(self, d: int, delta_dim: int = 128, heads: int = 2, write_gate: bool = True):
        super().__init__()
        assert delta_dim % heads == 0
        self.heads = heads
        self.hd = delta_dim // heads
        self.q_proj = nn.Linear(d, delta_dim, bias=False)
        self.k_proj = nn.Linear(d, delta_dim, bias=False)
        self.val_proj = nn.Linear(d, delta_dim, bias=False)
        self.pred_proj = nn.Linear(d, delta_dim, bias=False)
        self.o_proj = nn.Linear(delta_dim, d, bias=False)
        self.gate_proj = nn.Linear(d, 1, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(heads))
        self.decay_raw = nn.Parameter(torch.full((heads,), -1.0))
        if write_gate:
            self.write_proj = nn.Linear(d, heads, bias=True)
            nn.init.zeros_(self.write_proj.weight)
            nn.init.constant_(self.write_proj.bias, 2.0)
        else:
            self.write_proj = None

    def forward(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        next_emb: torch.Tensor,
        strict_prev: torch.Tensor,
        eos: int,
    ) -> torch.Tensor:
        b, t, _ = h.shape
        hn = rms_norm(h)
        q = rms_norm(self.q_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))
        k = rms_norm(self.k_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))

        err = self.val_proj(next_emb) - self.pred_proj(hn)
        err_h = err.view(b, t, self.heads, self.hd).transpose(1, 2)  # [B, H, T, Dh]

        temps = (1.5 / math.sqrt(self.hd)) * torch.exp(self.log_temp.float().clamp(-2.0, 2.0))
        scores = (q @ k.mT).float() * temps[None, :, None, None]

        pos = torch.arange(t, device=h.device, dtype=torch.float32)
        log_dist = torch.log1p((pos[:, None] - pos[None, :]).clamp_min(0.0))
        dec = F.softplus(self.decay_raw.float())
        scores = scores - dec[None, :, None, None] * log_dist[None, None, :, :]

        if self.write_proj is not None:
            w_log = F.logsigmoid(self.write_proj(hn).float())  # [B, T, H]
            scores = scores + w_log.transpose(1, 2).unsqueeze(-2)

        next_ids = F.pad(ids[:, 1:], (0, 1), value=eos)
        valid = strict_prev & (next_ids != eos)[:, None, :]
        scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
        null_col = torch.zeros((b, self.heads, t, 1), device=h.device, dtype=torch.float32)
        attn = torch.cat((scores, null_col), dim=-1).softmax(dim=-1)[..., :-1]
        ret = (attn.to(err_h.dtype) @ err_h).transpose(1, 2).reshape(b, t, self.heads * self.hd)
        gate = torch.sigmoid(self.gate_proj(hn) - 1.5).to(h.dtype)
        return h + gate * self.o_proj(ret)


class DenseSharedFFN(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.spline_coeff = _init_spline7(h)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.down(apply_spline_kan7(self.up(z), self.spline_coeff))


class Gen27W7Block(nn.Module):
    def __init__(self, c: Gen27W7Config, layer_idx: int):
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.layer_idx = layer_idx
        self.attn_dim = c.attn_dim
        self.head_dim = c.head_dim
        self.heads = self.attn_dim // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0

        self.soft_xsa = c.soft_xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.qkv = nn.Linear(d, self.attn_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.attn_dim, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        if c.soft_xsa:
            self.xsa_alpha = nn.Parameter(torch.ones((1, self.heads, 1, 1)))
        else:
            self.xsa_alpha = None
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        # Optional symmetric Value Embedding gate
        self.has_ve = c.value_embeds > 0 and (layer_idx < c.value_embeds or layer_idx >= c.num_hidden_layers - c.value_embeds)
        if self.has_ve:
            self.ve_gate = nn.Parameter(torch.zeros((1, self.kv_heads, 1, 1)))
        else:
            self.ve_gate = None

        self.canon_a = CausalCanonConv(d, c.canon_kernel)
        self.canon_c = CausalCanonConv(d, c.canon_kernel)

        # Native 3D MoE weights (zero ModuleList / zero torch.stack overhead!)
        self.moe_experts = c.moe_experts
        self.moe_topk = c.moe_topk
        self.moe_exp_dim = c.moe_expert_dim
        self.moe_weighted_balance = c.moe_weighted_balance
        self.router = nn.Linear(d, c.moe_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(c.moe_experts))
        self.w_up = nn.Parameter(torch.empty(c.moe_experts, c.moe_expert_dim, d))
        self.w_down = nn.Parameter(torch.empty(c.moe_experts, d, c.moe_expert_dim))
        self.moe_spline_coeff = _init_spline7(c.moe_expert_dim)
        self.shared_ffn = DenseSharedFFN(d, c.moe_shared_dim)
        self.shared_gate = nn.Linear(d, 1, bias=False)

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ):
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if ve_vec is not None and self.ve_gate is not None:
            ve_h = ve_vec.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v + self.ve_gate.to(v.dtype) * rms_norm(ve_h)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if not self.training:
            # Deterministic FP32 math attention in eval() -> zero CUDA Flash/MemEff tile drift (<1e-6 future causality!)
            scale = 1.0 / math.sqrt(self.head_dim)
            attn_logits = (q.float() @ k_full.float().mT) * scale
            if attn_mask is not None:
                attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))
            else:
                tri_m = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
                attn_logits = attn_logits.masked_fill(~tri_m, float("-inf"))
            a = (attn_logits.softmax(dim=-1) @ v_full.float()).to(q.dtype)
        elif attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
        if self.xsa_alpha is not None:
            alp = self.xsa_alpha.float().clamp(0.0, 1.5).to(a.dtype)
            a = a - alp * (a * u).sum(-1, keepdim=True) * u
        else:
            a = a - (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _route_moe(
        self,
        z: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        use_grouped_mm: bool,
    ):
        x = z.flatten(0, 1)  # [N, D]
        n_tok = x.size(0)
        k = _RUTA["k"] or self.moe_topk

        # True FP32 router (never downgraded to BF16 under autocast)
        if x.is_cuda:
            with torch.autocast("cuda", enabled=False):
                scores = F.linear(x.float(), self.router.weight.float())
        else:
            scores = F.linear(x.float(), self.router.weight.float())

        sel_scores = scores + self.router_bias.float()
        top_idx = _RUTA_PICK(sel_scores, k)
        raw_top = scores.gather(-1, top_idx)
        raw_sig = raw_top.sigmoid()
        top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)

        flat_idx = top_idx.reshape(-1)  # [N*K]
        flat_w = top_w.reshape(-1)

        gmm = _grouped_mm_fn()
        run_fast = (
            use_grouped_mm
            and gmm is not None
            and x.is_cuda
            and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
        )

        load_i32 = torch.zeros(self.moe_experts, device=x.device, dtype=torch.int32)
        load_i32.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))

        if run_fast:
            order = flat_idx.argsort()
            sorted_tok = order // k
            sx = x.index_select(0, sorted_tok).bfloat16()
            offs = load_i32.cumsum(0, dtype=torch.int32)
            h_mid = gmm(sx, self.w_up.bfloat16().transpose(-1, -2), offs=offs)
            h_mid = apply_spline_kan7(h_mid, self.moe_spline_coeff).bfloat16()
            sorted_y = gmm(h_mid, self.w_down.bfloat16().transpose(-1, -2), offs=offs).to(x.dtype)
            unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
            out = (unsorted * flat_w[:, None]).view(n_tok, k, self.d).sum(dim=1)
        else:
            # Deterministic FP32 / FLOP-auditable path: exact per-token expert math (0 cross-token GEMM rounding drift!)
            if not self.training:
                # Token-independent deterministic gather-einsum for exact PR #149 (<1e-6 future & batch invariance!)
                # Computes each token's top-k experts independently of all other tokens in sequence or batch!
                # Paola: FP32 por bloques. Evita reunir dos tensores de ~2 GB por fila.
                parts = []
                for off in range(0, n_tok, 128):
                    sl = slice(off, off+128)
                    ids_exp = top_idx[sl]
                    mid = torch.einsum("nd,nkhd->nkh", x[sl].float(), self.w_up[ids_exp].float())
                    mid = apply_spline_kan7(mid, self.moe_spline_coeff)
                    sel = torch.einsum("nkh,nkdh->nkd", mid, self.w_down[ids_exp].float())
                    parts.append((sel * top_w[sl].float().unsqueeze(-1)).sum(dim=1).to(x.dtype))
                out = torch.cat(parts,dim=0)
            else:
                # Training fallback / FlopCounterMode exact matmul accounting path (counts 100% of MoE FLOPs!)
                out_acc = torch.zeros_like(x)
                for ei in range(self.moe_experts):
                    mask_e = flat_idx == ei
                    if mask_e.any():
                        pos_e = mask_e.nonzero(as_tuple=False).squeeze(-1)
                        tok_e = pos_e // k
                        x_e = x.index_select(0, tok_e)
                        h_e = apply_spline_kan7(F.linear(x_e, self.w_up[ei]), self.moe_spline_coeff)
                        y_e = F.linear(h_e, self.w_down[ei]) * flat_w.index_select(0, pos_e).unsqueeze(-1)
                        out_acc.index_add_(0, tok_e, y_e)
                out = out_acc

        use_wbal = self.moe_weighted_balance and self.training and tok_bal_w is not None
        if use_wbal:
            w_tok = tok_bal_w.float()
            w_flat = w_tok.repeat_interleave(k) if k > 1 else w_tok
            bal_load = torch.zeros(self.moe_experts, device=x.device, dtype=torch.float32)
            bal_load.scatter_add_(0, flat_idx, w_flat)
            w_probs = (scores.softmax(-1) * w_tok[:, None]).sum(0) / w_tok.sum().clamp_min(1e-6)
            balance = (w_probs * (self.moe_experts * bal_load / bal_load.sum().clamp_min(1e-6))).sum()
        else:
            bal_load = load_i32.float()
            balance = (
                scores.softmax(-1).mean(0)
                * (self.moe_experts * bal_load / max(1, flat_idx.numel()))
            ).sum()

        return out.view_as(z), balance, bal_load.detach()

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        resid_drop: torch.Tensor | float,
        routed_drop: torch.Tensor | float,
        use_grouped_mm: bool,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, ve_vec, attn_mask)
        x = x + apply_dyn_dropout(a_out, resid_drop, self.training)

        zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
        rt_out, bal, bal_load = self._route_moe(zn, tok_bal_w=tok_bal_w, use_grouped_mm=use_grouped_mm)
        rt_out = apply_dyn_dropout(rt_out, routed_drop, self.training)
        return x + sh_out + rt_out, v0_out, bal, bal_load


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


class Gen27W7ForCausalLM(PreTrainedModel):
    config_class = Gen27W7Config
    _supports_sdpa = True

    def __init__(self, config: Gen27W7Config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))

        # MorphEmbed + MoS-Morph
        self.morph_emb = nn.Embedding(c.morph_vocab_size, c.morph_dim)
        self.morph_to_emb = nn.Linear(c.morph_dim, d, bias=False)
        self.morph_to_head = nn.Linear(c.morph_dim, d, bias=False)
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.mos_q = nn.Linear(d, c.mos_rank, bias=False)
        self.mos_base = nn.Parameter(torch.zeros(c.vocab_size, c.mos_rank))
        self.mos_gate = nn.Linear(d, 2, bias=True)
        # Persistent CSR buffers populated deterministically from tokenizer.json
        self.register_buffer("morph_indices", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer("morph_offsets", torch.zeros(c.vocab_size + 1, dtype=torch.long), persistent=True)
        # Precomputed row indices for scatter_add (no CSR backward quirk under compile)
        self.register_buffer("morph_tok_ids", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer("morph_inv_cnt", torch.ones(c.vocab_size, 1, dtype=torch.float32), persistent=True)

        # Optional symmetric Value Embeddings (Arm B)
        if c.value_embeds > 0:
            kv_dim = c.num_kv_heads * c.head_dim
            self.value_emb_tables = nn.ModuleList(nn.Embedding(c.vocab_size, kv_dim) for _ in range(c.value_embeds))
        else:
            self.value_emb_tables = None

        # Backbone layers
        self.layers = nn.ModuleList(Gen27W7Block(c, i) for i in range(c.num_hidden_layers))
        self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
        self.readout_scales = nn.Parameter(torch.zeros(len(c.readout_layers)))
        self.backout_scale = nn.Parameter(torch.zeros(()))

        # lex_v6 (10 coprime tables) + PLE in all layers 1..L-1 + mid-layer inject
        self.lex_mods = _top_primes_below(c.lex_buckets, c.lex_tables)
        self.lex_embs = nn.ModuleList(nn.Embedding(m, c.lex_dim) for m in self.lex_mods)
        lex_cat_d = c.lex_tables * c.lex_dim
        self.lex_proj = nn.Linear(lex_cat_d, d, bias=False)
        self.lex_gates = nn.Linear(d, c.lex_tables, bias=False)
        if c.lex_mid_inject:
            self.lex_mid_proj = nn.Linear(lex_cat_d, d, bias=False)
            self.lex_mid_gates = nn.Linear(d, c.lex_tables, bias=False)
        else:
            self.lex_mid_proj = None
            self.lex_mid_gates = None
        self.lex_ple_down = nn.Linear(lex_cat_d, c.lex_ple_rank, bias=False)
        self.lex_ple_gates = nn.ModuleList(
            nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1)
        )
        self.lex_ple_ups = nn.ModuleList(
            nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1)
        )
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix4_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)

        # Independent 3-depth Engram modules (layers 5, 12 + post_backbone)
        self.engram_layer_map = {int(li): idx for idx, li in enumerate(c.engram_layers)}
        n_eng = len(c.engram_layers) + (1 if c.engram_post else 0)
        self.engrams = nn.ModuleList(
            EngramModule(d, c.engram_tables, c.engram_buckets, c.engram_dim, c.engram_signed, salt=i)
            for i in range(n_eng)
        )

        # 2-depth ROSA
        self.rosa_scale = nn.Parameter(torch.zeros(d))
        self.rosa_gate = nn.Linear(d, 1, bias=False)
        self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
        self.rosa_mid_gate = nn.Linear(d, 1, bias=False)

        # CausalDeltaReadoutV2
        self.delta_readout = CausalDeltaReadoutV2(d, c.delta_dim, c.delta_heads, c.delta_write_gate)

        # 4-head multi-layer pointer (Head 0: final->copy, Head 1: mid->copy, Head 2: final-Q x mid-K -> copy, Head 3: final->induction j+1!)
        assert c.pointer_heads == 4 and c.pointer_dim % 4 == 0
        self.ptr_heads = 4
        self.ptr_hd = c.pointer_dim // 4
        self.pointer = nn.Linear(d, 3 * c.pointer_dim, bias=False)
        self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_hd), bias=False)
        self.ptr_log_temp = nn.Parameter(torch.zeros(4))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(4, c.pointer_dist_buckets))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(4))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(4, 3))

        # 11-branch verified CopyAbstain router:
        # [gen, ptr0, ptr1, ptr2, ptr3_ind, suf1, suf2, suf3, suf4, suf5_16_skip, suf_canon]
        self.n_branches = 11
        self.n_suf_branches = 6
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0))
        self.suf516_skip_w = nn.Parameter(torch.tensor(0.0))
        init_dec = math.log(math.expm1(c.suffix_recency_decay))
        self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), init_dec))
        # Router MLP: h (512) + 16 suffix/match stats + 10 branch top-confidences + 10 branch entropies = 548 -> 64 -> 11
        self.n_stats = 16
        self.router_in = nn.Linear(d + self.n_stats + 10, 64, bias=True)
        self.router_out = nn.Linear(64, self.n_branches, bias=False)

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Non-persistent buffers
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer("dist_buckets", _build_log_dist_buckets(max_len, c.pointer_dist_buckets), persistent=False)
        init_b = [0.0, -2.0, -2.0, -2.0, -2.0, -3.2, -2.6, -2.2, -1.8, -1.6, -2.4]
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def load_tokenizer_tables(self, tables: dict[str, torch.Tensor]):
        device = self.canon_table.device
        self.canon_table.copy_(tables["canon_table"].to(device))
        self.suffix_table.copy_(tables["suffix_table"].to(device))
        self.prefix_table.copy_(tables["prefix_table"].to(device))
        self.suffix4_table.copy_(tables["suffix4_table"].to(device))
        m_idx = tables["morph_indices"].to(device)
        m_off = tables["morph_offsets"].to(device)
        assert m_idx.numel() == self.morph_indices.numel(), f"morph_nnz mismatch: {m_idx.numel()} vs {self.morph_indices.numel()}"
        self.morph_indices.copy_(m_idx)
        self.morph_offsets.copy_(m_off)
        counts = (m_off[1:] - m_off[:-1]).clamp_min(1)
        tok_ids = torch.repeat_interleave(torch.arange(self.config.vocab_size, device=device, dtype=torch.long), counts)
        self.morph_tok_ids.copy_(tok_ids)
        self.morph_inv_cnt.copy_(1.0 / counts.float().unsqueeze(-1))

    def get_input_embeddings(self):
        return self.tokens

    def set_input_embeddings(self, value):
        self.tokens = value

    def get_output_embeddings(self):
        return self.head

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.normal_(self.morph_emb.weight, 0.0, 0.01)
        nn.init.zeros_(self.morph_to_emb.weight)
        nn.init.zeros_(self.morph_to_head.weight)
        nn.init.normal_(self.mos_base, 0.0, 0.01)
        nn.init.zeros_(self.mos_gate.weight)
        with torch.no_grad():
            self.mos_gate.bias.copy_(torch.tensor([0.0, -2.0], device=self.mos_gate.bias.device, dtype=self.mos_gate.bias.dtype))
        nn.init.zeros_(self.router_out.weight)
        nn.init.zeros_(self.lag)
        nn.init.zeros_(self.lag2)
        for tbl in self.lex_embs:
            nn.init.normal_(tbl.weight, 0.0, 0.01)
        nn.init.zeros_(self.lex_gates.weight)
        if self.lex_mid_gates is not None:
            nn.init.zeros_(self.lex_mid_gates.weight)
            nn.init.normal_(self.lex_mid_proj.weight, 0.0, res_std)
        for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
            nn.init.zeros_(gm.weight)
            nn.init.normal_(um.weight, 0.0, res_std)
        for eng in self.engrams:
            for tbl in eng.embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.normal_(eng.v_proj.weight, 0.0, res_std)
            nn.init.zeros_(eng.scale)
        nn.init.zeros_(self.rosa_scale)
        nn.init.zeros_(self.rosa_gate.weight)
        nn.init.zeros_(self.rosa_mid_scale)
        nn.init.zeros_(self.rosa_mid_gate.weight)
        nn.init.zeros_(self.delta_readout.o_proj.weight)
        nn.init.zeros_(self.delta_readout.gate_proj.weight)
        if self.delta_readout.write_proj is not None:
            nn.init.zeros_(self.delta_readout.write_proj.weight)
            nn.init.constant_(self.delta_readout.write_proj.bias, 2.0)
        nn.init.zeros_(self.ptr_dist_bias)
        nn.init.zeros_(self.ptr_freq_scale)
        nn.init.zeros_(self.ptr_log_temp)
        nn.init.zeros_(self.ptr_lex_bias_h)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        if self.value_emb_tables is not None:
            for ve in self.value_emb_tables:
                nn.init.normal_(ve.weight, 0.0, 0.02)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            nn.init.zeros_(layer.shared_gate.weight)
            nn.init.normal_(layer.w_up, 0.0, 0.02)
            nn.init.normal_(layer.w_down, 0.0, res_std)

    def _compose_morph_matrix(self) -> torch.Tensor:
        """Compute [V, morph_dim] mean character n-gram embedding per vocab token."""
        if not self.training:
            # Deterministic per-bag reduction in eval() (zero CUDA atomicAdd drift -> <1e-6 PR #149!)
            return F.embedding_bag(
                self.morph_indices,
                self.morph_emb.weight,
                self.morph_offsets[:-1],
                mode="mean",
            )
        gathered = self.morph_emb(self.morph_indices)  # [nnz, M]
        out = torch.zeros(
            (self.config.vocab_size, self.config.morph_dim),
            device=gathered.device,
            dtype=gathered.dtype,
        )
        out.index_add_(0, self.morph_tok_ids, gathered)
        return out * self.morph_inv_cnt.to(gathered.dtype)

    def _doubling_suffix_lengths(self, seq_ids: torch.Tensor, strict_prev: torch.Tensor, eos: int) -> torch.Tensor:
        """Quijote V5 O(4*T^2) exact longest matching suffix length up to 16 tokens (strictly causal, EOS-reset)."""
        t = seq_ids.size(1)
        length = (strict_prev & (seq_ids[:, :, None] == seq_ids[:, None, :]) & (seq_ids[:, :, None] != eos)).to(torch.int32)
        for span in (1, 2, 4, 8):
            if span < t:
                prev = F.pad(length[:, :-span, :-span], (span, 0, span, 0))
                length = torch.where(length == span, length + prev, length)
        return length

    def _rosa_layer0_inject(self, ids: torch.Tensor, x_emb: torch.Tensor, tok_mat: torch.Tensor, length: torch.Tensor, cont_toks: torch.Tensor) -> torch.Tensor:
        t = ids.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.int32)[None, None, :]
            stride = t + 2
            l_clamped = length.clamp(max=16)
            prio = torch.where(l_clamped >= 2, (l_clamped - 1) * stride + pos_idx, torch.zeros_like(l_clamped))
            best_val, best_j = prio.max(dim=-1)
            has_rosa_b = best_val > 0
            has_rosa = has_rosa_b.unsqueeze(-1).to(x_emb.dtype)
        pred_tok = torch.where(has_rosa_b, cont_toks.gather(-1, best_j.long()), ids)
        rosa_emb = rms_norm(F.embedding(pred_tok, tok_mat))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _rosa_mid_canon_inject(self, h: torch.Tensor, length: torch.Tensor, clength: torch.Tensor) -> torch.Tensor:
        t = h.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.int32)[None, None, :]
            stride = t + 2
            raw_ord = length.clamp(max=4)
            can_ord = clength.clamp(max=4)
            # Prefer exact raw 4g/3g on ties, otherwise canonical 4g > 3g > 2g
            prio = torch.where(
                raw_ord >= 4,
                4 * stride + pos_idx,
                torch.where(
                    can_ord >= 4,
                    3 * stride + pos_idx,
                    torch.where(
                        raw_ord >= 3,
                        2 * stride + pos_idx,
                        torch.where(
                            can_ord >= 3,
                            stride + pos_idx,
                            torch.where(can_ord >= 2, pos_idx, torch.zeros_like(raw_ord)),
                        ),
                    ),
                ),
            )
            best_val, best_j = prio.max(dim=-1)
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)

        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        idx_exp = best_j.long().unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _suffix_branches(
        self,
        ids: torch.Tensor,
        length: torch.Tensor,
        clength: torch.Tensor,
        strict_prev: torch.Tensor,
        allowed: torch.Tensor,
        eos: int,
    ):
        t = ids.size(1)
        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m4 = length >= 4
        m5 = length >= 5

        # 1-skip bigram: ids[t]==ids[j] AND ids[t-2]==ids[j-2] within same document
        with torch.no_grad():
            same_prev = strict_prev & F.pad(allowed[:, :-1, :-1], (1, 0, 1, 0), value=False)
            same_prev2 = same_prev & F.pad(same_prev[:, :-1, :-1], (1, 0, 1, 0), value=False)
            m1_shift2 = F.pad(m1[:, :-2, :-2], (2, 0, 2, 0), value=False) if t > 2 else torch.zeros_like(m1)
            m_skip = m1 & m1_shift2 & same_prev2

        pos = torch.arange(t, device=ids.device, dtype=torch.float32)
        dist_norm = (pos[:, None] - pos[None, :]).clamp_min(0.0) / float(self.config.max_position_embeddings)
        decays = F.softplus(self.suf_recency.float())
        discounts = torch.sigmoid(self.suf_discount_raw.float())

        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []

        for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
            with torch.no_grad():
                ordinal = 1 + mk1.sum(dim=-1)
                first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                cnt_k = mk.float().sum(dim=-1)
                uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                div_k = uniq_k / cnt_k.clamp_min(1.0)
                om1 = (ord_j - 1.0).clamp_min(1.0)
                inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                div_list.append(div_k)
                ent_list.append(h_k)
            raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))

        # Branch 5: Long suffixes 5..16g (Quijote V5 exponential weighting) + 1-skip fallback
        with torch.no_grad():
            dist_raw = (pos[:, None] - pos[None, :]).clamp_min(0.0)
            l_over = (length - 5).clamp(0, 11).float()
            w_long_base = torch.where(m5, torch.pow(2.5, l_over) / torch.sqrt(1.0 + dist_raw / 8.0), torch.zeros_like(l_over))
            skip_only = (m_skip & ~m3).float()
        w_skip = F.softplus(self.suf516_skip_w.float())
        raw_masks.append(w_long_base + w_skip * skip_only)

        # Branch 6 (11th overall): Canonical ByteLevel suffix continuations (1..4g canonical -> raw token ids[j+1])
        with torch.no_grad():
            cm1 = clength >= 1
            cm2 = clength >= 2
            cm3 = clength >= 3
            cm4 = clength >= 4
            w_canon = cm1.float() + 7.0 * cm2.float() + 56.0 * cm3.float() + 448.0 * cm4.float()
        raw_masks.append(w_canon)

        w_list: list[torch.Tensor] = []
        has_list: list[torch.Tensor] = []
        conf_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            wk = wk * torch.exp(-decays[idx_k] * dist_norm)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            w_list.append(wk)
            has_list.append(has_k)
            conf_list.append(wk.max(dim=-1).values.detach())

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c5_16 = torch.log1p((m5 | m_skip).float().sum(dim=-1))
            max_len_feat = length.max(dim=-1).values.float() / 16.0
            c_canon = torch.log1p(cm1.float().sum(dim=-1))
            max_can = clength.max(dim=-1).values.clamp(max=4).float() / 4.0
            stats = torch.stack(
                [c1, c2, c3, c4, c5_16, max_len_feat, c_canon, max_can] + div_list + ent_list,
                dim=-1,
            )  # [B, T, 16]
        return w_list, has_list, stats, conf_list

    def distributions(
        self,
        ids: torch.Tensor,
        aux: bool = False,
        router_row_weights: torch.Tensor | None = None,
        lex_drop: torch.Tensor | float = 0.0,
        engram_drop: torch.Tensor | float = 0.0,
        resid_drop: torch.Tensor | float = 0.0,
        routed_drop: torch.Tensor | float = 0.0,
        use_grouped_mm: bool = True,
    ):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        tok_bal_w = (
            router_row_weights.float().unsqueeze(1).expand(b, t).reshape(-1)
            if (router_row_weights is not None and self.training and c.moe_weighted_balance)
            else None
        )

        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)

        # Compose MorphEmbed once per batch [V, M] -> input & output weight delta
        morph_m = self._compose_morph_matrix()  # [V, morph_dim]
        tok_mat = self.tokens.weight + self.morph_to_emb(morph_m)
        x = rms_norm(F.embedding(ids, tok_mat))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        # lex_v6 (10 tables) + PLE + mid-inject
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos) | (prev3 == eos), eos
        )
        suf3_id = self.suffix_table[ids]
        pref3_id = self.prefix_table[ids]
        suf4_id = self.suffix4_table[ids]
        suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        mods = self.lex_mods
        all_idxs = [
            (prev1 * 40503 + ids) % mods[0],
            (cid * 32771 + cprev1) % mods[1],
            (cprev2 * 68917 + cprev1 * 31337 + cid) % mods[2],
            (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[3],
            (cprev2 * 92821 + cid) % mods[4],
            (cprev1 * 65599 + suf3_id) % mods[5],
            (prev2 * 104729 + prev1 * 40503 + ids) % mods[6],
            (cprev1 * 92821 + pref3_id * 31337 + suf3_id) % mods[7],
            (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[8],
            (suf4_prev1 * 65599 + suf4_id) % mods[9],
        ]
        lex_parts = [apply_dyn_dropout(rms_norm(tbl(ix)), lex_drop, self.training) for tbl, ix in zip(self.lex_embs, all_idxs)]
        g_lex = torch.sigmoid(self.lex_gates(x) - 1.5)
        gated_lex = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_parts)]
        x = x + self.lex_proj(torch.cat(gated_lex, dim=-1))
        u_ple = rms_norm(self.lex_ple_down(torch.cat(lex_parts, dim=-1)))

        # Suffix length matrices (reused for ROSA0, mid ROSA, pointer lex bonus, and all 6 suffix branches!)
        length = self._doubling_suffix_lengths(ids, strict_prev, eos)
        clength = self._doubling_suffix_lengths(cid, strict_prev, eos)

        x = self._rosa_layer0_inject(ids, x, tok_mat, length, cont_toks)
        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        # Precompute symmetric VE vectors if enabled
        ve_vecs = [ve(ids) for ve in self.value_emb_tables] if self.value_emb_tables is not None else None

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        bal_loads: list[torch.Tensor] = []
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        readout_states: dict[int, torch.Tensor] = {}
        backout_h: torch.Tensor | None = None
        x_mid: torch.Tensor | None = None

        for idx_l, layer in enumerate(self.layers):
            if idx_l >= 1:
                g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
            if self.lex_mid_proj is not None and idx_l == half_l:
                g_mid = torch.sigmoid(self.lex_mid_gates(rms_norm(h)) - 2.0)
                h = h + self.lex_mid_proj(torch.cat([p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_parts)], dim=-1))
            if idx_l == half_l:
                h = self._rosa_mid_canon_inject(h, length, clength)
                x_mid = rms_norm(h)
            if idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]

            ve_in = None
            if ve_vecs is not None:
                if idx_l < c.value_embeds:
                    ve_in = ve_vecs[idx_l]
                elif idx_l >= c.num_hidden_layers - c.value_embeds:
                    ve_in = ve_vecs[c.num_hidden_layers - 1 - idx_l]

            h, v0, bl, b_load = layer(
                h, start, cos, sin, v0, ve_in, attn_mask, doc, tok_bal_w, resid_drop, routed_drop, use_grouped_mm
            )
            balance = balance + bl
            bal_loads.append(b_load)

            if idx_l in self.engram_layer_map:
                h = self.engrams[self.engram_layer_map[idx_l]](h, ids, cid, doc, eos, drop_p=engram_drop)
            if idx_l < half_l:
                enc_skips.append(h)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h
            if idx_l == c.backout_layer:
                backout_h = h

        if c.engram_post:
            h = self.engrams[-1](h, ids, cid, doc, eos, drop_p=engram_drop)

        # ReadoutSkip + backout
        for ri, rl in enumerate(c.readout_layers):
            h = h + self.readout_scales[ri].to(h.dtype) * rms_norm(readout_states[rl])
        if backout_h is not None:
            h = h - self.backout_scale.to(h.dtype) * backout_h

        # CausalDeltaReadoutV2 before head/pointer
        next_ids_pad = F.pad(ids[:, 1:], (0, 1), value=eos)
        next_emb = rms_norm(F.embedding(next_ids_pad, tok_mat))
        h = self.delta_readout(h, ids, next_emb, strict_prev, eos)
        x_final = rms_norm(h)

        # 4-head Multi-layer Pointer (Heads 0..2 copy ids[j], Head 3 induction ids[j+1]!)
        pq, pbefore, pcurr = self.pointer(x_final).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_h = pq.view(b, t, 4, self.ptr_hd).transpose(1, 2)
        pk_h = pkey.view(b, t, 4, self.ptr_hd).transpose(1, 2)

        pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
        pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_mh = pq_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        pk_mh = pk_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        # Head 0: final->final copy | Head 1: mid->mid copy | Head 2: final->mid copy | Head 3: final->final induction!
        pq_h = torch.cat((pq_h[:, 0:1], pq_mh[:, 0:1], pq_h[:, 2:3], pq_h[:, 3:4]), dim=1)
        pk_h = torch.cat((pk_h[:, 0:1], pk_mh[:, 0:1], pk_mh[:, 1:2], pk_h[:, 3:4]), dim=1)

        temps = (c.pointer_scale / math.sqrt(self.ptr_hd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
        scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)

        same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
        scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

        # Per-head 1..3g causal continuation bonus (on copy heads shifted +1; on induction head 3 directly on j!)
        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
        m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
        m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
        lb = self.ptr_lex_bias_h.float()
        bonus_copy = (
            lb[:3, 0][None, :, None, None] * m1_s[:, None].float()
            + lb[:3, 1][None, :, None, None] * m2_s[:, None].float()
            + lb[:3, 2][None, :, None, None] * m3_s[:, None].float()
        )
        bonus_ind = (
            lb[3:4, 0][None, :, None, None] * m1[:, None].float()
            + lb[3:4, 1][None, :, None, None] * m2[:, None].float()
            + lb[3:4, 2][None, :, None, None] * m3[:, None].float()
        )
        scores_h = scores_h + torch.cat((bonus_copy, bonus_ind), dim=1)

        # Masking: heads 0..2 use allowed (j<=t); head 3 (induction) uses strict_prev (j<t) & next_id != eos!
        ind_valid = strict_prev & (next_ids_pad != eos)[:, None, :]
        mask_4h = torch.cat((allowed.unsqueeze(1).expand(-1, 3, -1, -1), ind_valid.unsqueeze(1)), dim=1)
        scores_h = scores_h.masked_fill(~mask_4h, float("-inf"))
        null_col = torch.zeros((b, 4, t, 1), device=ids.device, dtype=torch.float32)
        full_ptr = torch.cat((scores_h, null_col), dim=-1).softmax(dim=-1)
        ptr_w = full_ptr[..., :-1]    # [B, 4, T, T]
        ptr_null = full_ptr[..., -1]  # [B, 4, T]

        # 6 Suffix branches
        suf_w_list, suf_has_list, suf_stats, suf_confs = self._suffix_branches(
            ids, length, clength, strict_prev, allowed, eos
        )

        # CopyAbstain 11-branch MLP router
        ptr_confs = [ptr_w[:, hi].max(dim=-1).values.detach() for hi in range(4)]
        router_feats = torch.cat(
            [x_final.float(), suf_stats.float(), torch.stack(ptr_confs + suf_confs, dim=-1).float()],
            dim=-1,
        )
        r_logits = self.router_out(F.silu(self.router_in(router_feats.to(self.router_in.weight.dtype)))).float()
        r_logits = r_logits + self.router_bias_init
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        ind_has = ind_valid.any(dim=-1)
        branch_mask = torch.stack(
            [no_mask, no_mask, no_mask, no_mask, ~ind_has] + [~hk for hk in suf_has_list],
            dim=-1,
        )
        r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
        mix_probs = r_logits.softmax(dim=-1)

        # MoS-Morph head weights (composed once per batch!)
        w_lm = self.head.weight + self.morph_to_head(morph_m)
        w_mos = self.mos_base + morph_m  # [V, mos_rank]
        mos_pi = self.mos_gate(x_final).float().softmax(dim=-1)  # [B, T, 2]
        mos_h = self.mos_q(x_final)  # [B, T, mos_rank]

        out_pkg = (
            x_final,
            w_lm,
            mos_h,
            w_mos,
            mos_pi,
            ptr_w,
            ptr_null,
            suf_w_list,
            cont_toks,
            mix_probs,
        )
        if aux:
            return out_pkg, balance / c.num_hidden_layers, torch.stack(bal_loads, dim=0)
        return out_pkg

    def _compute_gen_logprobs_chunk(self, x_c: torch.Tensor, w_lm: torch.Tensor, mos_h_c: torch.Tensor, w_mos: torch.Tensor, mos_pi_c: torch.Tensor):
        logits_1 = F.linear(x_c, w_lm).float()
        if self.config.logit_calib:
            logits_1 = logits_1 + F.logsigmoid(self.calib_a * logits_1 + self.calib_b)
        log_z1 = logits_1.logsumexp(dim=-1)
        logits_2 = F.linear(mos_h_c, w_mos).float()
        log_z2 = logits_2.logsumexp(dim=-1)
        return logits_1, log_z1, logits_2, log_z2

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
    ):
        out_pkg, balance, bal_loads = self.distributions(
            ids,
            aux=True,
            router_row_weights=router_row_weights,
            lex_drop=lex_drop,
            engram_drop=engram_drop,
            resid_drop=resid_drop,
            routed_drop=routed_drop,
            use_grouped_mm=use_grouped_mm,
        )
        x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg

        # Non-generative exact probability mass on target y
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

        # Chunked MoS-Morph exact NLL + z_loss (4 static chunks over B*T -> cuts peak logit VRAM by 4x!)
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
        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (tok_nll.mean(dim=-1) * rw).mean()
            else:
                main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * (z_loss_sum / float(n_pos))
        return loss, tok_nll.detach(), bal_loads

    @torch.no_grad()
    def apply_router_bias_update(self, bal_loads_acc: torch.Tensor, gamma: float):
        if gamma <= 0.0:
            return
        for li, layer in enumerate(self.layers):
            load = bal_loads_acc[li].float()
            expected = load.mean()
            layer.router_bias.add_(gamma * torch.sign(expected - load))

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        # Deterministic FP32 eval dispatch (use_grouped_mm=False ensures <1e-6 batch & future invariance!)
        out_pkg = self.distributions(input_ids, aux=False, use_grouped_mm=False)
        x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        t = input_ids.size(1)

        l1, _, l2, _ = self._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
        p_gen_vocab = mos_pi[..., 0:1] * l1.softmax(dim=-1) + mos_pi[..., 1:2] * l2.softmax(dim=-1)

        w_gen = mix_probs[..., 0:1]
        cpy_total = None
        for hi in range(3):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi].unsqueeze(-1)
            term = w_h * ptr_w[:, hi]
            cpy_total = term if cpy_total is None else (cpy_total + term)

        # Head 3 is induction (emits cont_toks = ids[j+1])
        w_ind = mix_probs[..., 4:5]
        w_gen = w_gen + w_ind * ptr_null[:, 3].unsqueeze(-1)
        cont_w_total = w_ind * ptr_w[:, 3]
        for idx_k, wk in enumerate(suf_w_list):
            cont_w_total = cont_w_total + mix_probs[..., 5 + idx_k : 6 + idx_k] * wk

        probs = w_gen * p_gen_vocab
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)

        logprobs = probs.clamp_min(1e-30).log()
        # Exact log-normalization guarantees logsumexp_err < 1e-6 for PR #149!
        logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


Gen27W7Config.register_for_auto_class()
Gen27W7ForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_w7_config(name: str, morph_vocab_size: int = 21000, morph_nnz: int = 285000) -> Gen27W7Config:
    name = name.lower()
    if name == "alberti_v4_a":
        # Arm A (Neon High): 1.60 epochs (800M tok, B=80, 10k steps), 18L d=512 Q384/KV128,
        # MoE-64 x 320 top-3 + shared=512 gated, NO Value Embeddings (~59.3M act / ~708M tot)
        return Gen27W7Config(
            hidden_size=512,
            num_hidden_layers=18,
            attn_dim=384,
            head_dim=64,
            num_kv_heads=2,
            moe_experts=64,
            moe_topk=3,
            moe_expert_dim=320,
            moe_shared_dim=512,
            value_embeds=0,
            morph_vocab_size=morph_vocab_size,
            morph_nnz=morph_nnz,
        )
    if name == "alberti_v4_b":
        # Arm B (Astra High): 1.50 epochs (750M tok, B=64, 11.7k steps), 18L d=512 Q384/KV128,
        # MoE-64 x 320 top-3 + shared=576 gated + 2 symmetric Value Embeddings (~64.6M act / ~714M tot)
        return Gen27W7Config(
            hidden_size=512,
            num_hidden_layers=18,
            attn_dim=384,
            head_dim=64,
            num_kv_heads=2,
            moe_experts=64,
            moe_topk=3,
            moe_expert_dim=320,
            moe_shared_dim=576,
            value_embeds=2,
            morph_vocab_size=morph_vocab_size,
            morph_nnz=morph_nnz,
        )
    if name == "alberti_v4_b_moe128g":
        # Variante de un solo cambio sobre alberti_v4_b (CervantesLabs/Neorichi): solo cambia el MoE.
        return Gen27W7Config(
            hidden_size=512,
            num_hidden_layers=18,
            attn_dim=384,
            head_dim=64,
            num_kv_heads=2,
            moe_experts=128,
            moe_topk=6,
            moe_expert_dim=160,
            moe_shared_dim=576,
            value_embeds=2,
            morph_vocab_size=morph_vocab_size,
            morph_nnz=morph_nnz,
        )
    raise ValueError(f"Unknown Wave 7 preset: {name!r}")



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
        self.register_buffer("corpus", None, persistent=False)
        self.register_buffer("invalid_bpe", None, persistent=False)
        self.register_buffer("offset", None, persistent=False)
        self.register_buffer("position", None, persistent=False)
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
        tabs = {n: b for n, b in self.named_buffers() if n.startswith("ng_")}
        if getattr(self.config, "paola_tablas_cpu", False) and any(b.device.type != "cpu" for b in tabs.values()):
            for n, b in tabs.items():
                self._buffers[n] = b.cpu()
            tabs = {n: self._buffers[n] for n in tabs}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return tabs

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        if self.corpus is None:
            # Build the immutable tables once. Never send input tokens to the builder.
            tables = _phrase_tables(self.config._name_or_path)
            for name in ("offset", "position", "invalid_bpe", "corpus"):
                setattr(self, name, tables[name])  # Paola: el índice se queda en la CPU
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= 1000:
            raise ValueError("Ventana fuera de 1..1000")
        if input_ids.size(0)>1:
            lp=torch.cat([Gen27W7NGJForCausalLM.forward(self,row.contiguous()).logits
                          for row in input_ids.split(1)],dim=0)
            loss = None if labels is None else F.nll_loss(
                lp[:,:-1].reshape(-1,lp.size(-1)),labels[:,1:].reshape(-1))
            return CausalLMOutput(logits=lp,loss=loss)
        self._ng_tabs()  # Paola E5: con paola_tablas_cpu, las tablas salen de la GPU antes de la red
        lp, x_final, mix = w7_dist_full(self, input_ids)
        lp = lp.float()
        lp_red = lp
        tabs = self._ng_tabs()
        if tabs:
            dt = next(iter(tabs.values())).device
            (f_t, B, S, _), hs = ng_feats(tabs, self.ng_orders, input_ids.to(dt))
            f, B, S = f_t.to(lp.device), B.to(lp.device), S.to(lp.device)
            w = self.ng_gate(f, B, S, x_final, mix)
            b, t, V = lp.shape
            p = lp.exp()
            coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(-1)
            out = p * coef[..., None]
            flat = out.view(b * t, V)
            for i, o in enumerate(self.ng_orders):
                pk, pa = tabs[f"ng_pk{o}"], tabs[f"ng_pa{o}"]
                h, fi = hs[i], f_t[..., i]
                lo = torch.searchsorted(pk, h)
                hi = torch.searchsorted(pk, h | _NG_LOW, right=True)
                n = torch.where(fi, hi - lo, 0).flatten()
                tot = int(n.sum())
                if tot == 0:
                    continue
                rows = torch.repeat_interleave(torch.arange(b * t, device=dt), n)
                start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                idx = lo.flatten()[rows] + (torch.arange(tot, device=dt) - start)
                tok = (pk[idx] & _NG_LOW).to(lp.device)
                val = pa[idx].float().to(lp.device)
                rows = rows.to(lp.device)
                val = val * (w[..., 1 + i] / B[..., i]).flatten()[rows]
                flat.index_put_((rows, tok), val, accumulate=True)
            lp = out.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        lp_ng = lp
        idx = dict(position=self.position,offset=self.offset,corpus=self.corpus)
        pack = feature_pack(input_ids,lp,idx)
        if not hasattr(self,"_readout") or next(self._readout.parameters()).device!=lp.device:
            with torch.random.fork_rng(devices=[]):
                readout = Gate()
            readout.load_state_dict({k:torch.tensor(x) for k,x in self.config.readout_weights.items()})
            object.__setattr__(self,"_readout",readout.to(lp.device).eval().requires_grad_(False))
        lp = self._readout(lp,pack,self.config.readout_mode)
        lp_comp = lp

        if not hasattr(self,"_admissible") or self._admissible.device!=lp.device:
            self._admissible=clear_observed(self.invalid_bpe.cpu(),self.corpus.cpu()).to(lp.device)
        lp=(lp-self.config.pair_penalty*self._admissible[input_ids]).log_softmax(-1)
        if getattr(self.config, "paola_refinador", None) and not self.training:
            lp = _paola_refina(self, input_ids, lp, lp_comp, lp_ng, lp_red, pack)
        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


Gen27W7NGJConfig.register_for_auto_class()
Gen27W7NGJForCausalLM.register_for_auto_class("AutoModelForCausalLM")


"""Causal retrieval of training phrases, plus inference from already observed match outcomes."""
import math
import torch
import torch.nn.functional as F

def hash4(a,b,c,d):
    # This is only a bucket index. Every retrieved token is compared exactly.
    return (((a.int()*19009+b.int())*33391+c.int())*62003+d.int())&((1<<25)-1)


def lookup(ids,stream,offset,position,slots=1536,depth=32):  # Paola: 96 y 32 en #284
    if stream.device!=ids.device:
        # Paola: consulta en la CPU y devuelve el resultado a la GPU.
        return tuple(o.to(ids.device) for o in lookup(ids.to(stream.device),stream,offset,position,slots,depth))
    b,t=ids.shape
    pad=F.pad(ids,(3,0))
    key=hash4(*(pad[:,i:i+t] for i in range(4))).long()
    first=offset[key].long()
    count=(offset[key+1]-first)
    j=torch.arange(slots,device=ids.device)
    use=count[...,None]>j
    # Deterministic evenly spaced sample of busy buckets.
    ref=first[...,None]+(count.clamp_min(slots)[...,None]*j)//slots
    end=position[ref.masked_fill(~use,0)].long()
    match=use
    length=torch.zeros_like(end,dtype=torch.int32)
    left=F.pad(ids,(depth,0),value=-1)
    within=end%1001
    for i in range(depth):
        current=left[:,depth-i:depth-i+t,None]
        match=match & (within>=i) & (current!=1) & (stream[(end-i).clamp_min(0)]==current)
        length+=match.int()
    longest=length.amax(-1)
    support=(length==longest[...,None])&(length>=4)
    cnt=support.sum(-1)
    tokens=stream[end+1].long()
    return longest,cnt,support,tokens


def _change(lp,ids,features):
    # Length, exact multiplicity, and the empirical advantage of the last few matches.
    length,cnt,support,tok=features
    freq=support.float()/cnt.clamp_min(1)[...,None]
    nxt=F.pad(ids[:,1:],(0,1))
    hit=(freq*(tok==nxt[...,None])).sum(-1)
    p=lp.gather(2,nxt[...,None]).squeeze(-1).exp()
    # Previous log likelihood ratio with a conservative 20% match mixture.
    llr=torch.where(cnt>0,torch.log(.8+.2*hit/p.clamp_min(1e-12)),0.).clamp(-1,4)
    t=ids.shape[1]
    ix=torch.arange(t,device=p.device)
    gap=ix[:,None]-ix[None,:]
    d=(ids==1).int().cumsum(1)
    causal=(gap>0)&(d[:,:,None]==d[:,None,:])
    history=((causal.float()*(-gap.clamp_min(0)/48.).exp())@llr[...,None]).squeeze(-1)
    # Condition on how surprising the already matched prefix was. Each term
    # at query t is a past token ending no later than t.
    valid_length=(gap<=length[:,:,None])&causal
    surprisal=(valid_length.float()@(-p.clamp_min(1e-15).log())[...,None]).squeeze(-1)
    return freq,history,surprisal


def phrase_heads(ids,lp,features,num_keys):
    length,cnt,support,tok=features
    freq,history,surprisal=_change(lp,ids,features)
    x=length.float()
    # All coefficients are specified before scoring, never fit on the exam.
    base=-4.5+.62*(x-4).clamp_max(14)+.13*cnt.clamp_min(1).log()
    odds=surprisal+cnt.clamp_min(1).log()-math.log(num_keys)
    for name,logodds in (
        ("short",base),("steep",base+.9),("long",base-1.6),
        ("evidence",base+.35*history.clamp(-4,6)),
        ("rare",base+.18*odds.clamp(-6,6)+.25*history.clamp(-4,6)),
        ("surprisal",.44*odds.clamp(-13,10)-4.5+.27*(x-4).clamp_max(15)),
        ("cautious",base-1.6+.24*history.clamp(-5,7))):
        weight=logodds.sigmoid().clamp_max(.91)*(cnt>0)
        yield name,weight,freq


def apply_mix(lp,tok,weight,freq):
    p=lp.exp()*(1-weight[...,None])
    p.scatter_add_(2,tok,weight[...,None]*freq)
    return p.clamp_min(1e-35).log()


def clear_observed(invalid,corpus):
    # Avoid penalizing any tokenizer exception attested in the public training prefix.
    bad=invalid.clone()
    docs=corpus.reshape(-1,1001)
    for x in docs.split(4000):
        bad[x[:,:-1].long(),x[:,1:].long()]=False
    return bad


def feature_pack(ids,lp,index):
    n=len(index["position"])
    f=lookup(ids,index["corpus"],index["offset"],index["position"])
    length,cnt,support,tok=f
    freq,history,surprisal=_change(lp,ids,f)
    p=lp.exp()
    # Which candidate continuations have already been observed in this document?
    lag=torch.arange(ids.size(1),device=ids.device)
    d=(ids==1).int().cumsum(1)
    valid=(lag[:,None]>=lag[None,:])&(d[:,:,None]==d[:,None,:])
    seen=torch.zeros_like(p).scatter_add_(2,ids[:,None,:].expand(-1,ids.size(1),-1),valid.float()).clamp_max_(1.)
    prob=p.gather(2,tok)
    ent=-(lp*p).sum(-1)
    top=p.topk(2,-1)
    prob_match=(prob*freq).sum(-1)
    agreement=((top.indices[:,:,:1]==tok)*freq).sum(-1)
    repeated=(seen*p).sum(-1)
    vote=((tok==tok.gather(2,freq.argmax(-1,keepdim=True)))*freq).sum(-1)
    same=(seen.gather(2,tok)*freq).sum(-1)
    x=length.float()
    odds=surprisal+cnt.clamp_min(1).log()-math.log(n)
    prior=.44*odds.clamp(-13,10)-4.5+.27*(x-4).clamp_max(15)
    features=torch.stack((ent/4,top.values[...,0],top.values[...,1],repeated,
        torch.log1p(valid.sum(-1).float())/7.,x/10.,cnt.float().log1p()/4.,odds.clamp(-20,20)/8.,
        history.clamp(-10,10)/4.,(cnt>0).float(),agreement,vote,same,
        prob_match,-prob_match.clamp_min(1.e-9).log()/10.,surprisal.clamp_max(60)/30.),-1)
    return (features,prior,cnt,tok,freq,seen)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,24),nn.SiLU(),nn.Linear(24,3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def controls(self,pack):
        temp,seen,trust=self.net(pack[0]).unbind(-1)
        return .12*temp.tanh(),.7*seen.tanh(),4*torch.tanh(trust/3)

    def forward(self,lp,pack,mode="full"):
        features,prior,cnt,tok,freq,seen=pack
        temp,copy,bias=self.controls(pack)
        if mode in ("fixed","trust"):
            core=lp
        else:
            core=(lp*(1+temp[...,None])+(copy[...,None]*seen if mode!="temp" else 0)).log_softmax(-1)
        if mode in ("fixed","temp","core"):bias=0
        w=(prior+bias).sigmoid().clamp_max(.91)*(cnt>0)
        q=core.exp()*(1-w[...,None])
        return q.scatter_add(2,tok,w[...,None]*freq).clamp_min(1.e-35).log()


import hashlib
import json
from pathlib import Path
import numpy as np
DATA="rubenfb23/parametro-golfo-train"
DREV="afaac338583a34e7437504a26f2bfb12f7424285"
_INDEX_ROWS = 500000
_INDEX_DIGEST = "d5337ee941f1ced9c444c032f16f91ce397c1336d6f1c433fc507fb80e3af6c7"
def conflicts(path):
    t=json.loads(Path(path).read_text(encoding="utf-8"))
    model=t["model"]
    assert t["pre_tokenizer"]["type"]=="ByteLevel" and model["type"]=="BPE"
    vocab=model["vocab"]
    pairs=[(vocab[a],vocab[b],vocab[a+b]) for a,b in model["merges"]]
    n=len(vocab)
    left=[[] for _ in range(n)]
    right=[[] for _ in range(n)]
    for rank,(a,b,c) in enumerate(pairs):
        left[a].append((rank,c))
        right[b].append((rank,c))
    def parents(node,edges,rank):
        yield node
        for r,c in edges[node]:
            if r>rank:
                yield from parents(c,edges,r)
    bad=np.zeros((n,n),dtype=np.bool_)
    # Replay internal merges in isolation. If a pair across the boundary
    # would win before the two tokens finish forming, downweight it.
    for rank,(a,b,c) in enumerate(pairs):
        x=list(parents(a,right,rank))
        y=list(parents(b,left,rank))
        bad[np.ix_(x,y)]=True
    assert not bad[1].any() and not bad[:,1].any()
    return bad


def _phrase_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(path,h):
    if not path.is_file() or _phrase_sha(path)!=h:
        raise ValueError(f"Hash mismatch for {path}")


def _rebuild_index(n, tokenizer):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    import pyarrow.parquet as pq
    import numpy as np
    import torch
    filename = "data/train-00000-of-00004.parquet"
    cached = try_to_load_from_cache(DATA, filename, revision=DREV, repo_type="dataset")
    if not isinstance(cached, str):
        cached = hf_hub_download(DATA, filename, revision=DREV, repo_type="dataset", token=False)
    file = Path(cached)
    require(file,"1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766")
    arr=torch.empty((n,1001),dtype=torch.int16)
    i=0
    for b in pq.ParquetFile(file).iter_batches(batch_size=4000,columns=["tokens"]):
        take=min(n-i,len(b))
        row=b.column(0).flatten().to_numpy().reshape(len(b),1001)[:take]
        arr[i:i+take].numpy()[:]=row
        i+=take
        if i==n:break
    if i!=n:raise RuntimeError("Training shard ended early")
    device="cpu"
    keys=torch.empty((n,997),dtype=torch.int32,device=device)
    for j in range(0,n,4096):
        x=arr[j:j+4096].to(device)
        keys[j:j+len(x)]=hash4(x[:,:997],x[:,1:998],x[:,2:999],x[:,3:1000])
    values,order=keys.flatten().sort(stable=True)
    del keys
    bins=torch.arange((1<<25)+1,device=device,dtype=torch.int32)
    offset=torch.searchsorted(values,bins,out_int32=True).cpu()
    del values,bins
    pos=torch.empty(len(order),dtype=torch.int32)
    for j in range(0,len(pos),4000000):
        v=order[j:j+4000000].int()
        pos[j:j+len(v)]=v+4*(v//997)+3
    del order
    return dict(corpus=arr.flatten(),offset=offset,position=pos,invalid_bpe=torch.from_numpy(conflicts(tokenizer)))



def _index_digest(tables):
    # Recreate the original safetensors header and stream the bytes without
    # a second multi-GB allocation or a persistent copy of the training rows.
    import hashlib
    import json
    import struct
    meta, start = {}, 0
    for name, dtype in (("offset", "I32"), ("position", "I32"), ("corpus", "I16"), ("invalid_bpe", "BOOL")):
        v = tables[name]
        end = start + v.numel() * v.element_size()
        meta[name] = dict(dtype=dtype, shape=list(v.shape), data_offsets=[start, end])
        start = end
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    digest = hashlib.sha256(struct.pack("<Q", len(header)) + header)
    for name in meta:
        digest.update(memoryview(tables[name].numpy()).cast("B"))
    return digest.hexdigest()


def _phrase_tables(model_path):
    from pathlib import Path
    tokenizer = Path(model_path) / "tokenizer.json"
    if not tokenizer.is_file():
        raise FileNotFoundError("Use the local ck_NNN directory with the official tokenizer.json")
    tables = _rebuild_index(_INDEX_ROWS, tokenizer)
    if _index_digest(tables) != _INDEX_DIGEST:
        raise ValueError("The reconstructed training index differs from the scored export")
    return tables


# Paola E2 · mezcla final de dos estados de la misma trayectoria (idea de CalvoSeko #288/#289, Apache-2.0).
class PaolaMezcla(Gen27W7NGJForCausalLM):
    PESO_ANTERIOR = 0.05
    SHA_ANTERIOR = "429f249eb6cb33f9651a45a758637cce11085d4a65aab6efbf51cb9d1130ad27"

    def load_previous(self):
        from pathlib import Path
        from safetensors import safe_open
        path = Path(self.config._name_or_path) / "previous.safetensors"
        require(path, self.SHA_ANTERIOR)
        previous = Gen27W7NGJForCausalLM(self.config)
        self.shared_names = [k for k in previous._buffers if k.startswith("ng_")
                             or k in ("corpus", "invalid_bpe", "offset", "position")]
        for name in self.shared_names:
            previous._buffers.pop(name)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keep = {k: f.get_tensor(k) for k in f.keys() if k not in self.shared_names}
        previous.load_state_dict(keep, strict=True, assign=True)
        object.__setattr__(self, "previous", previous.to(next(self.parameters()).device).eval())

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        model.load_previous()
        return loaded

    def forward(self, input_ids, labels=None, **kwargs):
        if getattr(self.config, "mezcla_rutas", False) and not self.training:
            # Mezcla de rutas de expertos (VictorUceda, PR #304/#305): tres pasadas completas de la tubería W'.
            p = super().forward(input_ids=input_ids).logits.exp() * _PESO_NORMAL
            try:
                for k_ruta, tau_ruta in _RUTAS_EXTRA:
                    _RUTA.update(k=k_ruta, tau=tau_ruta)
                    p = p + super().forward(input_ids=input_ids).logits.exp() * ((1.0 - _PESO_NORMAL) / len(_RUTAS_EXTRA))
            finally:
                _RUTA.update(k=None, tau=None)
            now = p.clamp_min(1e-35).log()
            now = now - now.logsumexp(-1, keepdim=True)
        else:
            now = super().forward(input_ids=input_ids).logits
        prev = self.previous
        for k in self.shared_names:
            prev._buffers[k] = self._buffers[k]
            prev._non_persistent_buffers_set.add(k)
        prev._admissible = self._admissible
        old = prev(input_ids=input_ids).logits
        lp = torch.logaddexp(now + math.log(1 - self.PESO_ANTERIOR), old + math.log(self.PESO_ANTERIOR))
        lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


PaolaMezcla.register_for_auto_class("AutoModelForCausalLM")


# Paola E4 · mezcla de rutas de expertos (VictorUceda, PR #304/#305, Apache-2.0). Sin parámetros nuevos.
# Ruta normal: los 6 expertos mejor puntuados. Rutas extra: el 6.º sustituido por el 7.º, y 7 expertos.
_RUTA = {"k": None, "tau": None}
_RUTAS_EXTRA = ((None, float("inf")), (7, None))
_PESO_NORMAL = 0.5


def _RUTA_PICK(sel, k):
    v, idx = sel.topk(k + 1, dim=-1)
    top = idx[:, :k]
    if _RUTA["tau"] is None:
        return top
    cambia = (v[:, k - 1] - v[:, k]) < _RUTA["tau"]
    top = top.clone()
    top[:, k - 1] = torch.where(cambia, idx[:, k], top[:, k - 1])
    return top


# Paola E5 · refinador de la cohorte de las 64 candidatas finales (código propio, Apache-2.0).
# Ajustado solo con filas del prefijo de entreno (nunca con el examen); ver config.paola_refinador["receta"].
# Reparte de nuevo la masa de las 64 candidatas y conserva su total; fuera de la cohorte nada cambia.
class _PaolaRefinador(nn.Module):
    def __init__(self, nin, h):
        super().__init__()
        self.rank = nn.Embedding(64, 8)
        self.mlp = nn.Sequential(nn.Linear(nin, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))


def _paola_refinador(m, device):
    r = m.__dict__.get("_paola_ref")
    if r is not None and r[0].rank.weight.device == device:
        return r
    from pathlib import Path
    from safetensors.torch import load_file
    cfg = m.config.paola_refinador
    path = Path(m.config._name_or_path) / cfg["archivo"]
    require(path, cfg["sha256"])
    t = load_file(str(path), device="cpu")
    net = _PaolaRefinador(cfg["nin"], cfg["h"])
    net.load_state_dict({k[3:]: v for k, v in t.items() if k.startswith("cr.")}, strict=True)
    net = net.to(device).eval().requires_grad_(False)
    r = (net, t["tbytes"].to(device), t["cid"].to(device), t["pref_bits"].to(device))
    object.__setattr__(m, "_paola_ref", r)
    return r


def _paola_refina(m, ids, fin, lp_gate, lp_ng, lp_net, pack):
    assert ids.size(0) == 1 and m.config.readout_mode == "full"
    net, tbytes, cid, bits = _paola_refinador(m, fin.device)
    features, prior, cnt, tok, freq, seen = pack
    temp, copy, bias = m._readout.controls(pack)
    core = (lp_ng * (1 + temp[..., None]) + copy[..., None] * seen).log_softmax(-1)
    wg = (prior + bias).sigmoid().clamp_max(.91) * (cnt > 0)
    pen = m.config.pair_penalty * m._admissible[ids].float()
    zc = (core.exp() * torch.exp(-pen)).sum(-1)
    hc = -(core.exp() * core).sum(-1)
    hf = -(fin.exp() * fin).sum(-1)
    gi = torch.stack([temp, copy, bias, prior, wg, cnt.float(), (features[..., 5] * 10.0).float(), zc, hc, hf], -1)[0]
    f0 = fin[0]
    T, V = f0.shape
    dev = f0.device
    tie = torch.arange(V, device=dev, dtype=torch.float32) * (-1e-7 / V)
    topf = (f0 + tie).topk(64, -1).indices
    src = torch.stack([s[0].gather(1, topf) for s in (fin, lp_gate, lp_ng, lp_net, core)], -1)
    admf = m._admissible[ids[0]].gather(1, topf).float()
    seenf = (seen[0] > 0.5).gather(1, topf).float()
    # Continuaciones distintas de la coincidencia más larga: las 32 con más posiciones que las apoyan
    tk = torch.where(freq[0] > 0, tok[0], V)
    S = tk.size(-1)
    srt, _ = tk.sort(-1)
    new = torch.ones_like(srt, dtype=torch.bool)
    new[:, 1:] = srt[:, 1:] != srt[:, :-1]
    gid = new.long().cumsum(-1) - 1
    cnts = torch.zeros(T, S, device=dev).scatter_add_(1, gid, (srt < V).float())
    vals = torch.full((T, S), V, device=dev, dtype=srt.dtype).scatter_(1, gid, srt)
    c32, i32 = cnts.topk(32, -1)
    u32 = torch.where(c32 > 0, vals.gather(1, i32), V)
    tot = c32.sum(-1, keepdim=True).clamp_min(1)
    sh = c32 / tot
    top2 = sh.topk(2, -1).values
    frf = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], -(sh * sh.clamp_min(1e-9).log()).sum(-1)], -1)
    l_in = src[..., 0]
    cntc = ((topf[:, :, None] == u32[:, None, :]).float() * c32[:, None, :]).sum(-1)
    lin0 = l_in.logsumexp(-1, keepdim=True)
    feats = [src.clamp_min(-30) / 10, net.rank.weight[None].expand(T, -1, -1), seenf[..., None], admf[..., None],
             torch.log1p(cntc)[..., None] / 3, (cntc / tot)[..., None],
             ((l_in - lin0).clamp_min(-30) / 10)[..., None], (tbytes[topf] / 8)[..., None]]
    p = l_in.exp()
    ct = cid[topf]
    same = (ct[:, :, None] == ct[:, None, :]).float()
    g_same = ((same - torch.eye(64, device=dev)[None]).clamp_min(0) * p[:, None, :]).sum(-1)
    a_ = topf[:, :, None].expand(-1, -1, 64)
    b_ = topf[:, None, :].expand(-1, 64, -1)
    pre = ((bits[a_, b_ >> 3].long() >> (b_ & 7)) & 1).float()   # pre[t, i, k]: la candidata i es prefijo propio de k
    g_pref_of = (pre * p[:, None, :]).amax(-1)
    g_has_pref = (pre.transpose(1, 2) * p[:, None, :]).amax(-1)
    feats += [torch.log1p(g_same * 50)[..., None], g_pref_of[..., None] * 3, g_has_pref[..., None] * 3,
              (g_same > 0).float()[..., None]]
    pf = torch.stack([gi[:, 0] * 5, gi[:, 1], gi[:, 2] / 4, gi[:, 3] / 4, gi[:, 4], torch.log1p(gi[:, 5]) / 3,
                      gi[:, 6] / 16, torch.log(gi[:, 7].clamp_min(1e-9)), gi[:, 8] / 5, gi[:, 9] / 5], -1)
    pos = torch.arange(T, device=dev, dtype=torch.float32) / 1000
    pf = torch.cat([pf, pos[:, None], frf], -1)
    feats.append(pf[:, None, :].expand(-1, 64, -1))
    if m.config.paola_refinador.get("doc", False):
        feats.append(_paola_doc(ids[0], topf).half().float())   # en el ajuste se guardaron en fp16
    d = net.mlp(torch.cat(feats, -1)).squeeze(-1)
    unew = l_in + d
    newc = unew - unew.logsumexp(-1, keepdim=True) + l_in.logsumexp(-1, keepdim=True)
    return f0.scatter(1, topf, newc).log_softmax(-1)[None]


def _paola_doc(ids, topf, chunk=125):
    """Memoria del documento para las 64 candidatas (misma función que doc_feats en el ajuste). [T, 64, 4]."""
    T = ids.numel()
    dev = ids.device
    d = (ids == 1).int().cumsum(0)
    s = torch.arange(T, device=dev)
    nxt = torch.cat([ids[1:], ids.new_full((1,), -1)])
    prv = torch.cat([ids.new_full((1,), -2), ids[:-1]])
    out = torch.zeros(T, topf.size(1), 4, device=dev)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        t = s[a:b]
        same = d[a:b, None] == d[None, :]
        cand = topf[a:b, :, None]
        occ = (ids[None, None, :] == cand) & (same & (s[None, :] <= t[:, None]))[:, None, :]
        n1 = occ.sum(-1).float()
        last = torch.where(occ, s[None, None, :], torch.full_like(s, -1)[None, None, :]).amax(-1)
        rec = torch.where(last >= 0, torch.exp(-(t[:, None] - last).float() / 50), torch.zeros_like(n1))
        a2 = (ids[None, :] == ids[a:b, None]) & same & (s[None, :] < t[:, None])
        hit = nxt[None, None, :] == cand
        n2 = (hit & a2[:, None, :]).sum(-1).float()
        a3 = a2 & (prv[None, :] == prv[a:b, None]) & (s[None, :] >= 1) & (t[:, None] >= 1)
        n3 = (hit & a3[:, None, :]).sum(-1).float()
        out[a:b] = torch.stack([torch.log1p(n1) / 3, rec, torch.log1p(n2) / 2, torch.log1p(n3) / 2], -1)
    return out
