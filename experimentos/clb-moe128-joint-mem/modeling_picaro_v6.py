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


class PicaroV5Config(PretrainedConfig):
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
        # Picaro V5 modular frontier flags (all False / splinekan by default = exact moe128 baseline)
        use_fp32_head_hygiene: bool = False,
        use_attn_sinks: bool = False,
        use_ssmax: bool = False,
        use_ple_to_v: bool = False,
        use_sgfb: bool = False,
        use_bov: bool = False,
        use_mem_mosaic: bool = False,
        use_clean_clb: bool = False,
        clb_streams: int = 2,
        ffn_act: str = "splinekan",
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
        self.use_fp32_head_hygiene = bool(use_fp32_head_hygiene)
        self.use_attn_sinks = bool(use_attn_sinks)
        self.use_ssmax = bool(use_ssmax)
        self.use_ple_to_v = bool(use_ple_to_v)
        self.use_sgfb = bool(use_sgfb)
        self.use_bov = bool(use_bov)
        self.use_mem_mosaic = bool(use_mem_mosaic)
        self.use_clean_clb = bool(use_clean_clb)
        self.clb_streams = int(clb_streams)
        self.ffn_act = str(ffn_act)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def rotate_raw(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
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


def apply_parglu(x: torch.Tensor) -> torch.Tensor:
    """50/50 parallel smooth SiLU-quadratic + ReLU^2 split activation."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((F.silu(a) * (1.0 + 0.25 * a), F.relu(b).square()), dim=-1)


def apply_xielu(x: torch.Tensor, alpha_p: torch.Tensor, alpha_n: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Per-channel trainable xIELU activation (ICLR 2025)."""
    xf = x.float()
    ap = F.softplus(alpha_p.float())
    an = F.softplus(alpha_n.float())
    pos = ap * xf * xf + beta * xf
    neg = an * (torch.expm1(xf.clamp_max(0.0)) - xf) + beta * xf
    return torch.where(xf > 0.0, pos, neg).to(x.dtype)


class CleanCLBSublayer(nn.Module):
    """Exact rational Cayley butterfly stream mixer (S=2/4) with split routed/shared MoE write ports."""

    def __init__(self, d: int, streams: int = 2, split_write: bool = False):
        super().__init__()
        assert streams in (2, 4)
        self.d = d
        self.s = streams
        self.split_write = split_write
        self.n_rot = 1 if streams == 2 else 4
        self.inv_sqrt_d = 1.0 / math.sqrt(float(d))
        self.clb_read = nn.Linear(d, streams, bias=True)
        n_w = 2 * streams if split_write else streams
        self.clb_ctrl = nn.Linear(d, self.n_rot + streams + n_w, bias=True)
        base_w = torch.zeros(n_w, dtype=torch.float32)
        base_w[0] = 1.0
        if split_write:
            base_w[streams] = 1.0
        self.register_buffer("clb_base_w", base_w, persistent=False)
        self.reset_clb()

    def reset_clb(self) -> None:
        with torch.no_grad():
            self.clb_read.weight.zero_()
            self.clb_read.bias.fill_(-4.0)
            self.clb_read.bias[0] = 4.0
            self.clb_ctrl.weight.zero_()
            self.clb_ctrl.bias.zero_()

    def read(self, x_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = rms_norm(x_s.mean(dim=-2)) * self.inv_sqrt_d
        r = torch.softmax(self.clb_read(ctx).float(), dim=-1).to(x_s.dtype)
        h = (x_s * r.unsqueeze(-1)).sum(dim=-2)
        return h, ctx

    @staticmethod
    def _cayley_pair(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        c = (1.0 - t2) * inv
        s = (2.0 * t) * inv
        return c * a - s * b, s * a + c * b

    def write(self, x_s: torch.Tensor, ctx: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor | None = None) -> torch.Tensor:
        ctrl = self.clb_ctrl(ctx).float()
        t_raw = 1.5 * torch.tanh(ctrl[..., : self.n_rot])
        g_raw = ctrl[..., self.n_rot : self.n_rot + self.s]
        gamma = (1.0 - 0.12 * torch.sigmoid(g_raw - 3.0)).unsqueeze(-1)
        w_eff = self.clb_base_w + 0.5 * torch.tanh(ctrl[..., self.n_rot + self.s :])
        xf = x_s.float()
        if self.s == 2:
            x0, x1 = self._cayley_pair(xf[:, :, 0], xf[:, :, 1], t_raw[..., 0:1])
            xr = torch.stack((x0, x1), dim=-2)
        else:
            u0, u1 = self._cayley_pair(xf[:, :, 0], xf[:, :, 1], t_raw[..., 0:1])
            u2, u3 = self._cayley_pair(xf[:, :, 2], xf[:, :, 3], t_raw[..., 1:2])
            v0, v2 = self._cayley_pair(u0, u2, t_raw[..., 2:3])
            v1, v3 = self._cayley_pair(u1, u3, t_raw[..., 3:4])
            xr = torch.stack((v0, v1, v2, v3), dim=-2)
        out = gamma * xr
        if self.split_write and y_b is not None:
            wa = w_eff[..., : self.s].unsqueeze(-1)
            wb = w_eff[..., self.s : 2 * self.s].unsqueeze(-1)
            out = out + wa * y_a.float().unsqueeze(-2) + wb * y_b.float().unsqueeze(-2)
        else:
            wa = w_eff[..., : self.s].unsqueeze(-1)
            out = out + wa * y_a.float().unsqueeze(-2)
        return out.to(x_s.dtype)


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
    def __init__(self, d: int, h: int, ffn_act: str = "splinekan"):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.ffn_act = ffn_act
        if ffn_act == "splinekan":
            self.spline_coeff = _init_spline7(h)
        elif ffn_act == "xielu":
            self.xielu_ap = nn.Parameter(torch.full((h,), 0.4, dtype=torch.float32))
            self.xielu_an = nn.Parameter(torch.full((h,), -0.5, dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        hm = self.up(z)
        if self.ffn_act == "parglu":
            hm = apply_parglu(hm)
        elif self.ffn_act == "xielu":
            hm = apply_xielu(hm, self.xielu_ap, self.xielu_an)
        else:
            hm = apply_spline_kan7(hm, self.spline_coeff)
        return self.down(hm)


class PicaroV5Block(nn.Module):
    def __init__(self, c: PicaroV5Config, layer_idx: int):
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
        self._route_override: str = ""
        self.moe_exp_dim = c.moe_expert_dim
        self.moe_weighted_balance = c.moe_weighted_balance
        self.router = nn.Linear(d, c.moe_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(c.moe_experts))
        self.w_up = nn.Parameter(torch.empty(c.moe_experts, c.moe_expert_dim, d))
        self.w_down = nn.Parameter(torch.empty(c.moe_experts, d, c.moe_expert_dim))
        self.ffn_act = c.ffn_act
        if c.ffn_act == "splinekan":
            self.moe_spline_coeff = _init_spline7(c.moe_expert_dim)
        elif c.ffn_act == "xielu":
            self.xielu_moe_ap = nn.Parameter(torch.full((c.moe_expert_dim,), 0.4, dtype=torch.float32))
            self.xielu_moe_an = nn.Parameter(torch.full((c.moe_expert_dim,), -0.5, dtype=torch.float32))
        self.shared_ffn = DenseSharedFFN(d, c.moe_shared_dim, ffn_act=c.ffn_act)
        self.shared_gate = nn.Linear(d, 1, bias=False)

        # Picaro V5 optional per-layer frontier modules
        self.use_fp32_qk = c.use_fp32_head_hygiene
        if c.use_fp32_head_hygiene:
            self.q_norm_gamma = nn.Parameter(torch.ones((1, self.heads, 1, self.head_dim), dtype=torch.float32))
            self.k_norm_gamma = nn.Parameter(torch.ones((1, self.kv_heads, 1, self.head_dim), dtype=torch.float32))
        else:
            self.q_norm_gamma = None
            self.k_norm_gamma = None
        self.use_attn_sinks = c.use_attn_sinks
        self.ssmax_s = nn.Parameter(torch.zeros((1, self.heads, 1, 1), dtype=torch.float32)) if c.use_ssmax else None
        self.ple_to_v = nn.Linear(c.lex_ple_rank, self.kv_dim, bias=False) if c.use_ple_to_v else None
        self.sgfb_w = nn.Parameter(torch.zeros(d, dtype=torch.float32)) if c.use_sgfb else None
        self.sgfb_b = nn.Parameter(torch.zeros((), dtype=torch.float32)) if c.use_sgfb else None
        self.use_bov_layer = bool(c.use_bov and layer_idx >= (2 * c.num_hidden_layers) // 3)
        self.bov_gate = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), -4.0, dtype=torch.float32)) if self.use_bov_layer else None
        self.k_shift_logit = nn.Parameter(torch.zeros((1, self.kv_heads, 1, 1), dtype=torch.float32)) if c.use_mem_mosaic else None
        self.clb_attn = CleanCLBSublayer(d, c.clb_streams, split_write=False) if c.use_clean_clb else None
        self.clb_ffn = CleanCLBSublayer(d, c.clb_streams, split_write=True) if c.use_clean_clb else None

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor | None = None,
        log_n_vis: torch.Tensor | None = None,
        u_ple: torch.Tensor | None = None,
        x0_bov: torch.Tensor | None = None,
    ):
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        if self.ple_to_v is not None and u_ple is not None:
            v = v + self.ple_to_v(u_ple)
        if self.bov_gate is not None and x0_bov is not None:
            w_v = self.qkv.weight[self.attn_dim + self.kv_dim :]
            v_bov = F.linear(x0_bov.to(w_v.dtype), w_v).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        else:
            v_bov = None
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if v_bov is not None:
            g_bov = torch.sigmoid(self.bov_gate.float()).to(v.dtype)
            v = (1.0 - g_bov) * v + g_bov * v_bov.to(v.dtype)

        if ve_vec is not None and self.ve_gate is not None:
            ve_h = ve_vec.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v + self.ve_gate.to(v.dtype) * rms_norm(ve_h)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        if self.k_shift_logit is not None and doc_id is not None and t > 1:
            # Strictly causal intra-document Memory Mosaic key-shift blend (exact identity at init!)
            alpha_sh = (0.5 * torch.tanh(self.k_shift_logit.float())).to(k.dtype)
            same_prev = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False)[:, None, :, None]
            k_prev = F.pad(k[:, :, :-1, :], (0, 0, 1, 0))
            k = k + alpha_sh * (k_prev - k) * same_prev.to(k.dtype)

        if self.use_fp32_qk or self.ssmax_s is not None:
            with torch.autocast(z.device.type, enabled=False):
                qf = F.rms_norm(q.float(), (self.head_dim,), eps=1e-6)
                kf = F.rms_norm(k.float(), (self.head_dim,), eps=1e-6)
                if self.q_norm_gamma is not None:
                    qf = qf * self.q_norm_gamma.float()
                    kf = kf * self.k_norm_gamma.float()
                cos_f, sin_f = cos.float(), sin.float()
                qf = rotate_raw(qf, cos_f, sin_f)
                kf = rotate_raw(kf, cos_f, sin_f)
                q_scale = self.gain.float()
                if self.ssmax_s is not None and log_n_vis is not None:
                    tau_vis = (1.0 + self.ssmax_s.float() * (log_n_vis[:, None, :, None] - 5.5)).clamp_min(0.25)
                    q_scale = q_scale * tau_vis
                q = (qf * q_scale).to(v.dtype)
                k = kf.to(v.dtype)
        else:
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
            if self.use_attn_sinks:
                z_kv = k_full.new_zeros((b, self.heads, 1, self.head_dim))
                k_ext = torch.cat((z_kv, k_full), dim=2)
                v_ext = torch.cat((z_kv, v_full), dim=2)
                attn_logits = (q.float() @ k_ext.float().mT) * scale
                if attn_mask is not None:
                    m_ext = torch.cat((torch.ones((b, 1, t, 1), device=attn_mask.device, dtype=torch.bool), attn_mask), dim=-1)
                else:
                    tri_m = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
                    m_ext = torch.cat((torch.ones((t, 1), device=q.device, dtype=torch.bool), tri_m), dim=-1).view(1, 1, t, t + 1)
                attn_logits = attn_logits.masked_fill(~m_ext, float("-inf"))
                a = (attn_logits.softmax(dim=-1) @ v_ext.float()).to(q.dtype)
            else:
                attn_logits = (q.float() @ k_full.float().mT) * scale
                if attn_mask is not None:
                    attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))
                else:
                    tri_m = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
                    attn_logits = attn_logits.masked_fill(~tri_m, float("-inf"))
                a = (attn_logits.softmax(dim=-1) @ v_full.float()).to(q.dtype)
        elif self.use_attn_sinks:
            z_kv = k_full.new_zeros((b, self.heads, 1, self.head_dim))
            k_ext = torch.cat((z_kv, k_full), dim=2)
            v_ext = torch.cat((z_kv, v_full), dim=2)
            if attn_mask is not None:
                m_ext = torch.cat((torch.ones((b, 1, t, 1), device=attn_mask.device, dtype=torch.bool), attn_mask), dim=-1)
            else:
                tri_m = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
                m_ext = torch.cat((torch.ones((t, 1), device=q.device, dtype=torch.bool), tri_m), dim=-1).view(1, 1, t, t + 1)
            a = F.scaled_dot_product_attention(q, k_ext, v_ext, attn_mask=m_ext)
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

    def _apply_moe_act(self, h: torch.Tensor) -> torch.Tensor:
        if self.ffn_act == "parglu":
            return apply_parglu(h)
        if self.ffn_act == "xielu":
            return apply_xielu(h, self.xielu_moe_ap, self.xielu_moe_an)
        return apply_spline_kan7(h, self.moe_spline_coeff)

    def _route_moe(
        self,
        z: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        use_grouped_mm: bool,
    ):
        x = z.flatten(0, 1)  # [N, D]
        n_tok = x.size(0)
        k = self.moe_topk

        # True FP32 router (never downgraded to BF16 under autocast)
        if x.is_cuda:
            with torch.autocast("cuda", enabled=False):
                scores = F.linear(x.float(), self.router.weight.float())
        else:
            scores = F.linear(x.float(), self.router.weight.float())

        sel_scores = scores + self.router_bias.float()
        override = getattr(self, "_route_override", "")
        if override == "swap_last":
            _, top_ext = sel_scores.topk(k + 1, dim=-1)
            top_idx = torch.cat([top_ext[:, : k - 1], top_ext[:, k : k + 1]], dim=-1)
        elif override == "plus1":
            k = k + 1
            _, top_idx = sel_scores.topk(k, dim=-1)
        else:
            _, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]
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
            h_mid = self._apply_moe_act(h_mid).bfloat16()
            sorted_y = gmm(h_mid, self.w_down.bfloat16().transpose(-1, -2), offs=offs).to(x.dtype)
            unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
            out = (unsorted * flat_w[:, None]).view(n_tok, k, self.d).sum(dim=1)
        else:
            # Deterministic FP32 / FLOP-auditable path: exact per-token expert math (0 cross-token GEMM rounding drift!)
            if not self.training:
                # Token-independent deterministic gather-einsum for exact PR #149 (<1e-6 future & batch invariance!)
                # Computes each token's top-k experts independently of all other tokens in sequence or batch!
                w_u_sel = self.w_up[top_idx]    # [N, K, H, D]
                w_d_sel = self.w_down[top_idx]  # [N, K, D, H]
                h_mid = torch.einsum("nd,nkhd->nkh", x.float(), w_u_sel.float())
                h_mid = self._apply_moe_act(h_mid)
                y_sel = torch.einsum("nkh,nkdh->nkd", h_mid, w_d_sel.float())
                out = (y_sel * top_w.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)
            else:
                # Training fallback / FlopCounterMode exact matmul accounting path (counts 100% of MoE FLOPs!)
                out_acc = torch.zeros_like(x)
                for ei in range(self.moe_experts):
                    mask_e = flat_idx == ei
                    if mask_e.any():
                        pos_e = mask_e.nonzero(as_tuple=False).squeeze(-1)
                        tok_e = pos_e // k
                        x_e = x.index_select(0, tok_e)
                        h_e = self._apply_moe_act(F.linear(x_e, self.w_up[ei]))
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
        log_n_vis: torch.Tensor | None = None,
        u_ple: torch.Tensor | None = None,
        x0_bov: torch.Tensor | None = None,
    ):
        if self.clb_attn is not None:
            h_in, ctx_a = self.clb_attn.read(x)
            h_in = h_in + self.mix.to(h_in.dtype) * start
            z = rms_norm(h_in)
            z = self.canon_a(z, doc_id)
            a_out, v0_out = self._attention(z, cos, sin, v0, ve_vec, attn_mask, doc_id, log_n_vis, u_ple, x0_bov)
            a_out = apply_dyn_dropout(a_out, resid_drop, self.training)
            x = self.clb_attn.write(x, ctx_a, a_out)

            hf_in, ctx_f = self.clb_ffn.read(x)
            zn = rms_norm(hf_in)
            zn = self.canon_c(zn, doc_id)
            sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
            sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
            rt_out, bal, bal_load = self._route_moe(zn, tok_bal_w=tok_bal_w, use_grouped_mm=use_grouped_mm)
            if self.sgfb_w is not None:
                g_ffn = (2.0 * torch.sigmoid(F.linear(zn.float(), self.sgfb_w.float().unsqueeze(0)) + self.sgfb_b.float())).to(rt_out.dtype)
                rt_out = rt_out * g_ffn
            rt_out = apply_dyn_dropout(rt_out, routed_drop, self.training)
            x = self.clb_ffn.write(x, ctx_f, rt_out, sh_out)
            return x, v0_out, bal, bal_load

        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, ve_vec, attn_mask, doc_id, log_n_vis, u_ple, x0_bov)
        x = x + apply_dyn_dropout(a_out, resid_drop, self.training)

        zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
        rt_out, bal, bal_load = self._route_moe(zn, tok_bal_w=tok_bal_w, use_grouped_mm=use_grouped_mm)
        if self.sgfb_w is not None:
            g_ffn = (2.0 * torch.sigmoid(F.linear(zn.float(), self.sgfb_w.float().unsqueeze(0)) + self.sgfb_b.float())).to(rt_out.dtype)
            rt_out = rt_out * g_ffn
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


class PicaroV5ForCausalLM(PreTrainedModel):
    config_class = PicaroV5Config
    _supports_sdpa = True

    def __init__(self, config: PicaroV5Config):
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
        self.head_bias = nn.Parameter(torch.zeros(c.vocab_size, dtype=torch.float32)) if c.use_fp32_head_hygiene else None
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
        self.layers = nn.ModuleList(PicaroV5Block(c, i) for i in range(c.num_hidden_layers))
        self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
        self.readout_scales = nn.Parameter(torch.zeros(len(c.readout_layers)))
        self.backout_scale = nn.Parameter(torch.zeros(()))
        if c.use_clean_clb:
            out_w = torch.zeros(c.clb_streams, dtype=torch.float32)
            out_w[0] = 1.0
            self.clb_out_w = nn.Parameter(out_w)
        else:
            self.clb_out_w = None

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
        if self.head_bias is not None:
            nn.init.zeros_(self.head_bias)
        if self.clb_out_w is not None:
            with torch.no_grad():
                self.clb_out_w.zero_()
                self.clb_out_w[0] = 1.0
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            nn.init.zeros_(layer.shared_gate.weight)
            nn.init.normal_(layer.w_up, 0.0, 0.02)
            nn.init.normal_(layer.w_down, 0.0, res_std)
            if layer.ple_to_v is not None:
                nn.init.zeros_(layer.ple_to_v.weight)
            if layer.q_norm_gamma is not None:
                nn.init.ones_(layer.q_norm_gamma)
                nn.init.ones_(layer.k_norm_gamma)
            if layer.ssmax_s is not None:
                nn.init.zeros_(layer.ssmax_s)
            if layer.sgfb_w is not None:
                nn.init.zeros_(layer.sgfb_w)
                nn.init.zeros_(layer.sgfb_b)
            if layer.bov_gate is not None:
                nn.init.constant_(layer.bov_gate, -4.0)
            if layer.k_shift_logit is not None:
                nn.init.zeros_(layer.k_shift_logit)
            if layer.clb_attn is not None:
                layer.clb_attn.reset_clb()
                layer.clb_ffn.reset_clb()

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
        x0_bov = rms_norm(F.embedding(ids, tok_mat)).to(x.dtype) if c.use_bov else None
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        log_n_vis = torch.log(allowed.float().sum(dim=-1).clamp_min(1.0)) if c.use_ssmax else None
        cos = self.cos[:, :, :t].float() if (c.use_fp32_head_hygiene or c.use_ssmax) else self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].float() if (c.use_fp32_head_hygiene or c.use_ssmax) else self.sin[:, :, :t].to(x.dtype)

        # Precompute symmetric VE vectors if enabled
        ve_vecs = [ve(ids) for ve in self.value_emb_tables] if self.value_emb_tables is not None else None

        h = x.unsqueeze(-2).expand(b, t, c.clb_streams, c.hidden_size).clone() if c.use_clean_clb else x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        bal_loads: list[torch.Tensor] = []
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        readout_states: dict[int, torch.Tensor] = {}
        backout_h: torch.Tensor | None = None
        x_mid: torch.Tensor | None = None

        for idx_l, layer in enumerate(self.layers):
            if c.use_clean_clb:
                h_view = h[:, :, 0, :]
                if idx_l >= 1:
                    g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h_view)) - 2.0)
                    h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple).unsqueeze(-2)
                if self.lex_mid_proj is not None and idx_l == half_l:
                    g_mid = torch.sigmoid(self.lex_mid_gates(rms_norm(h_view)) - 2.0)
                    h = h + self.lex_mid_proj(torch.cat([p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_parts)], dim=-1)).unsqueeze(-2)
                if idx_l == half_l:
                    d_rm = self._rosa_mid_canon_inject(h_view, length, clength) - h_view
                    h = h + d_rm.unsqueeze(-2)
                    x_mid = rms_norm(h[:, :, 0, :])
                if idx_l >= c.num_hidden_layers - half_l:
                    skip_idx = c.num_hidden_layers - 1 - idx_l
                    h = h + self.unet_scales[skip_idx].to(h.dtype).view(1, 1, 1, -1) * enc_skips[skip_idx]
            else:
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
                h, start, cos, sin, v0, ve_in, attn_mask, doc, tok_bal_w, resid_drop, routed_drop, use_grouped_mm,
                log_n_vis=log_n_vis, u_ple=u_ple, x0_bov=x0_bov,
            )
            balance = balance + bl
            bal_loads.append(b_load)

            if idx_l in self.engram_layer_map:
                if c.use_clean_clb:
                    h0 = h[:, :, 0, :]
                    d_eng = self.engrams[self.engram_layer_map[idx_l]](h0, ids, cid, doc, eos, drop_p=engram_drop) - h0
                    h = h + d_eng.unsqueeze(-2)
                else:
                    h = self.engrams[self.engram_layer_map[idx_l]](h, ids, cid, doc, eos, drop_p=engram_drop)
            if idx_l < half_l:
                enc_skips.append(h)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h[:, :, 0, :] if c.use_clean_clb else h
            if idx_l == c.backout_layer:
                backout_h = h[:, :, 0, :] if c.use_clean_clb else h

        if c.use_clean_clb and self.clb_out_w is not None:
            h = (h.float() * self.clb_out_w.float().view(1, 1, c.clb_streams, 1)).sum(dim=-2).to(x.dtype)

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
        if self.config.use_fp32_head_hygiene:
            with torch.autocast(x_c.device.type, enabled=False):
                w_lm_f = w_lm.float()
                w_lm_f = w_lm_f - w_lm_f.mean(dim=0, keepdim=True)
                logits_1 = F.linear(x_c.float(), w_lm_f)
                if self.head_bias is not None:
                    logits_1 = logits_1 + self.head_bias.float()
                if self.config.logit_calib:
                    ca = self.calib_a.float().clamp(-4.0, 4.0)
                    cb = self.calib_b.float()
                    logits_1 = logits_1 + F.logsigmoid(ca * logits_1 + cb)
                log_z1 = logits_1.logsumexp(dim=-1)
                w_mos_f = w_mos.float()
                w_mos_f = w_mos_f - w_mos_f.mean(dim=0, keepdim=True)
                logits_2 = F.linear(mos_h_c.float(), w_mos_f)
                log_z2 = logits_2.logsumexp(dim=-1)
                return logits_1, log_z1, logits_2, log_z2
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
            if self.config.use_fp32_head_hygiene:
                z_loss_sum = z_loss_sum + (lz1 - lz1.detach().mean()).square().sum()
            else:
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


PicaroV5Config.register_for_auto_class()
PicaroV5ForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_v5_config(name: str, morph_vocab_size: int = 21000, morph_nnz: int = 285000) -> PicaroV5Config:
    name = name.lower()
    if name == "alberti_v4_a":
        # Arm A (Neon High): 1.60 epochs (800M tok, B=80, 10k steps), 18L d=512 Q384/KV128,
        # MoE-64 x 320 top-3 + shared=512 gated, NO Value Embeddings (~59.3M act / ~708M tot)
        return PicaroV5Config(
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
        return PicaroV5Config(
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
    if name in ("picaro_v5_moe128", "alberti_v4_b_moe128g"):
        return PicaroV5Config(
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
    raise ValueError(f"Unknown Picaro V5 preset: {name!r}")


# =====================================================================================================
# Picaro V6 Joint N-Gram Memory + Clean-CLB S=2 + Optional 12-State RFC 3629 UTF-8 DFA
# Crediting `moe128-memoria-conjunta` (pablosanchezcontento-afk, PR #267/#268, Apache-2.0) for the
# joint `0.5 * mix_nll + 0.5 * net_nll` training objective and chunked causal tables, upgraded with
# strict intra-document `<eos>` boundary masking, per-context unanimity `M/B`, Clean-CLB S=2, and DFA.
# =====================================================================================================
_NG6_P = 0x9E3779B97F4A7C15 - (1 << 64)
_NG6_M1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_NG6_M2 = 0x94D049BB133111EB - (1 << 64)
_NG6_LOW = (1 << 14) - 1
_NG6_SIGN = -(1 << 63)


def _ng6_shr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x >> k) & ((1 << (64 - k)) - 1)


def ng_hash_v6(ids: torch.Tensor, c: int) -> torch.Tensor:
    x = ids.long() + 1
    t = x.size(1)
    xp = F.pad(x, (c - 1, 0))
    h = torch.full_like(x, c)
    for k in range(c):
        h = h * _NG6_P + xp[:, k : k + t]
    h = h ^ _ng6_shr(h, 30)
    h = h * _NG6_M1
    h = h ^ _ng6_shr(h, 27)
    h = h * _NG6_M2
    h = h ^ _ng6_shr(h, 31)
    return (h & ~_NG6_LOW) ^ _NG6_SIGN


def doc_pos_len_v6(ids: torch.Tensor, eos_id: int = 1) -> torch.Tensor:
    b, t = ids.shape
    is_eos = ids == eos_id
    pos = torch.arange(t, device=ids.device, dtype=torch.long).view(1, t).expand(b, t)
    last_eos = torch.where(is_eos, pos, torch.full_like(pos, -1)).cummax(dim=1).values
    return pos - last_eos


def _ng6_find(keys: torch.Tensor, q: torch.Tensor):
    if keys.numel() == 0:
        z = torch.zeros_like(q, dtype=torch.long)
        return z, torch.zeros_like(q, dtype=torch.bool)
    i = torch.searchsorted(keys, q)
    ic = i.clamp_max(keys.numel() - 1)
    return ic, (i < keys.numel()) & (keys[ic] == q)


def ng_feats_v6(
    tabs: dict[str, torch.Tensor],
    orders: list[int],
    ids: torch.Tensor,
    y: torch.Tensor | None = None,
    eos_id: int = 1,
):
    dlen = doc_pos_len_v6(ids, eos_id=eos_id)
    fs, Bs, Ss, Ms, As, hs = [], [], [], [], [], []
    for o in orders:
        h = ng_hash_v6(ids, o)
        ic, f = _ng6_find(tabs[f"ng_ck{o}"], h)
        f = f & (dlen >= o)
        B = torch.where(f, tabs[f"ng_cb{o}"][ic], 0).float()
        S = torch.where(f, tabs[f"ng_cs{o}"][ic], 0).float()
        M = torch.where(f, tabs[f"ng_cm{o}"][ic], 0).float()
        f = f & (S > 0)
        Bc = B.clamp_min(1.0)
        Sc = torch.minimum(S, Bc)
        Mc = torch.minimum(M, Sc)
        fs.append(f)
        Bs.append(Bc)
        Ss.append(Sc)
        Ms.append(Mc)
        hs.append(h)
        if y is not None:
            ip, fp = _ng6_find(tabs[f"ng_pk{o}"], h | y.long())
            As.append(torch.where(f & fp & (y != eos_id), tabs[f"ng_pa{o}"][ip], 0).float())
    out = (
        torch.stack(fs, dim=-1),
        torch.stack(Bs, dim=-1),
        torch.stack(Ss, dim=-1),
        torch.stack(Ms, dim=-1),
        torch.stack(As, dim=-1) if y is not None else None,
    )
    return out, hs


class PicaroV6JointConfig(PicaroV5Config):
    model_type = "picaro_v6_joint"

    def __init__(
        self,
        ngram_cmin: int = 3,
        ngram_cmax: int = 7,
        ngram_sizes: dict | None = None,
        ngram_gate_hidden: int = 64,
        ngram_net_w: float = 0.5,
        use_utf8_dfa: bool = False,
        dfa_num_states: int = 12,
        dfa_unknown_idx: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ngram_cmin = int(ngram_cmin)
        self.ngram_cmax = int(ngram_cmax)
        self.ngram_sizes = dict(ngram_sizes or {})
        self.ngram_gate_hidden = int(ngram_gate_hidden)
        self.ngram_net_w = float(ngram_net_w)
        self.use_utf8_dfa = bool(use_utf8_dfa)
        self.dfa_num_states = int(dfa_num_states)
        self.dfa_unknown_idx = int(dfa_unknown_idx)
        self.route_mix_mode = str(kwargs.pop("route_mix_mode", ""))


class PicaroV6JointForCausalLM(PicaroV5ForCausalLM):
    config_class = PicaroV6JointConfig

    def __init__(self, config: PicaroV6JointConfig):
        super().__init__(config)
        c = config
        self.ng_orders = list(range(c.ngram_cmin, c.ngram_cmax + 1))
        k = len(self.ng_orders)
        # Features: log1p(dlen) + 4 per order (f, log1p(B), S/B, M/B)
        self.ng_g1 = nn.Linear(1 + 4 * k, c.ngram_gate_hidden)
        self.ng_g2 = nn.Linear(c.ngram_gate_hidden, 1 + k)
        self.ng_gh = nn.Linear(c.hidden_size + 11, 1 + k, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.ng_gh.weight)
            nn.init.zeros_(self.ng_g2.weight)
            self.ng_g2.bias.fill_(-2.0)
            self.ng_g2.bias[0] = 2.0
        for o in self.ng_orders:
            if str(o) not in c.ngram_sizes:
                continue
            n_ctx, n_par = c.ngram_sizes[str(o)]
            self.register_buffer(f"ng_ck{o}", torch.zeros(n_ctx, dtype=torch.int64))
            self.register_buffer(f"ng_cb{o}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_cs{o}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_cm{o}", torch.zeros(n_ctx, dtype=torch.int32))
            self.register_buffer(f"ng_pk{o}", torch.zeros(n_par, dtype=torch.int64))
            self.register_buffer(f"ng_pa{o}", torch.zeros(n_par, dtype=torch.int32))
        if c.use_utf8_dfa:
            self.register_buffer("dfa_next", torch.zeros((c.dfa_num_states, c.vocab_size), dtype=torch.int16))
            self.register_buffer("dfa_allowed", torch.ones((c.dfa_num_states, c.vocab_size), dtype=torch.bool))

    def ng_gate(self, f, B, S, M, dlen, x_final, mix_probs):
        lpos = torch.log1p(dlen.float()).unsqueeze(-1)
        ff = f.float()
        x = torch.cat([lpos, ff, ff * torch.log1p(B), ff * (S / B), ff * (M / B)], dim=-1)
        lg = self.ng_g2(F.gelu(self.ng_g1(x.to(self.ng_g1.weight.dtype)))).float()
        hs = torch.cat([rms_norm(x_final.float()), mix_probs.float()], dim=-1)
        lg = lg + self.ng_gh(hs.to(self.ng_gh.weight.dtype)).float()
        mk = torch.cat([torch.ones_like(f[..., :1]), f], dim=-1)
        return lg.masked_fill(~mk, float("-inf")).softmax(dim=-1)

    def _base_dist_full_v6(self, input_ids: torch.Tensor):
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

    def _apply_utf8_dfa_mask(self, lp: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        dev = ids.device
        x = ids.long()
        nxt = self.dfa_next.long()
        u0 = int(self.config.dfa_unknown_idx)
        su0 = torch.full((b, t), u0, dtype=torch.long, device=dev)
        if t >= 3:
            xm2 = torch.cat([torch.zeros((b, 2), dtype=torch.long, device=dev), x[:, :-2]], dim=1)
            xm1 = torch.cat([torch.zeros((b, 1), dtype=torch.long, device=dev), x[:, :-1]], dim=1)
            s2 = nxt[nxt[su0, xm2], xm1]
            s2[:, 0] = u0
            s2[:, 1] = nxt[u0, x[:, 0]]
            st = nxt[s2, x]
        elif t == 2:
            st0 = nxt[u0, x[:, 0]]
            st = torch.stack([st0, nxt[st0, x[:, 1]]], dim=1)
        else:
            st = nxt[u0, x]
        return lp.float().masked_fill(~self.dfa_allowed[st], -1e9).log_softmax(dim=-1)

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
        ng_M: torch.Tensor | None = None,
        ng_A: torch.Tensor | None = None,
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

        def _reduce(v: torch.Tensor) -> torch.Tensor:
            if row_weights is None:
                return v.mean()
            rw = row_weights.float()
            if global_rw_norm:
                return (v.mean(dim=-1) * rw).mean()
            return (v.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)

        if ng_f is not None:
            dlen = doc_pos_len_v6(ids, eos_id=self.config.eos_token_id)
            w = self.ng_gate(ng_f, ng_B, ng_S, ng_M, dlen, x_final, mix_probs)
            coef = w[..., 0] + (w[..., 1:] * (1.0 - ng_S / ng_B)).sum(dim=-1)
            qs = (w[..., 1:] * (ng_A / ng_B)).sum(dim=-1)
            mix_nll = -torch.logaddexp(-tok_nll + coef.clamp_min(1e-30).log(), qs.clamp_min(1e-30).log())
            a = float(self.config.ngram_net_w)
            main_loss = (1.0 - a) * _reduce(mix_nll) + a * _reduce(tok_nll)
            nll_out = torch.stack([mix_nll, tok_nll], dim=0).detach()
        else:
            main_loss = _reduce(tok_nll)
            nll_out = tok_nll.detach()

        loss = main_loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * (z_loss_sum / float(n_pos))
        return loss, nll_out, bal_loads

    def _ng_tabs(self) -> dict[str, torch.Tensor]:
        return {n: b for n, b in self.named_buffers() if n.startswith("ng_")}

    def _forward_single_route(self, input_ids: torch.Tensor) -> torch.Tensor:
        lp, x_final, mix_probs = self._base_dist_full_v6(input_ids)
        lp = lp.float()
        tabs = self._ng_tabs()
        if tabs:
            dlen = doc_pos_len_v6(input_ids, eos_id=self.config.eos_token_id)
            (f, B, S, M, _), hs = ng_feats_v6(tabs, self.ng_orders, input_ids, None, eos_id=self.config.eos_token_id)
            w = self.ng_gate(f, B, S, M, dlen, x_final, mix_probs)
            b, t, V = lp.shape
            p = lp.exp()
            coef = w[..., 0] + (w[..., 1:] * (1.0 - S / B)).sum(dim=-1)
            out = p * coef.unsqueeze(-1)
            flat = out.view(b * t, V)
            for i, o in enumerate(self.ng_orders):
                pk, pa = tabs[f"ng_pk{o}"], tabs[f"ng_pa{o}"]
                if pk.numel() == 0:
                    continue
                h, fi = hs[i], f[..., i]
                lo = torch.searchsorted(pk, h)
                hi = torch.searchsorted(pk, h | _NG6_LOW, right=True)
                n = torch.where(fi, hi - lo, 0).flatten()
                tot = int(n.sum())
                if tot == 0:
                    continue
                rows = torch.repeat_interleave(torch.arange(b * t, device=input_ids.device), n)
                start = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                idx = lo.flatten()[rows] + (torch.arange(tot, device=input_ids.device) - start)
                tok = pk[idx] & _NG6_LOW
                val = pa[idx].float() * (w[..., 1 + i] / B[..., i]).flatten()[rows]
                flat.index_put_((rows, tok), val, accumulate=True)
            lp = out.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        return lp

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        rmode = getattr(self.config, "route_mix_mode", "")
        if rmode == "top6_swap7_top7" and not self.training:
            # Exact single-network MoE route probability mixture (crediting #305/#307):
            # 0.50 * top-6 + 0.25 * swap(6th->7th) + 0.25 * top-7
            p_acc = None
            try:
                for ov, weight in (("", 0.50), ("swap_last", 0.25), ("plus1", 0.25)):
                    for blk in self.layers:
                        blk._route_override = ov
                    p_r = self._forward_single_route(input_ids).exp()
                    p_acc = (weight * p_r) if p_acc is None else (p_acc + weight * p_r)
            finally:
                for blk in self.layers:
                    blk._route_override = ""
            lp = p_acc.clamp_min(1e-30).log()
            lp = lp - lp.logsumexp(dim=-1, keepdim=True)
        else:
            lp = self._forward_single_route(input_ids)

        if self.config.use_utf8_dfa:
            lp = self._apply_utf8_dfa_mask(lp, input_ids)

        loss = None
        if labels is not None:
            loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=lp)


PicaroV6JointConfig.register_for_auto_class()
PicaroV6JointForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_v6_config(
    morph_vocab_size: int = 21000,
    morph_nnz: int = 285000,
    use_clean_clb: bool = True,
    clb_streams: int = 2,
    ngram_cmin: int = 3,
    ngram_cmax: int = 7,
    ngram_net_w: float = 0.5,
) -> PicaroV6JointConfig:
    return PicaroV6JointConfig(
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
        use_clean_clb=use_clean_clb,
        clb_streams=clb_streams,
        ngram_cmin=ngram_cmin,
        ngram_cmax=ngram_cmax,
        ngram_net_w=ngram_net_w,
    )

