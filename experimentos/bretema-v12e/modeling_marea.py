# Brétema · Prueba de selección gradual. FranciscoAndreo #325, Apache-2.0.
# Iberia Marea, 2026. Adaptación de Neorichi e Iznardo, Apache-2.0. Véase NOTICE.
"""Iberia Marea. Causal language model with a jointly trained concordance.

The Minigolfo training preset uses 18 layers, width 512, GQA with 6/2
query/key-value heads and 128 experts of width 160 with top-6 dispatch.
Use the checkpoint config for the dimensions of a particular run.

During training the mixture head receives counts from earlier data.
During inference it reads an immutable index built from the rows of that
checkpoint. Only a previous observation may inform the current prediction.
A tensor of cumulative lengths enables segmented CUDA attention in training.
Evaluation uses explicit FP32 attention and fixed tiles for the experts.

See NOTICE for the original model and subsequent changes."""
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


class IberiaMareaConfig(PretrainedConfig):
    model_type = "iberia_marea"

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
        paired_residual: bool = False,
        marea: bool = False,
        memory_groups: int = 0,
        memory_values: int = 0,
        memory_rows: int = 0,
        neural_aux: float = 0.1,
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
        self.paired_residual = bool(paired_residual)
        self.marea = marea
        self.memory_groups = int(memory_groups)
        self.memory_values = int(memory_values)
        self.memory_rows = int(memory_rows)
        self.neural_aux = float(neural_aux)
        if not (0 <= self.memory_rows <= 500_000 and 0 <= self.memory_groups <= self.memory_values <= 500_000_000):
            raise ValueError("Invalid concordance dimensions")
        if not 0 <= self.neural_aux <= 1:
            raise ValueError("Invalid neural loss coefficient")
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


ORDERS = (3, 4, 5, 6, 8, 12)
MEM_CAP = 128


def _past(x: torch.Tensor, offset: int) -> torch.Tensor:
    return F.pad(x, (offset, 0), value=0)[:, : x.size(1)]


@torch.no_grad()
def lookup_memory(ids, keys, ends, values):
    """Same suffix signature and vote order as marea.cpp. No label enters the search.

    The three-token key and extensions to four and five are exact. Longer
    contexts share compact tags. Absent or truncated histories never match.
    """
    x = [_past(ids.long(), k) for k in range(12)]
    key = (x[0] << 28) | (x[1] << 14) | x[2]
    valid = (x[0] > 1) & (x[1] > 1) & (x[2] > 1)
    if not keys.numel():
        z = ids.new_zeros((*ids.shape, len(ORDERS)))
        return z, z, torch.zeros_like(ids), ids[..., None] * 0, (z[..., None] != 0)
    ix = torch.searchsorted(keys, key).clamp_max(keys.numel()-1)
    stop = ends[ix].long()
    start = torch.where(ix == 0, 0, ends[(ix - 1).clamp_min(0)].long())
    valid = valid & (keys[ix] == key)
    offs = stop[..., None] - 1 - torch.arange(MEM_CAP, device=ids.device)
    match = valid[..., None] & (offs >= start[..., None])
    rec = values[offs.clamp_min(0)]
    votes = rec & 16383
    tags = (x[3], x[4], 1 + x[5] % 511, 1 + (x[6]*257 + x[7]) % 127,
            1 + (((x[8]*263 + x[9])*263 + x[10])*263 + x[11]) % 63)
    tests = [match]
    prev = 3
    for level, tag, shift, mask in zip(ORDERS[1:], tags, (50,36,27,20,14), (16383,16383,511,127,63)):
        for i in range(prev, level):
            match = match & (x[i] > 1)[..., None]
        match = match & (((rec >> shift) & mask) == tag[..., None])
        tests.append(match)
        prev = level
    mask = torch.stack(tests, dim=-2)
    n = mask.sum(-1)
    latest = votes.gather(-1, mask.to(torch.int32).argmax(-1))
    support = (mask & (votes.unsqueeze(-2) == latest[..., None])).sum(-1)
    best_idx = ((n > 0).sum(-1, keepdim=True) - 1).clamp_min(0)
    best = torch.where(n[..., 0] > 0, latest.gather(-1, best_idx).squeeze(-1), 0)
    return n, support, best, votes, mask


def previous_observations(ids, hits, counts, obs_lp):
    """Score only the *previous* prediction once its continuation is observed."""
    hit_fraction = hits.float() / counts.float().clamp_min(1.)
    # Relative evidence is bounded even when the generator was very surprised.
    evidence = torch.log1p(hit_fraction * (-obs_lp.detach().float().clamp(-12., 0.)).exp()[..., None]) / 6.
    hist = torch.cat((hit_fraction, evidence), -1)
    return F.pad(hist[:, :-1], (0, 0, 1, 0)) * (ids > 1)[..., None]


class Concordance(nn.Module):
    """Context-dependent interpolation between the neural output and six histograms."""
    def __init__(self, cfg):
        super().__init__()
        keep = bool(cfg.memory_groups)
        self.register_buffer("keys", torch.empty(cfg.memory_groups, dtype=torch.int64), persistent=keep)
        self.register_buffer("ends", torch.empty(cfg.memory_groups, dtype=torch.int32), persistent=keep)
        self.register_buffer("values", torch.empty(cfg.memory_values, dtype=torch.int64), persistent=keep)
        self.state = nn.Linear(cfg.hidden_size, 32, bias=False)
        self.gate = nn.Linear(32 + 11 + 6*len(ORDERS) + 2, 64)
        self.out = nn.Linear(64, len(ORDERS)+1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.fill_(-4.5)
            self.out.bias[0] = 0.

    def forward(self, ids, h, branches, n, support, hist, proposal_lp):
        n = n.float()
        available = n > 0
        conf = support.float() / n.clamp_min(1.)
        lp = proposal_lp.detach().float().clamp(-16., 0.)[..., None]
        feats = torch.cat((
            F.silu(self.state(h)).float(), branches.detach().float(),
            available.float(), torch.log1p(n) / 5., (n == 1).float(), conf, hist, lp / 8., lp.exp()
        ), dim=-1)
        scores = self.out(F.silu(self.gate(feats))).float()
        mask = F.pad(available, (1, 0), value=True)
        return scores.masked_fill(~mask, -1.0e9).log_softmax(-1)


def proposal_and_observation(l1, z1, l2, z2, pi, proposed, observed):
    """Compute generator evidence at two token IDs without materializing another softmax."""
    with torch.no_grad():
        choices = torch.stack((proposed, observed), -1)
        a = l1.gather(-1, choices) - z1[..., None]
        b = l2.gather(-1, choices) - z2[..., None]
        lpi = pi.float().clamp_min(1e-30).log()
        return torch.logaddexp(lpi[..., :1] + a, lpi[..., 1:] + b)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def blank_vector(x, strength):
    """Drop the entire lexical lookup independently at each token."""
    if strength is None:
        return x
    keep = 1. - strength * .10
    choose = torch.rand((*x.shape[:-1], 1), device=x.device) < keep
    return x * (choose.to(x.dtype) / keep)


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
        regularization: torch.Tensor | None = None,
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
            parts.append(blank_vector(e, regularization))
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


class ResidualPair(nn.Module):
    """Two token-local residuals. One small projection controls both sublayers.

    The auxiliary residual starts with a copy of the input. Its feed-forward
    write starts at one quarter of the *difference* between routed and shared
    experts. The primary residual starts at the usual sum. The two rotations
    preserve the joint norm before adding the new information.

    Inspired by the two residual streams of ArthurOstapenko's Picaro V5
    (#280). The difference channel, single fused projection per block and
    identity initialization of the main path are specific to this model.
    """
    def __init__(self, width: int):
        super().__init__()
        self.scale = width ** -.5
        self.control = nn.Linear(width, 10)
        self.reset_controls()

    def reset_controls(self):
        nn.init.zeros_(self.control.weight)
        nn.init.zeros_(self.control.bias)

    def forward(self, main, side):
        # The controller at entry to the block sees only the current token.
        state = rms_norm(main + side) * self.scale
        return self.control(state).float().tanh().split(1, dim=-1)

    @staticmethod
    def read(main, side, strength):
        return main + (.25 * strength).to(main.dtype) * (side - main)

    @staticmethod
    def rotate(main, side, angle):
        # Represent a planar rotation by the tangent of half the angle.
        z = .75 * angle
        inv = (1. + z.square()).reciprocal()
        a = (2. * inv - 1.).to(main.dtype)
        b = (2. * z * inv).to(main.dtype)
        return a * main - b * side, b * main + a * side

    @staticmethod
    def attention(main, side, out, coeff):
        a, b = ResidualPair.rotate(main, side, coeff[1])
        a = a + (1. + .25 * coeff[2]).to(a.dtype) * out
        b = b + (.25 * coeff[3]).to(b.dtype) * out
        return a, b

    @staticmethod
    def experts(main, side, routed, shared, coeff):
        a, b = ResidualPair.rotate(main, side, coeff[5])
        a = a + (1. + .25 * coeff[6]).to(a.dtype) * shared
        a = a + (1. + .25 * coeff[7]).to(a.dtype) * routed
        b = b + (.25 + .25 * coeff[8]).to(b.dtype) * routed
        b = b + (-.25 + .25 * coeff[9]).to(b.dtype) * shared
        return a, b


class Gen27W7Block(nn.Module):
    def __init__(self, c: IberiaMareaConfig, layer_idx: int):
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
        self.pair = ResidualPair(d) if c.paired_residual else None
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
        elif attn_mask is not None and attn_mask.ndim == 1:
            # Training only. Segments are contiguous in the original row order.
            # The int32 vector is padded with repeats of the terminal offset.
            from torch.nn.attention.varlen import varlen_attn
            packed = [
                vq.transpose(1, 2).reshape(-1, self.heads, self.head_dim).to(torch.bfloat16)
                for vq in (q, k_full, v_full)
            ]
            a = varlen_attn(*packed, attn_mask, attn_mask, t, t, window_size=(-1, 0))
            a = a.view(b, t, self.heads, self.head_dim).transpose(1, 2)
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

    def _eval_tiles(self, x, flat_idx, load):
        """Iberia C FP32 dispatch, generalized to arbitrary top-k and spline experts.

        A fixed 64-row product per tile bounds memory without changing which
        matmul shape handles a token when the future or batch changes.
        """
        tile = 64
        n = flat_idx.numel()
        order = flat_idx.argsort(stable=True)
        capacity = (n + tile - 1) // tile + self.moe_experts - 1
        ends = ((load + tile - 1) // tile).cumsum(0)
        owner = torch.searchsorted(ends, torch.arange(capacity, device=x.device), right=True)
        owner = owner.clamp_max(self.moe_experts - 1)
        pos = torch.arange(n, device=x.device)
        counts = load.cumsum(0)
        group = torch.searchsorted(counts, pos, right=True)
        start = F.pad(ends[:-1] * tile - counts[:-1], (1, 0))
        slot = pos + start[group]
        rows = x.new_zeros(capacity*tile, x.size(1)).index_copy_(0, slot, x.index_select(0, order // (n // x.size(0))))
        mid = torch.bmm(rows.view(capacity, tile, -1), self.w_up[owner].mT)
        mid = apply_spline_kan7(mid, self.moe_spline_coeff)
        out = torch.bmm(mid, self.w_down[owner].mT).flatten(0, 1).index_select(0, slot)
        return torch.empty_like(out).index_copy_(0, order, out)

    def _route_moe(
        self,
        z: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        use_grouped_mm: bool,
        regularization: torch.Tensor | None = None,
        route: int = 0,
    ):
        x = z.flatten(0, 1)  # [N, D]
        n_tok = x.size(0)
        k = (8,8,9,7,10,12,12)[route]

        # True FP32 router (never downgraded to BF16 under autocast)
        if x.is_cuda:
            with torch.autocast("cuda", enabled=False):
                scores = F.linear(x.float(), self.router.weight.float())
        else:
            scores = F.linear(x.float(), self.router.weight.float())

        sel_scores = scores + self.router_bias.float()
        top_idx = route_indices(sel_scores, self.moe_topk, route)  # [N, K]
        raw_top = scores.gather(-1, top_idx)
        raw_sig = raw_top.sigmoid()
        if route in (5,6):
            order = sel_scores.gather(-1,top_idx)
            middle = .5*(order[:,7:8]+order[:,8:9])
            scale = (order[:,5:6]-order[:,9:10]).clamp_min(1.e-6)
            strength = 4. if route==5 else 8.
            raw_sig = raw_sig * torch.sigmoid((order-middle)*strength/scale)
        if regularization is not None and k > 1:
            # At most one contribution is removed. Dispatch, FLOPs and the
            # load-balancing loss still count all k selected experts.
            slot = torch.randint(k, (n_tok, 1), device=x.device)
            remove = torch.rand((n_tok, 1), device=x.device) < regularization * .12
            raw_sig = raw_sig.masked_fill(remove & (slot == torch.arange(k, device=x.device)), 0.)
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
                y_sel = self._eval_tiles(x, flat_idx, load_i32)
                out = (y_sel.view(n_tok, k, self.d) * top_w.unsqueeze(-1)).sum(dim=1)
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
        regularization: torch.Tensor | None = None,
        side: torch.Tensor | None = None,
        route: int = 0,
    ):
        x = x + self.mix.to(x.dtype) * start
        if self.pair is not None:
            ctrl = self.pair(x, side)
            z = rms_norm(self.pair.read(x, side, ctrl[0]))
        else:
            z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, ve_vec, attn_mask)
        a_out = apply_dyn_dropout(a_out, resid_drop, self.training)
        if self.pair is not None:
            x, side = self.pair.attention(x, side, a_out, ctrl)
            zn = rms_norm(self.pair.read(x, side, ctrl[4]))
        else:
            x = x + a_out
            zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
        rt_out, bal, bal_load = self._route_moe(zn, route=route, tok_bal_w=tok_bal_w, use_grouped_mm=use_grouped_mm,
                                               regularization=regularization)
        rt_out = apply_dyn_dropout(rt_out, routed_drop, self.training)
        if self.pair is not None:
            x, side = self.pair.experts(x, side, rt_out, sh_out, ctrl)
            return x, v0_out, bal, bal_load, side
        return x + sh_out + rt_out, v0_out, bal, bal_load, None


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


class IberiaMareaForCausalLM(PreTrainedModel):
    config_class = IberiaMareaConfig
    _supports_sdpa = True

    def __init__(self, config: IberiaMareaConfig):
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
        self.side_readout = nn.Parameter(torch.zeros(())) if c.paired_residual else None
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
        # Preserve the initialization stream of the neural control.
        self.memory = Concordance(c) if c.marea else None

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
        if self.side_readout is not None:
            nn.init.zeros_(self.side_readout)
        for layer in self.layers:
            if layer.pair is not None:
                layer.pair.reset_controls()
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
        cu_segments: torch.Tensor | None = None,
        regularization: torch.Tensor | None = None,
        route: int = 0,
    ):
        c = self.config
        if regularization is not None and not self.training:
            raise ValueError("Regularization is for training only")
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
        lex_parts = [apply_dyn_dropout(blank_vector(rms_norm(tbl(ix)), regularization), lex_drop, self.training)
                     for tbl, ix in zip(self.lex_embs, all_idxs)]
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
        if cu_segments is not None:
            if not self.training or not c.intra_doc_mask or cu_segments.ndim != 1:
                raise ValueError("Invalid training segments")
            attn_mask = cu_segments
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        # Precompute symmetric VE vectors if enabled
        ve_vecs = [ve(ids) for ve in self.value_emb_tables] if self.value_emb_tables is not None else None

        h = x
        side = x if c.paired_residual else None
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

            h, v0, bl, b_load, side = layer(
                h, start, cos, sin, v0, ve_in, attn_mask, doc, tok_bal_w, resid_drop, routed_drop, use_grouped_mm,
                regularization, side, route=route
            )
            balance = balance + bl
            bal_loads.append(b_load)

            if idx_l in self.engram_layer_map:
                h = self.engrams[self.engram_layer_map[idx_l]](h, ids, cid, doc, eos, drop_p=engram_drop,
                                                             regularization=regularization)
            if idx_l < half_l:
                enc_skips.append(h)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h
            if idx_l == c.backout_layer:
                backout_h = h

        if self.side_readout is not None:
            h = h + (.5 * self.side_readout.tanh()).to(h.dtype) * side
        if c.engram_post:
            h = self.engrams[-1](h, ids, cid, doc, eos, drop_p=engram_drop, regularization=regularization)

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
        memory_stats: torch.Tensor | None = None,
        cu_segments: torch.Tensor | None = None,
        regularization: torch.Tensor | None = None,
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
            cu_segments=cu_segments,
            regularization=regularization,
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

        if self.memory is not None:
            if memory_stats is None:
                # Reference path for an exported checkpoint, used by parity tests.
                mem = self.memory
                if not mem.keys.numel():
                    raise ValueError("Provide prefix statistics for training or load the checkpoint index")
                n, support, proposed, votes, mask = lookup_memory(ids, mem.keys, mem.ends, mem.values)
                hits = (mask & (votes[..., None, :] == y[..., None, None])).sum(-1)
                observed = F.pad(ids[:, 1:], (0, 1))
                observed_hits = (mask & (votes[..., None, :] == observed[..., None, None])).sum(-1)
            else:
                n, support, hits = memory_stats[..., :18].split(6, dim=-1)
                proposed = memory_stats[..., 18].long() + 256 * memory_stats[..., 19].long()
                # These counts refer to the unmodified corpus. They affect the
                # gate only AFTER the corresponding token has entered ids.
                observed_hits = hits
                observed = F.pad(ids[:, 1:], (0, 1))
            proposed_flat = proposed.reshape(n_pos)
            obs_flat = observed.reshape(n_pos)
        proposals = []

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
            if self.memory is not None:
                proposals.append(proposal_and_observation(
                    l1, lz1, l2, lz2, pi_flat[s0:s1], proposed_flat[s0:s1], obs_flat[s0:s1]
                ))
            z_loss_sum = z_loss_sum + lz1.square().sum()

        tok_nll = torch.cat(nll_chunks, dim=0).view(b, t)
        optimizing = tok_nll
        if self.memory is not None:
            proposal_lp, obs_lp = torch.cat(proposals).view(b, t, 2).unbind(-1)
            hist = previous_observations(ids, observed_hits, n, obs_lp)
            log_w = self.memory(ids, x_final, mix_probs, n, support, hist, proposal_lp)
            p_mem_y = (log_w[..., 1:].exp() * (hits.float() / n.float().clamp_min(1.))).sum(-1)
            neural_nll = tok_nll
            tok_nll = -torch.logaddexp(log_w[..., 0] - neural_nll, p_mem_y.clamp_min(1e-30).log())
            optimizing = tok_nll.lerp(neural_nll, self.config.neural_aux)
        if regularization is not None:
            # Confidence of the *joint* predictor. This reweights the loss,
            # never the forward probabilities. Preserve total weight per row.
            uncertainty = (-torch.expm1(-tok_nll.detach())).clamp(1e-6, 1.)
            weight = .35 + uncertainty.pow(regularization * .25)
            optimizing = optimizing * (weight / weight.mean(-1, keepdim=True))
        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (optimizing.mean(dim=-1) * rw).mean()
            else:
                main_loss = (optimizing.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = optimizing.mean()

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

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, neural_only=False, **_):
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("Input exceeds the configured context window")
        # Deterministic FP32 eval dispatch (use_grouped_mm=False ensures <1e-6 batch & future invariance!)
        out_pkg = self.distributions(input_ids, aux=False, use_grouped_mm=False)
        x_final, w_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        t = input_ids.size(1)

        l1, z1, l2, z2 = self._compute_gen_logprobs_chunk(x_final, w_lm, mos_h, w_mos, mos_pi)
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

        if self.memory is not None and not neural_only:
            mem = self.memory
            if not mem.keys.numel():
                raise ValueError("The training export needs its prefix index. Run package.py first.")
            n, support, proposed, votes, mask = lookup_memory(input_ids, mem.keys, mem.ends, mem.values)
            obs = F.pad(input_ids[:, 1:], (0, 1))
            observed_hits = (mask & (votes[..., None, :] == obs[..., None, None])).sum(-1)
            proposal_lp, obs_lp = proposal_and_observation(
                l1, z1, l2, z2, mos_pi, proposed, obs
            ).unbind(-1)
            hist = previous_observations(input_ids, observed_hits, n, obs_lp)
            w = mem(input_ids, x_final, mix_probs, n, support, hist, proposal_lp).exp()
            probs = probs * w[..., :1]
            weight = w[..., 1:] / n.float().clamp_min(1.)
            mass = (mask * weight[..., None]).sum(-2)
            probs.scatter_add_(-1, votes, mass)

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


IberiaMareaConfig.register_for_auto_class()
IberiaMareaForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_w7_config(name: str, morph_vocab_size: int = 21000, morph_nnz: int = 285000) -> IberiaMareaConfig:
    name = name.lower()
    if name == "alberti_v4_a":
        # Arm A (Neon High): 1.60 epochs (800M tok, B=80, 10k steps), 18L d=512 Q384/KV128,
        # MoE-64 x 320 top-3 + shared=512 gated, NO Value Embeddings (~59.3M act / ~708M tot)
        return IberiaMareaConfig(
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
        return IberiaMareaConfig(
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
        return IberiaMareaConfig(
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

"""Causal scores for a frozen concordance and a ByteLevel word graph."""
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def word_keys(x, ids, inner):
    h = ids[x]
    k = h.clone()
    ok = h.ne(0) & inner[x]
    for i in range(1, 4):
        prev = F.pad(x, (i, 0), value=0)[:, :x.size(1)]
        ok = ok & ids[prev].ne(0)
        if i <= 2:
            k = k | ((ids[prev] * ok.long()) << (14 * i))
        else:
            k = k | (ok.long() << 42)
        ok = ok & inner[prev]
    return k


def attested(x, lex, limit):
    """Fixed-cap sparse representation of word edges. Token zero denotes a stop."""
    keys, ends = lex["lex_keys"], lex["lex_ends"]
    k = word_keys(x, lex["lex_id"], lex["lex_inner"])
    ix = torch.searchsorted(keys, k).clamp_max(keys.numel()-1)
    right = ends[ix].long()
    left = torch.where(ix == 0, 0, ends[(ix-1).clamp_min(0)].long())
    offsets = left[..., None] + torch.arange(limit, device=x.device)
    valid = (keys[ix] == k)[..., None] & (offsets < right[..., None])
    take = torch.where(valid, offsets, 0)
    symbols = lex["lex_values"][take].long()
    counts = lex["lex_counts"][take].float() * valid.float()
    return symbols, counts


def forbidden(x, lex):
    packed = lex["forbid"][x]
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((packed[..., None] >> shifts) & 1).reshape(*x.shape, -1).bool()


def spelling(x, lex, cap=256, floor=1., exponent=0.):
    """Additive bonuses up to a row-wise constant. No target is consulted."""
    ids, counts = attested(x, lex, cap)
    bonus = (counts >= floor).float()
    if exponent:
        bonus = bonus * ((counts.log1p()/4.).clamp_max(1.) ** exponent)
    stop = torch.where(ids[..., 0] == 0, bonus[..., 0], 0.)
    dense = -stop[..., None] * lex["lex_inner"].float()
    dense.scatter_add_(-1, ids, torch.where(ids > 0, bonus, 0.))
    return dense


def past_weights(x, evidence, prior, power):
    """The posterior at t depends only on observed losses up to t-1.

    A row starts fresh. EOS also starts a fresh segment. Centering against
    the first code cancels terms common to all candidates in the softmax.
    """
    centered = evidence - evidence[..., :1]
    past = F.pad(centered[:, :-1].double().cumsum(1), (0, 0, 1, 0))
    pos = torch.arange(x.size(1), device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    past = past - past.gather(1, starts[..., None].expand_as(past))
    return (power * past + past.new_tensor(prior).log()).softmax(-1).float()


def seen_tokens(x, base):
    """Binary occurrence, counting only j after the separator and j <= t."""
    t = x.size(1)
    pos = torch.arange(t, device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    visible = (pos[None,None,:] <= pos[:,None]) & (pos[None,None,:] > starts[...,None])
    result = torch.zeros_like(base)
    return result.scatter_add_(-1, x[:,None].expand(-1,t,-1), visible.float()).clamp_max_(1.)


def domain_table(hist):
    """Eight fixed training histograms plus one neutral column."""
    total = hist.float().sum(0) + 1.
    general = total / total.sum()
    smooth = hist.float() + 10000. * general
    ratio = (smooth / smooth.sum(-1, keepdim=True)).log() - general.log()
    return torch.cat([torch.zeros_like(ratio[:1]), ratio.clamp(-4., 4.)], 0).T.contiguous()


def read_text(x, parts, lex, profile):
    """One finite mixture. The candidate scores are normalized over the vocabulary.

    Code is evaluated in two passes so the full product of candidate axes
    never needs to be stored for every token and vocabulary entry at once.
    """
    # (memory scale, direct copy, indirect copy, word bonus, prior)
    bank = [
        (1.0, 1.0, 1.0, 0.5, 0.3),
        (0.5, 1.0, 1.0, 0.5, 0.2),
        (0.5, 0.5, 1.0, 0.5, 0.15),
        (0.5, 1.0, 0.5, 0.5, 0.1),
        (1.0, 1.0, 1.0, 0.0, 0.05),
        (1.0, 1.0, 1.0, 1.0, 0.05),
        (0.25, 1.0, 1.0, 0.5, 0.1),
        (0.5, 0.5, 0.5, 0.5, 0.05),
    ]
    if profile != "low_r0.4":
        raise ValueError("Unsupported text profile")
    temperatures = [(0.9, 0.1), (0.95, 0.2), (1.0, 0.4), (1.05, 0.2), (1.1, 0.1)]
    domain_prior = [.5] + [.5/8]*8
    seen_prior = [.65, .35]
    rate = 0.4
    domain = domain_table(lex["hist"]) * .075
    tilt = domain.exp()
    # We model continuation inside a text. Keep a finite probability on
    # separators and invalid byte boundaries, even when they are unlikely.
    boundary = forbidden(x, lex).float().mul_(-5.545177444479562)
    boundary[..., :2] = -5.545177444479562
    bonus = spelling(x, lex)
    base, direct, following, memory = parts
    seen = seen_tokens(x, base)
    delta = 0.16183424272828312  # exp(.15) - 1
    # Observations are collected only to score past codes. past_weights
    # drops the last column and delays these quantities by one position.
    observed = F.pad(x[:, 1:], (0, 1))
    seen_y = seen.gather(-1, observed[..., None])
    tilt_y = domain[observed]

    def logits(m, d, c, strength):
        p = base.add(memory, alpha=m).add_(direct, alpha=d).add_(following, alpha=c)
        return p.clamp_min_(1.e-30).log_().add_(boundary).add_(bonus, alpha=strength)

    prior = []
    likelihood = []
    normalizers = []
    for m, d, c, strength, weight in bank:
        z = logits(m, d, c, strength)
        for inverse, prior_t in temperatures:
            pp = (z * inverse).softmax(-1)
            norm = pp @ tilt
            updated = norm + delta * ((pp * seen) @ tilt)
            normalizers.append((norm, updated))
            raw = pp.gather(-1, observed[..., None]).clamp_min(1.e-35).log() + tilt_y
            likelihood.extend([raw - norm.log(), raw + .15*seen_y - updated.log()])
            prior.extend([weight * prior_t * a * b for a in seen_prior for b in domain_prior])
    weights = past_weights(x, torch.cat(likelihood, -1), prior, rate)
    result = torch.zeros_like(base)
    i = 0
    shift = 1. + delta * seen
    for m, d, c, strength, _ in bank:
        z = logits(m, d, c, strength)
        for inverse, _ in temperatures:
            pp = (z * inverse).softmax(-1)
            norm, updated = normalizers[i]
            w0, w1 = weights[..., 18*i:18*(i+1)].split(9, -1)
            correction = (w0 / norm) @ tilt.T
            correction.addcmul_(shift, (w1 / updated) @ tilt.T)
            result.addcmul_(pp, correction)
            i += 1
    result.clamp_min_(1.e-35).log_()
    return result - result.logsumexp(-1, keepdim=True)


def past_window(x, value, width):
    """Sum value[i] for i < t, within the row, the document and the window."""
    pos = torch.arange(x.size(1), device=x.device)
    starts = torch.where(x <= 1, pos, 0).cummax(-1).values
    earliest = torch.maximum(starts, pos - width)
    prefix = F.pad(value[:, :-1].double().cumsum(1), (1, 0))
    return prefix - prefix.gather(1, earliest)


def archive_matches(x, keys, tags, slots=128):
    """Query older witnesses only. No target, user state or external data."""
    def past(i):
        return F.pad(x, (i, 0))[:, :x.size(1)]

    key = torch.zeros_like(x, dtype=torch.int64)
    valid = torch.ones_like(x, dtype=torch.bool)
    for i in range(8):
        tok = past(i)
        valid = valid & tok.gt(1)
        key = (key * 20011 + tok) & ((1 << 48) - 1)
    left = torch.searchsorted(keys, key << 14)
    right = torch.searchsorted(keys, (key + 1) << 14)
    count = (right - left) * valid
    offsets = torch.arange(slots, device=x.device)
    keep = (offsets < count[..., None])
    take = left[..., None] + count.clamp_min(slots)[..., None] * offsets // slots
    take = torch.where(keep, take, 0)
    proposed = keys[take] & 16383
    packed = tags[take]
    lengths = keep.int() * 8
    pos = 8
    for part, end in enumerate((10, 12, 16, 22, 32)):
        v = torch.zeros_like(key)
        for i in range(pos, end):
            tok = past(i)
            valid = valid & tok.gt(1)
            v = (v * 257 + tok) & 0x7fffffff
        pos = end
        keep = keep & valid[..., None] & (((packed >> (6 * part)) & 63) == (1 + v % 63)[..., None])
        lengths = torch.where(keep, end, lengths)
    longest = lengths.amax(-1)
    mask = lengths.eq(longest[..., None]) & longest[..., None].ge(8)
    return longest.long(), proposed, mask


def archive_weight(x, lp, length, proposed, mask, rows, minimum=8):
    """Fixed prior inspired by #283; every transition is delayed by one token."""
    obs = F.pad(x[:, 1:], (0, 1))
    seen_lp = lp.gather(-1, obs[..., None]).squeeze(-1).double()
    denom = mask.sum(-1).clamp_min(1).double()
    hits = ((proposed == obs[..., None]) & mask).sum(-1)
    delta = hits.double() / denom / seen_lp.exp().clamp_min(1.e-35) - 1.
    evidence = torch.where((length >= minimum) & (obs > 1),
                           torch.log1p(delta * .1).clamp(-.11, 4.), 0.)
    recent = past_window(x, evidence, 32).clamp(-3., 6.)
    # Surprise of the already observed suffix, with no cross-EOS evidence.
    mass = past_window(x, -seen_lp, length)
    size = seen_lp.new_tensor(rows * 1000).log()
    surprise = (mass + denom.log() - size).clamp(-14., 12.)
    linear = .30 * surprise + .30 * (length.double() - 4.).clamp_max(20.) - 3.3 + .5 * recent
    return linear.sigmoid().clamp_max(.93) * length.ge(minimum)


def short_matches(x, lex, eligible, slots=128):
    """Use a sparse trigram directory and three binary searches within each group.

    Within a group the records are ordered by context, then by continuation.
    The fourth to sixth tokens are exact. The seventh uses a seven-bit tag.
    """
    keys = lex["short_keys"]
    stops = lex["short_ends"]
    records = lex["short_records"]
    if not keys.numel():
        z = torch.zeros_like(x)
        return z, z[..., None], z[..., None].bool()
    past = [F.pad(x, (i, 0))[:, :x.size(1)].long() for i in range(7)]
    tri = (past[0] << 28) | (past[1] << 14) | past[2]
    ix = torch.searchsorted(keys, tri).clamp_max(keys.numel()-1)
    valid = eligible & keys[ix].eq(tri)
    for symbol in past[:5]:
        valid = valid & symbol.gt(1)
    lo = torch.where(ix == 0, 0, stops[(ix-1).clamp_min(0)]).long()
    hi = stops[ix].long()
    # Omit the low 14 bits (the predicted token) in every comparison.
    five = (past[3] << 35) | (past[4] << 21)
    six = five | (past[5] << 7)
    seven = six | (past[6] % 127 + 1)
    queries = torch.stack((five, five+(1 << 21), six, six+128, seven, seven+1), -1)
    left = lo[..., None].expand_as(queries)
    right = hi[..., None].expand_as(queries)
    # A group cannot be longer than the entire frozen table. Fixed iteration
    # count avoids host synchronization and input-dependent execution.
    for _ in range(records.numel().bit_length()):
        center = (left+right) >> 1
        less = (records[center.clamp_max(records.numel()-1)] >> 14) < queries
        active = left < right
        left = torch.where(active & less, center+1, left)
        right = torch.where(active & ~less, center, right)
    begin, stop = left[..., ::2], left[..., 1::2]
    ok5 = valid & stop[..., 0].gt(begin[..., 0])
    ok6 = ok5 & past[5].gt(1) & stop[..., 1].gt(begin[..., 1])
    ok7 = ok6 & past[6].gt(1) & stop[..., 2].gt(begin[..., 2])
    ix = (ok6.long() + ok7.long())[..., None]
    start = begin.gather(-1, ix)
    count = (stop.gather(-1, ix)-start)*ok5[..., None]
    offsets = torch.arange(slots, device=x.device)
    keep = offsets < count
    addresses = start + offsets * count.clamp_min(slots) // slots
    ids = records[torch.where(keep, addresses, 0)] & 16383
    return (5+ix.squeeze(-1))*ok5, ids, keep


def blend(x, lp, length, proposed, mask, rows, minimum):
    """Mix a normalized distribution of matching training continuations."""
    weight = archive_weight(x, lp, length, proposed, mask, rows, minimum)
    # The scatter counts integers. Float32 addition is exact for 128 votes.
    counts = torch.zeros_like(lp)
    counts.scatter_add_(-1, proposed, mask.float())
    per_vote = weight / mask.sum(-1).clamp_min(1)
    p = lp.exp().mul_((1. - weight).float()[..., None])
    p.addcmul_(counts, per_vote.float()[..., None])
    p.clamp_min_(1.e-35).log_()
    return torch.where(length[..., None].ge(minimum), p - p.logsumexp(-1, keepdim=True), lp)


def recall_older(x, lp, lex, rows):
    """Always give precedence to the frozen long-match rule."""
    keys, tags = lex["older_keys"], lex["older_tags"]
    if keys.numel():
        length, proposed, mask = archive_matches(x, keys, tags)
        lp = blend(x, lp, length, proposed, mask, rows, 8)
    else:
        length = torch.zeros_like(x)
    if "short_keys" not in lex or not lex["short_keys"].numel():
        return lp
    shorter = short_matches(x, lex, length.eq(0))
    return blend(x, lp, *shorter, rows, 5)


class ReadoutMixin:
    """Inference-only extension of the trained model. No learned parameters."""

    def __init__(self, config):
        super().__init__(config)
        types = {"forbid": torch.uint8, "lex_id": torch.int64, "lex_inner": torch.bool,
                 "lex_keys": torch.int64, "lex_ends": torch.int32,
                 "lex_values": torch.int16, "lex_counts": torch.int32, "hist": torch.int64,
                 "older_keys": torch.int64, "older_tags": torch.int32,
                 "short_keys": torch.int64, "short_ends": torch.int32, "short_records": torch.int64}
        if set(config.lexical_shapes) != set(types):
            raise ValueError("Incorrect word graph schema")
        for k, dtype in types.items():
            self.register_buffer(k, torch.empty(config.lexical_shapes[k], dtype=dtype))

    def row_distribution(self, x, neural_only, route=0):
        """FP32 sources, with double-precision accumulation of colliding votes.

        A token can be copied from multiple positions. The order of floating
        point atomic additions on a GPU is not fixed, so guard those three
        reductions before returning to FP32 for the normalized scores.
        """
        h, w_lm, mos, w_mos, pi, ptr, null, suffix, cont, branches = self.distributions(
            x, aux=False, use_grouped_mm=False, route=route
        )
        l1, z1, l2, z2 = self._compute_gen_logprobs_chunk(h, w_lm, mos, w_mos, pi)
        p = pi[..., :1] * l1.softmax(-1) + pi[..., 1:] * l2.softmax(-1)
        wg = branches[..., :1]
        direct = torch.zeros_like(ptr[:, 0])
        for i in range(4):
            wi = branches[..., 1+i:2+i]
            wg = wg + wi * null[:, i].unsqueeze(-1)
            if i < 3:
                direct = direct + wi * ptr[:, i]
        following = branches[..., 4:5] * ptr[:, 3]
        for j, weights in enumerate(suffix):
            following = following + branches[..., 5+j:6+j] * weights
        # A separate accumulation per source gives deterministic reductions
        # and lets the finite reader apply different strengths to each one.
        def collect(index, weight):
            bucket = torch.zeros_like(p, dtype=torch.float64)
            bucket.scatter_add_(-1, index, weight.double())
            return bucket.float()

        base = p * wg
        copied = collect(x[:, None].expand_as(direct), direct)
        continued = collect(cont[:, None].expand_as(following), following)
        if not neural_only:
            mem = self.memory
            n, support, proposed, votes, mask = lookup_memory(x, mem.keys, mem.ends, mem.values)
            observed = F.pad(x[:, 1:], (0, 1))
            hits = (mask & votes[..., None, :].eq(observed[..., None, None])).sum(-1)
            lp, obs_lp = proposal_and_observation(l1, z1, l2, z2, pi, proposed, observed).unbind(-1)
            history = previous_observations(x, hits, n, obs_lp)
            w = mem(x, h, branches, n, support, history, lp).exp()
            base.mul_(w[..., :1])
            copied.mul_(w[..., :1])
            continued.mul_(w[..., :1])
            weights = w[..., 1:] / n.float().clamp_min(1.)
            mass = (mask * weights[..., None]).sum(-2)
            memory = collect(votes, mass)
        else:
            memory = torch.zeros_like(base)
        return base, copied, continued, memory

    def forward(self, input_ids, labels=None, neural_only=False, route=0, **kwargs):
        length = input_ids.size(1)
        capacity = self.config.max_position_embeddings
        if not 0 < length <= capacity:
            raise ValueError("Input length outside the configured context window")
        lex = {k: getattr(self, k) for k in self.config.lexical_shapes}
        rows = []
        # A fixed shape avoids a change of GEMM tiling when another example
        # is batched or a prefix is shortened. All future positions, including
        # the added separators, are invisible to earlier predictions.
        for x in input_ids.split(1, dim=0):
            if length < capacity:
                x = F.pad(x, (0, capacity - length), value=self.config.eos_token_id)
            parts = self.row_distribution(x, neural_only, route)
            result = read_text(x, parts, lex, self.config.lexical_profile)
            if not neural_only:
                result = recall_older(x, result, lex, self.config.memory_rows)
            rows.append(result[:, :length].contiguous())
            del parts, result
        logits = rows[0] if len(rows) == 1 else torch.cat(rows, 0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)),
                              labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)


class IberiaMareaLector(ReadoutMixin, IberiaMareaForCausalLM):
    pass

"""Causal competition among the 32 most probable symbols, with a fixed tail.

The *only* trainable part of the second stage is Focus. Its inputs describe
the current distribution, the observed prefix and the frozen model's own
dictionaries. No likelihood of a target is needed to score a candidate.
"""
import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def recent(x, ids):
    """Occurrence and distance features. x is one row. Include x[t], never x[t+1]."""
    p = torch.arange(x.numel(), device=x.device)
    start = torch.where(x <= 1, p, -1).cummax(0).values
    visible = (p[None] <= p[:, None]) & (p[None] > start[:, None])
    hits = ids[:, :, None].eq(x) & visible[:, None]
    count = hits.sum(-1, dtype=torch.int32)
    # A masked maximum can be obtained from the first True in reversed order.
    distance = hits.flip(-1).to(torch.uint8).argmax(-1) + (p + 1 - x.numel())[:, None]
    recency = torch.where(count > 0, (distance.float().clamp_min(0) + 1.).rsqrt(), 0.)
    return count.float().log1p(), recency, (count > 0).float()


def competition(logp, ids, symbols, matrices):
    """Rival weights and lexical pressure, at one position at a time."""
    k = ids.size(-1)
    diag = torch.eye(k, dtype=torch.bool, device=ids.device)[None]
    other = (~diag).float()
    weights = logp.exp()[:, None] * other
    features = []
    bias = torch.zeros_like(weights)
    # Equal surface, equal first or last three bytes, or equal first byte.
    for j, scale in enumerate((1.5, 1., .5, .25)):
        a = symbols[ids, j]
        same = (a[:, None] == a[:, :, None]) & (a[:, :, None] != 0)
        features.append((same * weights).sum(-1).sqrt())
        bias.add_(same.float(), alpha=scale)
    for m in matrices:
        # Accumulate cosine similarities without crossing a row or position.
        e = m[ids]
        dist = torch.bmm(e, e.mT)
        features.extend(((dist * weights).sum(-1), (dist * other).amax(-1)))
        bias.add_(dist, alpha=1.5)
    rivals = (.65 * logp[:, None] + bias).masked_fill(diag, -torch.inf).softmax(-1)
    return torch.stack(features, -1), rivals


@torch.no_grad()
def focus_inputs(net, focus, x, parts, q):
    """Build frozen features for a *single* context. No target argument."""
    if x.size(0) != 1 or q.shape[:2] != x.shape or q.dtype != torch.float32:
        raise ValueError("Expected one FP32 context")
    x, q = x[0], q[0]
    lp, ids = q.topk(32, dim=-1, sorted=True)
    p = lp.exp()
    t, k = ids.shape
    src = torch.stack([u[0].gather(1, ids) for u in parts], -1)
    initial = src.sum(-1).clamp_min(1.e-30)
    ratios = src / initial[..., None]
    masses = torch.stack([u[0].sum(-1) for u in parts], -1)
    mass = p.sum(-1, keepdim=True)
    top = lp[:, :1]
    gap = (top - lp[:, 1:2]).clamp_max(12.)
    entropy = -(q.exp() * q).sum(-1, keepdim=True)
    rank = torch.arange(k, device=ids.device, dtype=torch.float32).expand(t, k)
    previous = recent(x, ids)
    freq = net.hist.float().sum(0).log1p()
    matrix = tuple(F.normalize(z.float(), dim=1) for z in
                   (net.tokens.weight, net.head.weight, net._compose_morph_matrix()))
    lexical, rivals = competition(lp, ids, focus.symbol_ids, matrix)
    globals_ = torch.cat((mass, top / 4., gap / 4., entropy / 4., masses,
                          focus.forms[x, :4], x[:, None].le(1).float()), -1)
    local = torch.stack((p, (lp / 6.).clamp_min(-4.), ((lp - top) / 5.).clamp_min(-4.),
                         (lp - initial.log()).clamp(-4., 4.), rank.log1p(), rank.eq(0).float(),
                         *previous, freq[ids] / 10., net.lex_inner[ids].float(),
                         net.lex_id[ids].ne(0).float(), ids.eq(x[:, None]).float()), -1)
    # 13 local + 13 global + 10 lexical + 4 ratios + 4 source probabilities
    # + 12 shape indicators = 56 quantities, in addition to the projections.
    raw = torch.cat((local, globals_[:, None].expand(t, k, -1), lexical, ratios,
                     src.sqrt(), focus.forms[ids]), -1)
    return ids, lp, raw, rivals, matrix


class Focus(nn.Module):
    """Compare a candidate with its weighted rivals and with the entire list."""

    def __init__(self):
        super().__init__()
        self.register_buffer("forms", torch.zeros(16384, 12))
        self.register_buffer("symbol_ids", torch.zeros(16384, 4, dtype=torch.int32))
        self.proj = nn.ModuleList(nn.Linear(width, out, bias=False)
                                  for width, out in ((512, 16), (512, 16), (48, 8)))
        self.node = nn.Linear(96, 64)
        self.compare = nn.Linear(64 * 3, 64)
        self.update = nn.Linear(64, 32)
        self.logit = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.logit.weight)

    def forward(self, ids, lp, raw, rivals, matrix):
        # The embeddings are frozen. Only their small projections are trained.
        z = [(layer(table) * (table.shape[1] ** .5))[ids]
             for layer, table in zip(self.proj, matrix)]
        a = F.silu(self.node(torch.cat([raw, *z], -1)))
        competitor = torch.bmm(rivals, a)
        average = torch.bmm(lp[:, None].softmax(-1), a)
        b = self.compare(torch.cat((a, a - competitor, a - average), -1))
        value = self.logit(F.silu(self.update(a + F.silu(b)))).squeeze(-1)
        shift = 1.5 * (value / 1.5).tanh()
        # Subtract the change in log Z on this support only. No mass comes
        # from or goes to the tail. Initial zero weights are an exact identity.
        changed = lp + shift
        return changed - (changed.logsumexp(-1, keepdim=True) - lp.logsumexp(-1, keepdim=True))


class FocusMixin:
    """Final checkpoint only. Keep the unmodified reader at the earlier cuts."""

    def __init__(self, config):
        super().__init__(config)
        self.focus = Focus()

    def forward(self, input_ids, labels=None, neural_only=False, route=0, **kwargs):
        length = input_ids.size(1)
        capacity = self.config.max_position_embeddings
        if not 0 < length <= capacity:
            raise ValueError("Input length outside the configured context window")
        lex = {k: getattr(self, k) for k in self.config.lexical_shapes}
        rows = []
        for x in input_ids.split(1, dim=0):
            if length < capacity:
                x = F.pad(x, (0, capacity - length), value=self.config.eos_token_id)
            parts = self.row_distribution(x, neural_only, route)
            q = read_text(x, parts, lex, self.config.lexical_profile)
            if not neural_only:
                if "older_keys" in lex:
                    q = recall_older(x, q, lex, self.config.memory_rows)
                args = focus_inputs(self, self.focus, x, parts, q)
                q = q[0].scatter(-1, args[0], self.focus(*args))[None]
                del args
            rows.append(q[:, :length].contiguous())
            del parts, q
        logits = rows[0] if len(rows) == 1 else torch.cat(rows, 0)
        loss = None
        if labels is not None:
            loss = F.nll_loss(logits[:, :-1].reshape(-1, logits.size(-1)),
                              labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)


class IberiaMareaFoco(FocusMixin, IberiaMareaLector):
    pass

"""Independent implementation of VictorUceda's output mixture (#304 and #306).

The three runs share all weights and none of their activations or histories.
Route selection is a regular function argument, never mutable module state.
"""
import math

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput


def route_indices(scores, k, route):
    """Choose indices using biased scores. Weight them later with the original logits."""
    if route == 0:
        return scores.topk(k, dim=-1).indices
    if route >= 3:
        return scores.topk((7,10,12,12)[route-3],dim=-1).indices
    if route not in (1, 2):
        raise ValueError("Invalid inference route")
    top = scores.topk(k + 1, dim=-1).indices
    if route == 1:
        return torch.cat((top[..., :k-1], top[..., -1:]), dim=-1)
    return top


class BretemaForCausalLM(IberiaMareaFoco):
    """Inferencia pura. La ruta gradual atenúa suavemente a los expertos próximos al corte."""
    def __init__(self,config):
        super().__init__(config)
        self.anterior=IberiaMareaLector(config)

    def forward(self,input_ids,labels=None,**kwargs):
        if self.training:
            raise RuntimeError("Solo inferencia")
        def predict(reader,k):
            return reader(input_ids,route=k).logits.exp()
        current=super().forward
        kind=self.config.bretema
        p=predict(current,0)
        others=sum(predict(current,k) for k in (1,2,3,4))
        result=.4*p+.15*others if kind in ('D','G') else .5*p+.125*others
        if kind!='D':
            result=.7*result+.3*predict(current,5 if kind=='E' else 6)
        old=self.anterior.forward
        previous=.5*predict(old,0)+sum(predict(old,k) for k in (2,3,4))/6
        logits=(.95*result+.05*previous).clamp_min(1.e-35).log()
        loss=None
        if labels is not None:
            loss=F.nll_loss(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1))
        return CausalLMOutput(loss=loss,logits=logits)
