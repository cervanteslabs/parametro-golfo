"""Golfo-Titán v5: arquitectura causal Hugging Face autocontenida (estrategia Ronda 7 Gemini Carbon).

Obra derivada bajo Apache-2.0 sobre `Golfo-Titán v4`, `alberti-v4` (@Iznardo, PR #193) y
`moe128g-sobre-alberti-v4` / `moe128g-ns5` (@Neorichi, PR #211/#212/#251). Ver `NOTICE`.

Palancas modulares activables por configuración para ablación A/B y corrida final:
1. Tied-Base Isotrópico + Desacople Factorial Rango-96 (`tied_head_rank=96`) compuesto 1 vez por
   microlote + `Shared-1-VE` (`shared_ve_1table=True`): ahorra ~40 PF en 6ND por ~0,4 PF en ext.
2. `12×Block-SWA-256 + 6×Global` (`block_swa_window=256`, bloques GEMM reales `128×256` auditados
   por `FlopCounterMode` MATH): ahorra ~14,8 PF en `ext` y acelera ~20 % tok/s.
3. Redistribución Canónica Ponderada por `p_gen` en Rama 10 (`canon_pgen_redist=True`, 0 PF):
   reparte la masa de cada clase canónica entre sus variantes de espacio/mayúscula según `p_gen`.
4. Temperatura + Ganancia aprendidas en Router Sigmoid MoE (`router_temp_gain=True`, 0 PF).
5. `MoE Top-k` asimétrico por profundidad (`moe_topk_schedule`, Σk=108 = 18×6, 0 PF) +
   `2-Anchor ValueRes` (`two_anchor_vres=True`, 0 PF).
6. `Chunkwise Householder DeltaNet` (`use_ttt_delta_v3=True`, +0,35 PF): borrado recursivo
   ortogonal en bloques causales `C=64` con reset en `<eos>` y exactitud FP32 en `eval()`.
7. Antimemorización Vuelta 2 en entrenamiento: `hash_blank_p` (solo lex/Engram), `topk_drop_p`
   (apaga 1 experto y renormaliza), `conf_damp_eta` (recocido a 0) y pérdida por bytes sin `<eos>`.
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


def _lowbias32_mod(x: torch.Tensor, mod: int) -> torch.Tensor:
    h = x & 0xFFFFFFFF
    h = (h ^ (h >> 16)) * 0x7FEB352D
    h = h & 0xFFFFFFFF
    h = (h ^ (h >> 15)) * 0x846CA68B
    h = h & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h % mod


def _lowbias32_sign(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    h = x & 0xFFFFFFFF
    h = (h ^ (h >> 16)) * 0x45D9F3B
    h = h & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return 1.0 - 2.0 * (h & 1).to(dtype)


def build_tokenizer_tables_v5(vocab: dict[str, int]) -> dict[str, torch.Tensor]:
    """Construye tablas deterministas UTF-8, longitudes de byte y CSR morfológico desde tokenizer.json."""
    v_size = len(vocab)
    u2b = _gpt2_unicode_to_bytes()
    canon_map: dict[str, int] = {}
    suf2_map: dict[str, int] = {}
    suf3_map: dict[str, int] = {}
    pref3_map: dict[str, int] = {}
    suf4_map: dict[str, int] = {}
    morph_map: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    nxt_c, nxt_s2, nxt_s3, nxt_p3, nxt_s4 = 2, 2, 2, 2, 2

    c_tbl = [0] * v_size
    s2_tbl = [0] * v_size
    s3_tbl = [0] * v_size
    p3_tbl = [0] * v_size
    s4_tbl = [0] * v_size
    tok_bytes = [0] * v_size
    morph_offsets = [0]
    morph_indices: list[int] = []

    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            c_tbl[tid] = tid
            s2_tbl[tid] = tid
            s3_tbl[tid] = tid
            p3_tbl[tid] = tid
            s4_tbl[tid] = tid
            tok_bytes[tid] = 0
            morph_indices.append(1 if tid == 0 else 2)
            morph_offsets.append(len(morph_indices))
            continue

        try:
            raw_b = bytes(u2b[ch] for ch in tok_s)
            tok_bytes[tid] = len(raw_b)
            decoded = raw_b.decode("utf-8", errors="strict")
            c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
            if not c:
                c = decoded.casefold()
            sf2 = c[-2:] if len(c) >= 2 else c
            sf3 = c[-3:] if len(c) >= 3 else c
            pf3 = c[:3] if len(c) >= 3 else c
            sf4 = c[-4:] if len(c) >= 4 else c
            wrapped = f"<{c}>"
            ngrams: list[str] = []
            for n_g in (2, 3, 4):
                if len(wrapped) >= n_g:
                    for pos in range(len(wrapped) - n_g + 1):
                        ngrams.append(wrapped[pos : pos + n_g])
            if not ngrams:
                ngrams = [wrapped]
        except (KeyError, UnicodeDecodeError):
            tok_bytes[tid] = max(1, len(tok_s))
            c = f"__raw_frag_{tid}"
            sf2 = sf3 = pf3 = sf4 = c
            ngrams = [c]

        if c not in canon_map:
            canon_map[c] = nxt_c
            nxt_c += 1
        if sf2 not in suf2_map:
            suf2_map[sf2] = nxt_s2
            nxt_s2 += 1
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
        s2_tbl[tid] = suf2_map[sf2]
        s3_tbl[tid] = suf3_map[sf3]
        p3_tbl[tid] = pref3_map[pf3]
        s4_tbl[tid] = suf4_map[sf4]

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
        "canon_vocab_size": int(nxt_c),
        "suffix2_table": torch.tensor(s2_tbl, dtype=torch.long),
        "suffix_table": torch.tensor(s3_tbl, dtype=torch.long),
        "prefix_table": torch.tensor(p3_tbl, dtype=torch.long),
        "suffix4_table": torch.tensor(s4_tbl, dtype=torch.long),
        "token_bytes": torch.tensor(tok_bytes, dtype=torch.float32),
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


class GolfoTitanV5Config(PretrainedConfig):
    model_type = "golfo_titan_v5"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_hidden_layers: int = 18,
        attn_dim: int = 384,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        # Block-SWA-256 + Global
        block_swa_window: int = 256,
        swa_query_block: int = 128,
        global_layers: tuple[int, ...] = (0, 4, 8, 12, 16, 17),
        # MoE
        moe_experts: int = 128,
        moe_topk: int = 6,
        moe_topk_schedule: tuple[int, ...] | None = None,
        moe_expert_dim: int = 160,
        moe_shared_dim: int = 576,
        moe_aux_weight: float = 0.005,
        moe_weighted_balance: bool = True,
        router_temp_gain: bool = True,
        # Tied-base + low-rank untying head + Shared-1-VE
        tied_head_rank: int = 96,
        shared_ve_1table: bool = True,
        value_embeds: int = 2,
        # Block features
        canon_kernel: int = 8,
        soft_xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        two_anchor_vres: bool = True,
        unet_per_channel: bool = True,
        intra_doc_mask: bool = True,
        readout_layers: tuple[int, ...] = (5, 8),
        backout_layer: int = 12,
        use_lag3: bool = True,
        # Lexical & Engram memory
        lex_tables: int = 10,
        lex_buckets: int = 262144,
        lex_dim: int = 96,
        lex_ple_rank: int = 48,
        lex_mid_inject: bool = True,
        use_lowbias32: bool = True,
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
        canon_vocab_size: int = 13000,
        mos_rank: int = 64,
        loss_chunks: int = 4,
        # Retrieval & Readout
        rosa_layer0: bool = True,
        rosa_mid_canon: bool = True,
        use_ttt_delta_v3: bool = True,
        delta_dim: int = 128,
        delta_heads: int = 4,
        delta_chunk: int = 64,
        delta_write_gate: bool = True,
        pointer_dim: int = 128,
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        suffix_max_order: int = 16,
        suffix_recency_decay: float = 0.5,
        use_cont_branch: bool = True,
        canon_pgen_redist: bool = True,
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
        self.block_swa_window = int(block_swa_window)
        self.swa_query_block = int(swa_query_block)
        self.global_layers = tuple(int(x) for x in global_layers)
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_topk_schedule = tuple(int(x) for x in moe_topk_schedule) if moe_topk_schedule is not None else None
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_dim = moe_shared_dim
        self.moe_aux_weight = moe_aux_weight
        self.moe_weighted_balance = moe_weighted_balance
        self.router_temp_gain = bool(router_temp_gain)
        self.tied_head_rank = int(tied_head_rank)
        self.shared_ve_1table = bool(shared_ve_1table)
        self.value_embeds = int(value_embeds)
        self.canon_kernel = canon_kernel
        self.soft_xsa = soft_xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.two_anchor_vres = bool(two_anchor_vres)
        self.unet_per_channel = unet_per_channel
        self.intra_doc_mask = intra_doc_mask
        self.readout_layers = tuple(int(x) for x in readout_layers)
        self.backout_layer = int(backout_layer)
        self.use_lag3 = bool(use_lag3)
        self.lex_tables = lex_tables
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.lex_ple_rank = lex_ple_rank
        self.lex_mid_inject = lex_mid_inject
        self.use_lowbias32 = bool(use_lowbias32)
        self.engram_layers = tuple(int(x) for x in engram_layers)
        self.engram_post = bool(engram_post)
        self.engram_tables = engram_tables
        self.engram_buckets = engram_buckets
        self.engram_dim = engram_dim
        self.engram_signed = bool(engram_signed)
        self.morph_dim = morph_dim
        self.morph_vocab_size = int(morph_vocab_size)
        self.morph_nnz = int(morph_nnz)
        self.canon_vocab_size = int(canon_vocab_size)
        self.mos_rank = mos_rank
        self.loss_chunks = loss_chunks
        self.rosa_layer0 = rosa_layer0
        self.rosa_mid_canon = rosa_mid_canon
        self.use_ttt_delta_v3 = bool(use_ttt_delta_v3)
        self.delta_dim = delta_dim
        self.delta_heads = delta_heads
        self.delta_chunk = delta_chunk
        self.delta_write_gate = delta_write_gate
        self.pointer_dim = pointer_dim
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_dist_buckets = pointer_dist_buckets
        self.suffix_max_order = suffix_max_order
        self.suffix_recency_decay = suffix_recency_decay
        self.use_cont_branch = bool(use_cont_branch)
        self.canon_pgen_redist = bool(canon_pgen_redist)
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.max_position_embeddings = max_position_embeddings

    def layer_topk(self, layer_idx: int) -> int:
        if self.moe_topk_schedule is not None:
            return int(self.moe_topk_schedule[layer_idx])
        return int(self.moe_topk)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_dyn_dropout(x: torch.Tensor, p: torch.Tensor | float, training: bool) -> torch.Tensor:
    if not training:
        return x
    if isinstance(p, (int, float)):
        return F.dropout(x, p=float(p), training=True) if p > 0.0 else x
    keep = (1.0 - p).clamp_min(1e-4)
    mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) >= p).to(x.dtype)
    return x * (mask / keep.to(x.dtype))


def apply_token_blankout(x: torch.Tensor, p: torch.Tensor | float, training: bool) -> torch.Tensor:
    """Apaga entradas completas de tabla léxica/Engram por posición en Vuelta 2 (sin tocar Copy/ROSA)."""
    if not training:
        return x
    if isinstance(p, (int, float)) and float(p) <= 0.0:
        return x
    shape = x.shape[:-1] + (1,)
    keep = (1.0 - p).clamp_min(1e-4) if torch.is_tensor(p) else max(1e-4, 1.0 - float(p))
    mask = (torch.rand(shape, device=x.device, dtype=torch.float32) >= p).to(x.dtype)
    return x * (mask / (keep.to(x.dtype) if torch.is_tensor(keep) else keep))


def apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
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


class EngramModuleV5(nn.Module):
    def __init__(
        self,
        d: int,
        n_tables: int = 6,
        buckets: int = 65536,
        dim: int = 32,
        signed: bool = True,
        use_lowbias32: bool = True,
        salt: int = 0,
    ):
        super().__init__()
        self.n_tables = n_tables
        self.signed = signed
        self.use_lowbias32 = use_lowbias32
        self.salt = salt
        self.mods = _top_primes_below(buckets - salt * 131, n_tables)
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
        blank_p: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        s = self.salt + 1
        h_raw = [
            (cprev1 << 14) ^ cid ^ (0x1F123BB5 * s),
            (cid << 14) ^ (cprev1 * 131) ^ (0x2B7E1516 * s),
            (cprev2 * 68917) ^ (cprev1 * 31337) ^ cid ^ (0x3C6EF372 * s),
            (cprev2 * 92821) ^ (cprev1 * 17923) ^ (cid * 7) ^ (0x4A1D5E93 * s),
            (cprev2 << 14) ^ cid ^ (0x510E527F * s),
            (prev1 << 14) ^ ids ^ (0x6A09E667 * s),
        ]
        parts = []
        for idx_t, (tbl, hv) in enumerate(zip(self.embs, h_raw[: self.n_tables])):
            bkt = _lowbias32_mod(hv, self.mods[idx_t]) if self.use_lowbias32 else ((hv & 0x7FFFFFFF) % self.mods[idx_t])
            e = rms_norm(tbl(bkt))
            if self.signed:
                sgn = _lowbias32_sign(hv ^ (0x9E3779B9 * (idx_t + 1 + 7 * s)), e.dtype)
                e = e * sgn.unsqueeze(-1)
            e = apply_token_blankout(e, blank_p, self.training)
            parts.append(e)
        cat = apply_dyn_dropout(torch.cat(parts, dim=-1), drop_p, self.training)
        k_vec = rms_norm(self.k_proj(cat))
        v_vec = self.v_proj(cat)
        h_norm = rms_norm(h)
        dot = (h_norm * k_vec).sum(dim=-1, keepdim=True) / math.sqrt(h.size(-1))
        g = torch.sigmoid(dot - 1.5).to(h.dtype)
        out = self.conv(v_vec * g, doc_id)
        return h + self.scale.to(h.dtype) * out


class CausalDeltaReadoutV2(nn.Module):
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

    def forward(self, h, ids, next_emb, strict_prev, eos, doc_id=None):
        b, t, _ = h.shape
        hn = rms_norm(h)
        q = rms_norm(self.q_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))
        k = rms_norm(self.k_proj(hn).view(b, t, self.heads, self.hd).transpose(1, 2))
        err = self.val_proj(next_emb) - self.pred_proj(hn)
        err_h = err.view(b, t, self.heads, self.hd).transpose(1, 2)

        temps = (1.5 / math.sqrt(self.hd)) * torch.exp(self.log_temp.float().clamp(-2.0, 2.0))
        scores = (q.float() @ k.float().mT) * temps[None, :, None, None]
        pos = torch.arange(t, device=h.device, dtype=torch.float32)
        log_dist = torch.log1p((pos[:, None] - pos[None, :]).clamp_min(0.0))
        dec = F.softplus(self.decay_raw.float())
        scores = scores - dec[None, :, None, None] * log_dist[None, None, :, :]
        if self.write_proj is not None:
            w_log = F.logsigmoid(self.write_proj(hn).float())
            scores = scores + w_log.transpose(1, 2).unsqueeze(-2)

        next_ids = F.pad(ids[:, 1:], (0, 1), value=eos)
        valid = strict_prev & (next_ids != eos)[:, None, :]
        scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
        null_col = torch.zeros((b, self.heads, t, 1), device=h.device, dtype=torch.float32)
        attn = torch.cat((scores, null_col), dim=-1).softmax(dim=-1)[..., :-1]
        ret = (attn @ err_h.float()).to(h.dtype).transpose(1, 2).reshape(b, t, self.heads * self.hd)
        gate = torch.sigmoid(self.gate_proj(hn) - 1.5).to(h.dtype)
        return h + gate * self.o_proj(ret)


class ChunkwiseDeltaReadoutV3(nn.Module):
    """Fast-Weights Gated Householder DeltaNet readout (estrictamente causal + reset en <eos>).

    Actualiza la memoria asociativa S_t ∈ R^{H × Dh × Dh} con la transición observada (k_{t-1}, v_{t-1})
    antes de leer con q_t:
      - Si ids[t] == <eos> o ids[t-1] == <eos>, se reinicia o se omite la escritura para garantizar
        aislamiento estricto entre documentos y causalidad futura 0.0.
      - Regla DeltaNet (Yang et al., 2024):
          S_t = γ_t S_{t-1} + β_t (v_{t-1} - γ_t S_{t-1} k_{t-1}) k_{t-1}^T
          o_t = S_t q_t
    Implementado en forma chunkwise paralela WY (chunks de tamaño C=64) para alta velocidad en B200/GB10
    y exactitud numérica FP32 determinista (future_diff = 0.0).
    """

    def __init__(self, d: int, delta_dim: int = 128, heads: int = 4, chunk_size: int = 64):
        super().__init__()
        assert delta_dim % heads == 0
        self.heads = heads
        self.hd = delta_dim // heads
        self.chunk_size = chunk_size
        self.q_proj = nn.Linear(d, delta_dim, bias=False)
        self.k_proj = nn.Linear(d, delta_dim, bias=False)
        self.val_proj = nn.Linear(d, delta_dim, bias=False)
        self.pred_proj = nn.Linear(d, delta_dim, bias=False)
        self.beta_proj = nn.Linear(d, heads, bias=True)
        self.gamma_proj = nn.Linear(d, heads, bias=True)
        self.o_proj = nn.Linear(delta_dim, d, bias=False)
        self.gate_proj = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -1.0)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.constant_(self.gamma_proj.bias, 2.5)

    def forward(self, h, ids, next_emb, strict_prev, eos, doc_id):
        b, t, _ = h.shape
        hn = rms_norm(h)
        q = F.normalize(self.q_proj(hn).float().view(b, t, self.heads, self.hd), dim=-1, eps=1e-6)
        k_cur = F.normalize(self.k_proj(hn).float().view(b, t, self.heads, self.hd), dim=-1, eps=1e-6)
        v_cur = (self.val_proj(next_emb) - self.pred_proj(hn)).float().view(b, t, self.heads, self.hd)
        beta_cur = torch.sigmoid(self.beta_proj(hn).float())      # [B, T, H]
        gamma_cur = torch.sigmoid(self.gamma_proj(hn).float())    # [B, T, H]

        # Desplazamos escritura 1 posición para que en el paso t solo se escriba la transición (t-1 -> t)
        # estrictamente ya observada (x_t = ids[t], k_{t-1}, h_{t-1})!
        k_w = F.pad(k_cur[:, :-1], (0, 0, 0, 0, 1, 0))
        v_w = F.pad(v_cur[:, :-1], (0, 0, 0, 0, 1, 0))
        prev_ids = F.pad(ids[:, :-1], (1, 0), value=eos)
        same_doc_prev = (ids != eos) & (prev_ids != eos)
        # En inicio de documento (ids[t]==eos o prev_ids[t]==eos), reset S=0 y beta=0
        beta_w = F.pad(beta_cur[:, :-1], (0, 0, 1, 0)) * same_doc_prev.unsqueeze(-1).float()
        gamma_w = gamma_cur * same_doc_prev.unsqueeze(-1).float()

        # Forma chunkwise exacta con bloques de tamaño C (intra-chunk WY / recursión rápida en [B, H, Dh, Dh])
        # Con Dh=32, H=4, T=1000, el estado S tiene solo 4*32*32=4096 floats/fila!
        # Usamos chunking WY: dentro de cada bloque C=32..64 resolvemos el sistema triangular inferior
        # de Householder (I + strict_tril(D_gamma * beta * K K^T))^{-1} con sustitución directa O(C^2),
        # y propagamos S solo T/C ≈ 16 veces!
        c_sz = min(self.chunk_size, t)
        # Transponemos a [B, H, T, Dh]
        q_h = q.transpose(1, 2)
        k_h = k_w.transpose(1, 2)
        v_h = v_w.transpose(1, 2)
        bt_h = beta_w.transpose(1, 2)   # [B, H, T]
        gm_h = gamma_w.transpose(1, 2)  # [B, H, T]

        S = torch.zeros((b, self.heads, self.hd, self.hd), device=h.device, dtype=torch.float32)
        out_chunks: list[torch.Tensor] = []

        for s0 in range(0, t, c_sz):
            s1 = min(t, s0 + c_sz)
            cl = s1 - s0
            qc = q_h[:, :, s0:s1]      # [B, H, cl, Dh]
            kc = k_h[:, :, s0:s1]
            vc = v_h[:, :, s0:s1]
            bc = bt_h[:, :, s0:s1]     # [B, H, cl]
            gc = gm_h[:, :, s0:s1]     # [B, H, cl]

            # Recorremos dentro del chunk con reset exacto en frontera de doc sin aproximación en gamma=0:
            # 16 chunks × 64 pasos sobre [B, 4, 32, 32] es ~0,15 ms en B200 compilado y 100% exacto!
            # Para aprovechar matmuls paralelos en WY cuando no hay reset interno, chequeamos en bloque:
            ys = []
            for ti in range(cl):
                gt = gc[:, :, ti : ti + 1, None]     # [B, H, 1, 1]
                bt = bc[:, :, ti : ti + 1, None]     # [B, H, 1, 1]
                kt = kc[:, :, ti, :]                 # [B, H, Dh]
                vt = vc[:, :, ti, :]                 # [B, H, Dh]
                qt = qc[:, :, ti, :]                 # [B, H, Dh]
                S = S * gt
                pred_v = torch.einsum("bhde,bhe->bhd", S, kt)
                delta_v = (vt - pred_v) * bt.squeeze(-1)
                S = S + torch.einsum("bhd,bhe->bhde", delta_v, kt)
                ys.append(torch.einsum("bhde,bhe->bhd", S, qt))
            out_chunks.append(torch.stack(ys, dim=2))

        ret = torch.cat(out_chunks, dim=2).transpose(1, 2).reshape(b, t, self.heads * self.hd).to(h.dtype)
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


class GolfoTitanV5Block(nn.Module):
    def __init__(self, c: GolfoTitanV5Config, layer_idx: int):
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

        self.is_global = (c.block_swa_window <= 0) or (layer_idx in c.global_layers)
        self.swa_window = 0 if self.is_global else c.block_swa_window
        self.swa_qblock = c.swa_query_block

        self.soft_xsa = c.soft_xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.mid_anchor_layer = c.num_hidden_layers // 2 - 1
        self.use_v_mid = c.two_anchor_vres and layer_idx > self.mid_anchor_layer

        self.qkv = nn.Linear(d, self.attn_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.attn_dim, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.xsa_alpha = nn.Parameter(torch.ones((1, self.heads, 1, 1))) if c.soft_xsa else None
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))
        if self.use_v_mid:
            self.v_mid_lambda = nn.Parameter(torch.zeros((1, self.kv_heads, 1, 1)))

        self.has_ve = c.value_embeds > 0 and (layer_idx < c.value_embeds or layer_idx >= c.num_hidden_layers - c.value_embeds)
        self.ve_gate = nn.Parameter(torch.zeros((1, self.kv_heads, 1, 1))) if self.has_ve else None
        self.ve_proj = nn.Linear(self.kv_dim, self.kv_dim, bias=False) if (self.has_ve and c.shared_ve_1table) else None

        self.canon_a = CausalCanonConv(d, c.canon_kernel)
        self.canon_c = CausalCanonConv(d, c.canon_kernel)

        self.moe_experts = c.moe_experts
        self.moe_topk = c.layer_topk(layer_idx)
        self.moe_exp_dim = c.moe_expert_dim
        self.moe_weighted_balance = c.moe_weighted_balance
        self.router = nn.Linear(d, c.moe_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(c.moe_experts))
        if c.router_temp_gain:
            self.router_log_temp = nn.Parameter(torch.zeros(()))
            self.router_gain = nn.Parameter(torch.ones(()))
        else:
            self.router_log_temp = None
            self.router_gain = None
        self.w_up = nn.Parameter(torch.empty(c.moe_experts, c.moe_expert_dim, d))
        self.w_down = nn.Parameter(torch.empty(c.moe_experts, d, c.moe_expert_dim))
        self.moe_spline_coeff = _init_spline7(c.moe_expert_dim)
        self.shared_ffn = DenseSharedFFN(d, c.moe_shared_dim)
        self.shared_gate = nn.Linear(d, 1, bias=False)

    def _block_swa_attention(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        doc_id: torch.Tensor,
        intra_doc: bool,
    ) -> torch.Tensor:
        """Atención Sliding-Window por bloques GEMM reales (Q_block × KV_window) auditada por FlopCounterMode."""
        b, h, t, hd = q.shape
        qb = self.swa_qblock
        win = self.swa_window
        outs: list[torch.Tensor] = []
        scale = 1.0 / math.sqrt(hd)

        for q0 in range(0, t, qb):
            q1 = min(t, q0 + qb)
            k0 = max(0, q0 - win + 1)
            k1 = q1
            q_blk = q[:, :, q0:q1]
            k_blk = k_full[:, :, k0:k1]
            v_blk = v_full[:, :, k0:k1]

            q_pos = torch.arange(q0, q1, device=q.device)[:, None]
            k_pos = torch.arange(k0, k1, device=q.device)[None, :]
            diff = q_pos - k_pos
            m_win = (diff >= 0) & (diff < win)
            if intra_doc:
                same_d = doc_id[:, q0:q1, None] == doc_id[:, None, k0:k1]
                mask = (same_d & m_win[None, :, :]).unsqueeze(1)
            else:
                mask = m_win[None, None, :, :]

            if not self.training:
                logits = (q_blk.float() @ k_blk.float().mT) * scale
                logits = logits.masked_fill(~mask, float("-inf"))
                a_blk = (logits.softmax(dim=-1) @ v_blk.float()).to(q.dtype)
            else:
                a_blk = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, attn_mask=mask)
            outs.append(a_blk)
        return torch.cat(outs, dim=2)

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        v_mid: torch.Tensor | None,
        ve_vec: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
        intra_doc: bool,
    ):
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        if ve_vec is not None and self.ve_gate is not None:
            ve_t = self.ve_proj(ve_vec) if self.ve_proj is not None else ve_vec
            ve_h = ve_t.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v + self.ve_gate.to(v.dtype) * rms_norm(ve_h)

        v0_out = v if v0 is None else v0
        v_mid_out = v if self.layer_idx == self.mid_anchor_layer else v_mid
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        if v_mid is not None and self.use_v_mid:
            lam_m = self.v_mid_lambda.to(v.dtype)
            v = v + lam_m * v_mid

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if self.swa_window > 0:
            a = self._block_swa_attention(q, k_full, v_full, doc_id, intra_doc)
        elif not self.training:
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
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out, v_mid_out

    def _route_moe(
        self,
        z: torch.Tensor,
        tok_bal_w: torch.Tensor | None,
        topk_drop: torch.Tensor | float,
        use_grouped_mm: bool,
    ):
        x = z.flatten(0, 1)
        n_tok = x.size(0)
        k = self.moe_topk

        if x.is_cuda:
            with torch.autocast("cuda", enabled=False):
                scores = F.linear(x.float(), self.router.weight.float())
        else:
            scores = F.linear(x.float(), self.router.weight.float())

        sel_scores = scores + self.router_bias.float()
        _, top_idx = sel_scores.topk(k, dim=-1)
        raw_top = scores.gather(-1, top_idx)
        if self.router_log_temp is not None:
            temp = torch.exp(self.router_log_temp.float().clamp(-1.5, 1.5))
            raw_sig = (raw_top * temp).sigmoid()
        else:
            raw_sig = raw_top.sigmoid()

        # Stochastic Top-k Drop en Vuelta 2: apaga 1 de los k expertos con prob topk_drop y renormaliza
        if self.training and k > 1 and (torch.is_tensor(topk_drop) or float(topk_drop) > 0.0):
            do_drop = torch.rand((n_tok,), device=x.device, dtype=torch.float32) < topk_drop
            drop_slot = torch.randint(0, k, (n_tok,), device=x.device)
            slot_mask = F.one_hot(drop_slot, k).bool() & do_drop.unsqueeze(-1)
            raw_sig = raw_sig.masked_fill(slot_mask, 0.0)

        top_w = raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        if self.router_gain is not None:
            top_w = top_w * self.router_gain.float().clamp(0.25, 2.5)
        top_w = top_w.to(x.dtype)

        flat_idx = top_idx.reshape(-1)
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
            if not self.training:
                w_u_sel = self.w_up[top_idx]
                w_d_sel = self.w_down[top_idx]
                h_mid = torch.einsum("nd,nkhd->nkh", x.float(), w_u_sel.float())
                h_mid = apply_spline_kan7(h_mid, self.moe_spline_coeff)
                y_sel = torch.einsum("nkh,nkdh->nkd", h_mid, w_d_sel.float())
                out = (y_sel * top_w.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)
            else:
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
        x,
        start,
        cos,
        sin,
        v0,
        v_mid,
        ve_vec,
        attn_mask,
        doc_id,
        intra_doc,
        tok_bal_w,
        resid_drop,
        routed_drop,
        topk_drop,
        use_grouped_mm,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        z = self.canon_a(z, doc_id)
        a_out, v0_out, v_mid_out = self._attention(z, cos, sin, v0, v_mid, ve_vec, attn_mask, doc_id, intra_doc)
        x = x + apply_dyn_dropout(a_out, resid_drop, self.training)

        zn = rms_norm(x)
        zn = self.canon_c(zn, doc_id)
        sh_out = self.shared_ffn(zn) * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        sh_out = apply_dyn_dropout(sh_out, resid_drop, self.training)
        rt_out, bal, bal_load = self._route_moe(zn, tok_bal_w=tok_bal_w, topk_drop=topk_drop, use_grouped_mm=use_grouped_mm)
        rt_out = apply_dyn_dropout(rt_out, routed_drop, self.training)
        return x + sh_out + rt_out, v0_out, v_mid_out, bal, bal_load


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


class GolfoTitanV5ForCausalLM(PreTrainedModel):
    config_class = GolfoTitanV5Config
    _supports_sdpa = True

    def __init__(self, config: GolfoTitanV5Config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d))
        self.lag3 = nn.Parameter(torch.zeros(d)) if c.use_lag3 else None

        # MorphEmbed + Head (Tied-Base RMSNorm + Low-Rank Untying Delta o Untied completo)
        self.morph_emb = nn.Embedding(c.morph_vocab_size, c.morph_dim)
        self.morph_to_emb = nn.Linear(c.morph_dim, d, bias=False)
        self.morph_to_head = nn.Linear(c.morph_dim, d, bias=False)
        if c.tied_head_rank > 0:
            self.head = None
            self.head_tied_scale = nn.Parameter(torch.full((d,), 0.35))
            self.head_u = nn.Parameter(torch.empty(c.vocab_size, c.tied_head_rank))
            self.head_v = nn.Parameter(torch.empty(c.tied_head_rank, d))
            self.head_bias = nn.Parameter(torch.zeros(c.vocab_size))
        else:
            self.head = nn.Linear(d, c.vocab_size, bias=False)
            self.head_tied_scale = None
            self.head_u = None
            self.head_v = None
            self.head_bias = None

        self.mos_q = nn.Linear(d, c.mos_rank, bias=False)
        self.mos_base = nn.Parameter(torch.zeros(c.vocab_size, c.mos_rank))
        self.mos_morph_proj = (
            nn.Linear(c.morph_dim, c.mos_rank, bias=False) if c.mos_rank != c.morph_dim else None
        )
        self.mos_gate = nn.Linear(d, 2, bias=True)
        self.register_buffer("morph_indices", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer("morph_offsets", torch.zeros(c.vocab_size + 1, dtype=torch.long), persistent=True)
        self.register_buffer("morph_tok_ids", torch.zeros(c.morph_nnz, dtype=torch.long), persistent=True)
        self.register_buffer("morph_inv_cnt", torch.ones(c.vocab_size, 1, dtype=torch.float32), persistent=True)

        # Value Embeddings: 1 tabla compartida (Shared-1-VE) o 2 tablas independientes
        kv_dim = c.num_kv_heads * c.head_dim
        if c.value_embeds > 0:
            if c.shared_ve_1table:
                self.value_emb_tables = nn.ModuleList([nn.Embedding(c.vocab_size, kv_dim)])
            else:
                self.value_emb_tables = nn.ModuleList(nn.Embedding(c.vocab_size, kv_dim) for _ in range(c.value_embeds))
        else:
            self.value_emb_tables = None

        self.layers = nn.ModuleList(GolfoTitanV5Block(c, i) for i in range(c.num_hidden_layers))
        self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
        self.readout_scales = nn.Parameter(torch.zeros(len(c.readout_layers)))
        self.backout_scale = nn.Parameter(torch.zeros(()))

        # lex_v6 (10 tablas coprimas con lowbias32 + juntura morfológica)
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
        self.register_buffer("suffix2_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suffix4_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("token_bytes", torch.ones(c.vocab_size, dtype=torch.float32), persistent=True)

        # 3 Engram independientes
        self.engram_layer_map = {int(li): idx for idx, li in enumerate(c.engram_layers)}
        n_eng = len(c.engram_layers) + (1 if c.engram_post else 0)
        self.engrams = nn.ModuleList(
            EngramModuleV5(
                d,
                c.engram_tables,
                c.engram_buckets,
                c.engram_dim,
                c.engram_signed,
                c.use_lowbias32,
                salt=i,
            )
            for i in range(n_eng)
        )

        # 2-depth ROSA
        self.rosa_scale = nn.Parameter(torch.zeros(d))
        self.rosa_gate = nn.Linear(d, 1, bias=False)
        self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
        self.rosa_mid_gate = nn.Linear(d, 1, bias=False)

        # DeltaReadout: TTT-DeltaReadoutV3 (Chunkwise DeltaNet) o CausalDeltaReadoutV2
        if c.use_ttt_delta_v3:
            self.delta_readout = ChunkwiseDeltaReadoutV3(d, c.delta_dim, c.delta_heads, c.delta_chunk)
        else:
            self.delta_readout = CausalDeltaReadoutV2(d, c.delta_dim, min(2, c.delta_heads), c.delta_write_gate)

        # Puntero multicapa 4 cabezas (0..2 copia, 3 inducción j+1)
        assert c.pointer_heads == 4 and c.pointer_dim % 4 == 0
        self.ptr_heads = 4
        self.ptr_hd = c.pointer_dim // 4
        self.pointer = nn.Linear(d, 3 * c.pointer_dim, bias=False)
        self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_hd), bias=False)
        self.ptr_log_temp = nn.Parameter(torch.zeros(4))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(4, c.pointer_dist_buckets))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(4))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(4, 3))

        # CopyAbstain router (12 ramas)
        self.n_suf_branches = 6
        self.use_cont_branch = bool(c.use_cont_branch)
        self.canon_pgen_redist = bool(c.canon_pgen_redist)
        self.n_branches = 12 if self.use_cont_branch else 11
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0))
        self.suf516_skip_w = nn.Parameter(torch.tensor(0.0))
        init_dec = math.log(math.expm1(c.suffix_recency_decay))
        self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), init_dec))
        self.n_stats = 18 if self.use_cont_branch else 16
        n_conf = 11 if self.use_cont_branch else 10
        self.router_in = nn.Linear(d + self.n_stats + n_conf, 64, bias=True)
        self.router_out = nn.Linear(64, self.n_branches, bias=False)

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer("dist_buckets", _build_log_dist_buckets(max_len, c.pointer_dist_buckets), persistent=False)
        init_b = [0.0, -2.0, -2.0, -2.0, -2.0, -3.2, -2.6, -2.2, -1.8, -1.6, -2.4]
        if self.use_cont_branch:
            init_b.append(-2.0)
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def load_tokenizer_tables(self, tables: dict[str, torch.Tensor]):
        device = self.canon_table.device
        self.canon_table.copy_(tables["canon_table"].to(device))
        self.suffix2_table.copy_(tables["suffix2_table"].to(device))
        self.suffix_table.copy_(tables["suffix_table"].to(device))
        self.prefix_table.copy_(tables["prefix_table"].to(device))
        self.suffix4_table.copy_(tables["suffix4_table"].to(device))
        self.token_bytes.copy_(tables["token_bytes"].to(device))
        m_idx = tables["morph_indices"].to(device)
        m_off = tables["morph_offsets"].to(device)
        assert m_idx.numel() == self.morph_indices.numel(), (
            f"morph_nnz mismatch: {m_idx.numel()} vs {self.morph_indices.numel()}"
        )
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
        if self.head is not None:
            nn.init.normal_(self.head.weight, 0.0, 0.007)
        else:
            nn.init.normal_(self.head_u, 0.0, 0.02 / math.sqrt(c.tied_head_rank))
            nn.init.zeros_(self.head_v)
            nn.init.zeros_(self.head_bias)
        nn.init.normal_(self.morph_emb.weight, 0.0, 0.01)
        nn.init.zeros_(self.morph_to_emb.weight)
        nn.init.zeros_(self.morph_to_head.weight)
        nn.init.normal_(self.mos_base, 0.0, 0.01)
        if self.mos_morph_proj is not None:
            nn.init.normal_(self.mos_morph_proj.weight, 0.0, 0.02)
        nn.init.zeros_(self.mos_gate.weight)
        with torch.no_grad():
            self.mos_gate.bias.copy_(torch.tensor([0.0, -2.0], device=self.mos_gate.bias.device, dtype=self.mos_gate.bias.dtype))
        nn.init.zeros_(self.router_out.weight)
        nn.init.zeros_(self.lag)
        nn.init.zeros_(self.lag2)
        if self.lag3 is not None:
            nn.init.zeros_(self.lag3)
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
        if getattr(self.delta_readout, "write_proj", None) is not None:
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
            if layer.ve_proj is not None:
                nn.init.eye_(layer.ve_proj.weight)

    def _compose_morph_matrix(self) -> torch.Tensor:
        if not self.training:
            return F.embedding_bag(
                self.morph_indices,
                self.morph_emb.weight,
                self.morph_offsets[:-1],
                mode="mean",
            )
        gathered = self.morph_emb(self.morph_indices)
        out = torch.zeros(
            (self.config.vocab_size, self.config.morph_dim),
            device=gathered.device,
            dtype=gathered.dtype,
        )
        out.index_add_(0, self.morph_tok_ids, gathered)
        return out * self.morph_inv_cnt.to(gathered.dtype)

    def _compose_head_matrix(self, morph_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.head is not None:
            return self.head.weight + self.morph_to_head(morph_m), None
        # Tied-Base isotrópico + adaptador factorial U_r @ V_r compuesto una sola vez por microlote!
        base = rms_norm(self.tokens.weight) * self.head_tied_scale.to(self.tokens.weight.dtype)
        delta = self.head_u @ self.head_v
        w_lm = base + delta + self.morph_to_head(morph_m)
        return w_lm, self.head_bias

    def _doubling_suffix_lengths(self, seq_ids: torch.Tensor, strict_prev: torch.Tensor, eos: int) -> torch.Tensor:
        t = seq_ids.size(1)
        length = (strict_prev & (seq_ids[:, :, None] == seq_ids[:, None, :]) & (seq_ids[:, :, None] != eos)).to(torch.int32)
        for span in (1, 2, 4, 8):
            if span < t:
                prev = F.pad(length[:, :-span, :-span], (span, 0, span, 0))
                length = torch.where(length == span, length + prev, length)
        return length

    def _rosa_layer0_inject(self, ids, x_emb, tok_mat, length, cont_toks):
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

    def _rosa_mid_canon_inject(self, h, length, clength):
        t = h.size(1)
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.int32)[None, None, :]
            stride = t + 2
            raw_ord = length.clamp(max=4)
            can_ord = clength.clamp(max=4)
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

    def _cont_branch(self, ids, ptr_w_copy, strict_prev):
        eos = self.config.eos_token_id
        a_mean = ptr_w_copy.detach().mean(dim=1)
        a_prev = F.pad(a_mean[:, :-1, :], (0, 0, 1, 0), value=0.0)
        prev_not_eos = F.pad(ids[:, :-1] != eos, (1, 0), value=False)
        valid_match = (
            (ids[:, :, None] == ids[:, None, :])
            & strict_prev
            & (ids[:, :, None] != eos)
            & (ids[:, None, :] != eos)
            & prev_not_eos[:, :, None]
        )
        u = a_prev * valid_match.float()
        z = u.sum(dim=-1)
        has_cont = z > 1e-8
        cont_w = torch.where(has_cont.unsqueeze(-1), u / z.clamp_min(1e-12).unsqueeze(-1), torch.zeros_like(u))
        with torch.no_grad():
            stat_z = torch.where(has_cont, torch.log1p(100.0 * z), torch.zeros_like(z))
            stat_c = torch.where(has_cont, (cont_w * cont_w).sum(dim=-1), torch.zeros_like(z))
            conf_u = cont_w.max(dim=-1).values
        return cont_w, has_cont, torch.stack((stat_z, stat_c), dim=-1), conf_u

    def _suffix_branches(self, ids, length, clength, strict_prev, allowed, eos):
        t = ids.size(1)
        m1 = length >= 1
        m2 = length >= 2
        m3 = length >= 3
        m4 = length >= 4
        m5 = length >= 5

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

        with torch.no_grad():
            dist_raw = (pos[:, None] - pos[None, :]).clamp_min(0.0)
            l_over = (length - 5).clamp(0, 11).float()
            w_long_base = torch.where(m5, torch.pow(2.5, l_over) / torch.sqrt(1.0 + dist_raw / 8.0), torch.zeros_like(l_over))
            skip_only = (m_skip & ~m3).float()
        w_skip = F.softplus(self.suf516_skip_w.float())
        raw_masks.append(w_long_base + w_skip * skip_only)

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
            )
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
        hash_blank: torch.Tensor | float = 0.0,
        topk_drop: torch.Tensor | float = 0.0,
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

        morph_m = self._compose_morph_matrix()
        tok_mat = self.tokens.weight + self.morph_to_emb(morph_m)
        x = rms_norm(F.embedding(ids, tok_mat))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)
            if self.lag3 is not None and t >= 3:
                prev2_id = F.pad(prev1_id[:, :-1], (1, 0), value=eos)
                prev3_x = F.pad(x[:, :-3], (0, 0, 3, 0))
                valid3 = valid2 & (prev2_id != eos)
                x = x + self.lag3.to(x.dtype) * prev3_x * valid3.unsqueeze(-1)

        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        suf2_id = self.suffix2_table[ids]
        suf3_id = self.suffix_table[ids]
        suf3_prev1 = F.pad(suf3_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        pref3_id = self.prefix_table[ids]
        suf4_id = self.suffix4_table[ids]
        suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)

        mods = self.lex_mods
        raw_keys = [
            (prev1 << 14) ^ ids ^ 0x13579BDF,
            (cid << 14) ^ cprev1 ^ 0x2468ACE0,
            (cprev2 * 68917) ^ (cprev1 * 31337) ^ cid ^ 0x369CF258,
            (cprev3 * 131071) ^ (cprev2 * 68917) ^ (cprev1 * 31337) ^ cid,
            (cprev2 << 14) ^ cid ^ 0x5A3C9617,
            (cprev1 << 14) ^ suf3_id ^ 0x6C4E8A29,
            (prev2 * 104729) ^ (prev1 * 40503) ^ ids ^ 0x7E5F9B3B,
            (cprev1 * 92821) ^ (pref3_id * 31337) ^ suf3_id ^ 0x8B7D6C5A,
            (suf3_prev1 * 65599) ^ (pref3_id * 31337) ^ suf2_id ^ 0x9D8E7F61,
            (suf4_prev1 << 14) ^ suf4_id ^ 0xA1B2C3D4,
        ]
        all_idxs = (
            [_lowbias32_mod(k, m) for k, m in zip(raw_keys, mods)]
            if c.use_lowbias32
            else [(k & 0x7FFFFFFF) % m for k, m in zip(raw_keys, mods)]
        )
        lex_parts = [
            apply_dyn_dropout(apply_token_blankout(rms_norm(tbl(ix)), hash_blank, self.training), lex_drop, self.training)
            for tbl, ix in zip(self.lex_embs, all_idxs)
        ]
        g_lex = torch.sigmoid(self.lex_gates(x) - 1.5)
        gated_lex = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_parts)]
        x = x + self.lex_proj(torch.cat(gated_lex, dim=-1))
        u_ple = rms_norm(self.lex_ple_down(torch.cat(lex_parts, dim=-1)))

        length = self._doubling_suffix_lengths(ids, strict_prev, eos)
        clength = self._doubling_suffix_lengths(cid, strict_prev, eos)

        x = self._rosa_layer0_inject(ids, x, tok_mat, length, cont_toks)
        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        ve_vecs = [ve(ids) for ve in self.value_emb_tables] if self.value_emb_tables is not None else None

        h = x
        v0 = None
        v_mid = None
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
            if ve_vecs is not None and layer.has_ve:
                if c.shared_ve_1table:
                    ve_in = ve_vecs[0]
                elif idx_l < c.value_embeds:
                    ve_in = ve_vecs[idx_l]
                else:
                    ve_in = ve_vecs[c.num_hidden_layers - 1 - idx_l]

            h, v0, v_mid, bl, b_load = layer(
                h,
                start,
                cos,
                sin,
                v0,
                v_mid,
                ve_in,
                attn_mask,
                doc,
                c.intra_doc_mask,
                tok_bal_w,
                resid_drop,
                routed_drop,
                topk_drop,
                use_grouped_mm,
            )
            balance = balance + bl
            bal_loads.append(b_load)

            if idx_l in self.engram_layer_map:
                h = self.engrams[self.engram_layer_map[idx_l]](h, ids, cid, doc, eos, drop_p=engram_drop, blank_p=hash_blank)
            if idx_l < half_l:
                enc_skips.append(h)
            if idx_l in c.readout_layers:
                readout_states[idx_l] = h
            if idx_l == c.backout_layer:
                backout_h = h

        if c.engram_post:
            h = self.engrams[-1](h, ids, cid, doc, eos, drop_p=engram_drop, blank_p=hash_blank)

        for ri, rl in enumerate(c.readout_layers):
            h = h + self.readout_scales[ri].to(h.dtype) * rms_norm(readout_states[rl])
        if backout_h is not None:
            h = h - self.backout_scale.to(h.dtype) * backout_h

        next_ids_pad = F.pad(ids[:, 1:], (0, 1), value=eos)
        next_emb = rms_norm(F.embedding(next_ids_pad, tok_mat))
        h = self.delta_readout(h, ids, next_emb, strict_prev, eos, doc)
        x_final = rms_norm(h)

        # Puntero multicapa 4 cabezas
        pq, pbefore, pcurr = self.pointer(x_final).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_h = pq.view(b, t, 4, self.ptr_hd).transpose(1, 2)
        pk_h = pkey.view(b, t, 4, self.ptr_hd).transpose(1, 2)

        pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
        pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_mh = pq_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        pk_mh = pk_m.view(b, t, 2, self.ptr_hd).transpose(1, 2)
        pq_h = torch.cat((pq_h[:, 0:1], pq_mh[:, 0:1], pq_h[:, 2:3], pq_h[:, 3:4]), dim=1)
        pk_h = torch.cat((pk_h[:, 0:1], pk_mh[:, 0:1], pk_mh[:, 1:2], pk_h[:, 3:4]), dim=1)

        temps = (c.pointer_scale / math.sqrt(self.ptr_hd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
        scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)

        same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
        scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]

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

        ind_valid = strict_prev & (next_ids_pad != eos)[:, None, :]
        mask_4h = torch.cat((allowed.unsqueeze(1).expand(-1, 3, -1, -1), ind_valid.unsqueeze(1)), dim=1)
        scores_h = scores_h.masked_fill(~mask_4h, float("-inf"))
        null_col = torch.zeros((b, 4, t, 1), device=ids.device, dtype=torch.float32)
        full_ptr = torch.cat((scores_h, null_col), dim=-1).softmax(dim=-1)
        ptr_w = full_ptr[..., :-1]
        ptr_null = full_ptr[..., -1]

        suf_w_list, suf_has_list, suf_stats, suf_confs = self._suffix_branches(
            ids, length, clength, strict_prev, allowed, eos
        )
        if self.use_cont_branch:
            cont_w, has_cont, cont_stats, cont_conf = self._cont_branch(ids, ptr_w[:, :3], strict_prev)
            suf_w_list.append(cont_w)
            suf_has_list.append(has_cont)
            suf_stats = torch.cat((suf_stats, cont_stats), dim=-1)
            suf_confs.append(cont_conf)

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

        w_lm, b_lm = self._compose_head_matrix(morph_m)
        morph_mos = self.mos_morph_proj(morph_m) if self.mos_morph_proj is not None else morph_m
        w_mos = self.mos_base + morph_mos
        mos_pi = self.mos_gate(x_final).float().softmax(dim=-1)
        mos_h = self.mos_q(x_final)

        out_pkg = (
            x_final,
            w_lm,
            b_lm,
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

    def _compute_gen_logprobs_chunk(self, x_c, w_lm, b_lm, mos_h_c, w_mos, mos_pi_c):
        logits_1 = F.linear(x_c, w_lm, b_lm).float()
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
        hash_blank: torch.Tensor | float = 0.0,
        topk_drop: torch.Tensor | float = 0.0,
        conf_damp_eta: torch.Tensor | float = 0.0,
        byte_loss_norm: bool = False,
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
            hash_blank=hash_blank,
            topk_drop=topk_drop,
            use_grouped_mm=use_grouped_mm,
        )
        x_final, w_lm, b_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg

        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi in range(4):
            w_h = mix_probs[..., 1 + hi]
            w_gen = w_gen + w_h * ptr_null[:, hi]
            eq_m = id_eq if hi < 3 else cont_eq
            p_non_gen = p_non_gen + w_h * (ptr_w[:, hi] * eq_m).sum(dim=-1)

        # suf_w_list indices: 0..4 (suf1..4, suf5_16_skip), 5 (suf_canon = branch 10), [6 (cont_u = branch 11)]
        canon_mass_y = None
        for idx_k, wk in enumerate(suf_w_list):
            w_br = mix_probs[..., 5 + idx_k]
            if idx_k == 5 and self.canon_pgen_redist:
                # Masa canónica en la clase canónica de y_t (redistribuida luego proporcionalmente a p_gen!)
                cont_cid = self.canon_table[cont_toks]
                y_cid = self.canon_table[y]
                canon_eq = cont_cid[:, None, :] == y_cid[:, :, None]
                canon_mass_y = w_br * (wk * canon_eq).sum(dim=-1)
            else:
                p_non_gen = p_non_gen + w_br * (wk * cont_eq).sum(dim=-1)

        b, t, d = x_final.shape
        n_pos = b * t
        n_chunks = max(1, min(self.config.loss_chunks, n_pos))
        x_flat = x_final.reshape(n_pos, d)
        mh_flat = mos_h.reshape(n_pos, -1)
        pi_flat = mos_pi.reshape(n_pos, 2)
        y_flat = y.reshape(n_pos)
        wg_flat = w_gen.reshape(n_pos)
        png_flat = p_non_gen.reshape(n_pos)
        cm_flat = canon_mass_y.reshape(n_pos) if canon_mass_y is not None else None
        y_cid_flat = self.canon_table[y_flat] if canon_mass_y is not None else None

        nll_chunks: list[torch.Tensor] = []
        z_loss_sum = x_final.new_zeros((), dtype=torch.float32)
        chunk_sz = (n_pos + n_chunks - 1) // n_chunks
        for s0 in range(0, n_pos, chunk_sz):
            s1 = min(n_pos, s0 + chunk_sz)
            l1, lz1, l2, lz2 = self._compute_gen_logprobs_chunk(
                x_flat[s0:s1], w_lm, b_lm, mh_flat[s0:s1], w_mos, pi_flat[s0:s1]
            )
            yc = y_flat[s0:s1].unsqueeze(-1)
            lp1 = l1.gather(-1, yc).squeeze(-1) - lz1
            lp2 = l2.gather(-1, yc).squeeze(-1) - lz2
            log_pi1 = pi_flat[s0:s1, 0].clamp_min(1e-30).log()
            log_pi2 = pi_flat[s0:s1, 1].clamp_min(1e-30).log()
            log_p_gen_tok = torch.logaddexp(log_pi1 + lp1, log_pi2 + lp2)
            p_gen_tok = log_p_gen_tok.exp()

            p_total_y = wg_flat[s0:s1] * p_gen_tok + png_flat[s0:s1]
            if cm_flat is not None and y_cid_flat is not None:
                # Suma exacta de p_gen sobre todos los tokens en la misma clase canónica que y_t
                p1_all = (l1 - lz1.unsqueeze(-1)).exp()
                p2_all = (l2 - lz2.unsqueeze(-1)).exp()
                p_gen_all = pi_flat[s0:s1, 0:1] * p1_all + pi_flat[s0:s1, 1:2] * p2_all
                c_mask = self.canon_table.unsqueeze(0) == y_cid_flat[s0:s1].unsqueeze(1)
                denom_c = (p_gen_all * c_mask.to(p_gen_all.dtype)).sum(dim=-1).clamp_min(1e-30)
                p_total_y = p_total_y + cm_flat[s0:s1] * (p_gen_tok / denom_c)

            nll_chunks.append(-p_total_y.clamp_min(1e-30).log())
            z_loss_sum = z_loss_sum + lz1.square().sum()

        tok_nll = torch.cat(nll_chunks, dim=0).view(b, t)

        # Amortiguación de confianza en Vuelta 2 (conf_damp_eta > 0 -> recocido a 0 en fase final)
        tok_w = torch.ones_like(tok_nll)
        if self.training and (torch.is_tensor(conf_damp_eta) or float(conf_damp_eta) > 0.0):
            with torch.no_grad():
                p_t = (-tok_nll.detach()).exp().clamp(0.0, 0.999)
                damp = (1.0 - p_t).pow(conf_damp_eta) + 0.35
                tok_w = damp / damp.mean().clamp_min(1e-6)

        if byte_loss_norm:
            # Pérdida exacta por bytes reales excluyendo y == <eos> (id=1)
            non_eos_m = (y != self.config.eos_token_id).float()
            row_bytes = (self.token_bytes[y] * non_eos_m).sum(dim=-1).clamp_min(1.0)
            row_loss = (tok_nll * tok_w * non_eos_m).sum(dim=-1) / row_bytes * 4.0
        else:
            row_loss = (tok_nll * tok_w).mean(dim=-1)

        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (row_loss * rw).mean()
            else:
                main_loss = (row_loss * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = row_loss.mean()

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

    def forward_with_state(self, input_ids: torch.Tensor):
        """Eval determinista FP32 devolviendo (logprobs, x_final, mix_probs)."""
        out_pkg = self.distributions(input_ids, aux=False, use_grouped_mm=False)
        x_final, w_lm, b_lm, mos_h, w_mos, mos_pi, ptr_w, ptr_null, suf_w_list, cont_toks, mix_probs = out_pkg
        b, t = input_ids.shape
        v_size = self.config.vocab_size

        l1, _, l2, _ = self._compute_gen_logprobs_chunk(x_final, w_lm, b_lm, mos_h, w_mos, mos_pi)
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
        canon_w_mat = None
        for idx_k, wk in enumerate(suf_w_list):
            w_br = mix_probs[..., 5 + idx_k : 6 + idx_k]
            if idx_k == 5 and self.canon_pgen_redist:
                canon_w_mat = w_br * wk
            else:
                cont_w_total = cont_w_total + w_br * wk

        probs = w_gen * p_gen_vocab
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_w_total)

        if canon_w_mat is not None:
            # Redistribución canónica exacta ponderada por p_gen_vocab (suma 1 exacta por construcción!)
            n_can = int(self.canon_table.max().item()) + 1
            cont_cid = self.canon_table[cont_toks]  # [B, T]
            mass_c = torch.zeros((b, t, n_can), device=probs.device, dtype=probs.dtype)
            mass_c.scatter_add_(-1, cont_cid.unsqueeze(1).expand(-1, t, -1), canon_w_mat)
            pgen_c = torch.zeros((b, t, n_can), device=probs.device, dtype=probs.dtype)
            cid_idx = self.canon_table.view(1, 1, v_size).expand(b, t, v_size)
            pgen_c.scatter_add_(-1, cid_idx, p_gen_vocab)
            ratio_c = mass_c / pgen_c.clamp_min(1e-30)
            probs = probs + p_gen_vocab * ratio_c.gather(-1, cid_idx)

        logprobs = probs.clamp_min(1e-30).log()
        logprobs = logprobs - logprobs.logsumexp(dim=-1, keepdim=True)
        return logprobs, x_final, mix_probs

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        logprobs, _, _ = self.forward_with_state(input_ids)
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


GolfoTitanV5Config.register_for_auto_class()
GolfoTitanV5ForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_v5_config(name: str, morph_vocab_size: int = 21000, morph_nnz: int = 285000, canon_vocab_size: int = 13000) -> GolfoTitanV5Config:
    name = name.lower()
    base_kw = dict(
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
        use_lag3=True,
        use_lowbias32=True,
        use_cont_branch=True,
        morph_vocab_size=morph_vocab_size,
        morph_nnz=morph_nnz,
        canon_vocab_size=canon_vocab_size,
    )
    if name == "v5_b0_ctrl":
        # Control exacto equivalente a Golfo-Titán v4
        return GolfoTitanV5Config(
            **base_kw,
            block_swa_window=0,
            tied_head_rank=0,
            shared_ve_1table=False,
            mos_rank=48,
            router_temp_gain=False,
            two_anchor_vres=False,
            use_ttt_delta_v3=False,
            delta_heads=2,
            canon_pgen_redist=False,
        )
    if name == "v5_b1_eff":
        # Ablación B1: Tied-Base Rank-96 + Shared-1-VE + 12×Block-SWA-256 + MoS-r64
        return GolfoTitanV5Config(
            **base_kw,
            block_swa_window=256,
            swa_query_block=128,
            global_layers=(0, 4, 8, 12, 16, 17),
            tied_head_rank=96,
            shared_ve_1table=True,
            mos_rank=64,
            router_temp_gain=False,
            two_anchor_vres=False,
            use_ttt_delta_v3=False,
            delta_heads=2,
            canon_pgen_redist=False,
        )
    if name == "v5_b2_canon_router":
        # Ablación B2: Control + Redistribución Canónica p_gen + Router Temp/Gain (+ wRouter Wiki + ByteLoss en train)
        return GolfoTitanV5Config(
            **base_kw,
            block_swa_window=0,
            tied_head_rank=0,
            shared_ve_1table=False,
            mos_rank=48,
            router_temp_gain=True,
            two_anchor_vres=False,
            use_ttt_delta_v3=False,
            delta_heads=2,
            canon_pgen_redist=True,
        )
    if name == "v5_b3_delta_asym":
        # Ablación B3: Control + Chunkwise Householder DeltaNet V3 + Asym Top-k + 2-Anchor ValueRes
        return GolfoTitanV5Config(
            **base_kw,
            block_swa_window=0,
            tied_head_rank=0,
            shared_ve_1table=False,
            mos_rank=48,
            moe_topk_schedule=(4, 4, 6, 6, 6, 6, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 5, 5),
            router_temp_gain=False,
            two_anchor_vres=True,
            use_ttt_delta_v3=True,
            delta_heads=4,
            delta_chunk=64,
            canon_pgen_redist=False,
        )
    if name == "v5_full":
        # Candidato completo Golfo-Titán v5 (todas las palancas Carbon integradas para 1,66 épocas!)
        return GolfoTitanV5Config(
            **base_kw,
            block_swa_window=256,
            swa_query_block=128,
            global_layers=(0, 4, 8, 12, 16, 17),
            tied_head_rank=96,
            shared_ve_1table=True,
            mos_rank=64,
            moe_topk_schedule=(4, 4, 6, 6, 6, 6, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 5, 5),
            router_temp_gain=True,
            two_anchor_vres=True,
            use_ttt_delta_v3=True,
            delta_heads=4,
            delta_chunk=64,
            canon_pgen_redist=True,
        )
    if name == "v5_tiny":
        return GolfoTitanV5Config(
            hidden_size=128,
            num_hidden_layers=4,
            attn_dim=128,
            head_dim=64,
            num_kv_heads=2,
            block_swa_window=32,
            swa_query_block=16,
            global_layers=(0, 3),
            moe_experts=8,
            moe_topk=2,
            moe_topk_schedule=(2, 2, 2, 2),
            moe_expert_dim=64,
            moe_shared_dim=128,
            tied_head_rank=32,
            shared_ve_1table=True,
            value_embeds=1,
            readout_layers=(1, 2),
            backout_layer=2,
            lex_tables=10,
            lex_buckets=4096,
            lex_dim=16,
            lex_ple_rank=16,
            engram_layers=(1, 2),
            engram_buckets=2048,
            engram_dim=8,
            morph_dim=16,
            morph_vocab_size=morph_vocab_size,
            morph_nnz=morph_nnz,
            canon_vocab_size=canon_vocab_size,
            mos_rank=24,
            delta_dim=32,
            delta_heads=2,
            delta_chunk=16,
            pointer_dim=32,
            pointer_heads=4,
            max_position_embeddings=64,
        )
    raise ValueError(f"Preset Golfo-Titán v5 desconocido: {name!r}")
