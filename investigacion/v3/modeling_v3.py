"""GolfoTitanLM (v3): arquitectura autocontenida compatible con Hugging Face y lm-eval 0.4.13.

Sintetiza las cuatro rondas de diseño, auditoría cruzada y evidencia empírica
(GPT-6.3 Astra + Mistral 5 Flash + Grok 4.7 + pruebas GB10) para atacar la barrera sub-0,92
en Minigolfo (<= 3e17 FLOPs, max_length=1000, prefix_token_id=1, eval FP32).

Innovaciones integradas:
1. Atención híbrida Sliding-Window (W=256) + Global (T=1000) por bloques de consultas (block=128):
   libera ~14-18 PF reales de SDPA para financiar entrada plena (d=320/640), Post-Engram y MoS-r64.
2. Composición sub-léxica FastText Char-Ngram (k=2,3,4 sobre UTF-8 estricto, 0 matmuls) que comparte
   morfología entre los 16.384 tokens (clave para los 727 tokens exclusivos de EU y clíticos CA/GL/ES).
3. Memoria léxica L0 doble-hash lowbias32 (hasta 512k/1M cubetas en 2g/3g aprovechando 113 GiB) +
   4 tablas morfológicas directas sin colisiones (suf2/3/4/pre3) + frontera prev_suf3⊕cur_pre3 + PLE-32.
4. DeepSeek Engram post-backbone (context-gating coseno + Conv1d causal SiLU justo antes de lm_head)
   con tablas dedicadas para inyectar conocimiento idiomático/morfológico al espacio de logits.
5. Puntero compacto multicapa (3*d*p) dividido en 2 cabezas de copia literal (x_j) + 2 cabezas de
   Continuous Neural Cache (predicen x_{j+1} por similitud de estado oculto aunque x_t != x_j!).
6. Salida unificada de 13 ramas: Mixture-of-Softmaxes residual (gen_full + gen_mos r=64 vía Triton CE)
   + 2 punteros + 2 cache continuos + 5 sufijos con descuento v5 + continuidad u[t,j] + sufijos canónicos.

Atribuciones Apache-2.0: Cauce Léxico (@EduardGilM), Pícaro v2 (@ArthurOstapenko),
Generación del 27 / Diego / Machado / Alberti v2 (@Iznardo), Engram-MoE (@hsilvosa),
Stack2 AdEMAMix (@DAG00DAG33), Cauce-MoE (@maarcoscuesta18), Brétema (@rubenfb23), @Jamarlli.

Sin dependencias del entrenador: este fichero se copia junto al checkpoint HF exportado.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class TitanConfig(PretrainedConfig):
    model_type = "golfo_titan_v3"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 320,
        embed_dim: int = 0,  # 0 => entrada plena V*d; >0 => factorizada V*r -> d (mutuamente excluyente con shared_emb_cols)
        shared_emb_cols: int = 0,  # >0 => comparte las primeras `s` cols de head.weight + (d-s) privadas (rango pleno d!)
        num_hidden_layers: int = 12,
        attn_dim: int = 256,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        sdpa_query_block: int = 128,
        sdpa_window: int = 256,  # 0 => todo global; >0 => ventana local W si layer_windows está vacío
        global_attn_layers: tuple[int, ...] = (2, 5, 8, 11),
        layer_windows: tuple[int, ...] = (),  # si no vacío (len=L): ventana exacta por capa (0=global, 128, 256...)
        # MoE (pesos 3D contiguos + Spline-KAN7 compartida + sigmoid top-k normalizado)
        moe_layers: tuple[int, ...] = tuple(range(12)),
        moe_experts: int = 64,
        moe_topk: int = 3,
        moe_shared_dim: int = 384,
        moe_shared_gate: bool = True,
        moe_expert_dim: int = 256,
        moe_spline_experts: bool = True,
        moe_aux_weight: float = 0.005,
        moe_bias_balance: bool = True,
        # Tronco
        canon_conv: bool = True,
        canon_kernel: int = 4,
        lag2: bool = True,
        xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_skips: bool = True,
        attnres_final: bool = False,
        intra_doc_mask: bool = True,
        # Char-Ngram FastText sub-léxico (0 matmuls)
        use_char_ngrams: bool = True,
        char_buckets: int = 16384,
        char_dim: int = 32,
        max_char_ngrams: int = 12,
        # Memoria léxica L0 doble-hash lowbias32 + 4 tablas morfológicas directas + PLE
        lex_buckets_2g: int = 262144,   # cubetas por mitad para 2g (raw2, canon2, cprev1+suf3, prev_suf3+pre3)
        lex_buckets_3g: int = 262144,   # cubetas por mitad para 3g/skip (canon3, raw3, canon_skip2)
        lex_buckets_4g: int = 65536,    # cubetas por mitad para 4g canónico
        lex_half_dim: int = 16,
        use_morph_tables: bool = True,
        suf2_buckets: int = 999,
        suf3_buckets: int = 3358,
        suf4_buckets: int = 7163,
        pre3_buckets: int = 3273,
        lex_ple_rank: int = 32,
        # DeepSeek Engram post-backbone (context-gated + causal Conv1d justo antes de lm_head)
        use_post_engram: bool = True,
        post_engram_buckets_2g: int = 262144,
        post_engram_buckets_3g: int = 262144,
        post_engram_dim: int = 24,  # 8 tablas × 24 = 192 canales
        # ROSA 2 profundidades
        rosa_layer0: bool = True,
        rosa_canon_fallback: bool = True,
        rosa_mid_canon: bool = True,
        # Puntero + Continuous Neural Cache + MoS residual r=64 + sufijos v5 + u[t,j] + canónicos
        pointer: int = 128,
        pointer_heads: int = 4,
        cache_heads: int = 2,       # cuántas de las 4 cabezas predicen x_{j+1} (Continuous Cache) en vez de x_j
        pointer_multilayer: bool = True,
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_dist_buckets: int = 32,
        mos_rank: int = 64,         # 0 => sin MoS; >0 => rama generativa residual d->r->V (exact MoS vía Triton CE!)
        use_cont_branch: bool = True,
        use_canon_suffix_branch: bool = True,
        suffix_discount_v5: bool = True,
        # Calibración y regularización
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Campos estándar HF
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
        self.embed_dim = embed_dim
        self.shared_emb_cols = shared_emb_cols
        self.num_hidden_layers = num_hidden_layers
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        eff_a = attn_dim if attn_dim > 0 else hidden_size
        self.num_attention_heads = eff_a // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.sdpa_query_block = sdpa_query_block
        self.sdpa_window = sdpa_window
        self.global_attn_layers = tuple(int(i) for i in global_attn_layers)
        if layer_windows:
            if len(layer_windows) != num_hidden_layers:
                raise ValueError(f"layer_windows len ({len(layer_windows)}) != num_hidden_layers ({num_hidden_layers})")
            self.layer_windows = tuple(int(w) for w in layer_windows)
        else:
            gset = set(self.global_attn_layers)
            self.layer_windows = tuple(0 if (sdpa_window <= 0 or i in gset) else int(sdpa_window) for i in range(num_hidden_layers))
        self.moe_layers = tuple(int(i) for i in moe_layers)
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_shared_dim = moe_shared_dim
        self.moe_shared_gate = moe_shared_gate
        self.moe_expert_dim = moe_expert_dim
        self.moe_spline_experts = moe_spline_experts
        self.moe_aux_weight = moe_aux_weight
        self.moe_bias_balance = moe_bias_balance
        self.canon_conv = canon_conv
        self.canon_kernel = canon_kernel
        self.lag2 = lag2
        self.xsa = xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_skips = unet_skips
        self.attnres_final = attnres_final
        self.intra_doc_mask = intra_doc_mask
        self.use_char_ngrams = use_char_ngrams
        self.char_buckets = char_buckets
        self.char_dim = char_dim
        self.max_char_ngrams = max_char_ngrams
        self.lex_buckets_2g = lex_buckets_2g
        self.lex_buckets_3g = lex_buckets_3g
        self.lex_buckets_4g = lex_buckets_4g
        self.lex_half_dim = lex_half_dim
        self.use_morph_tables = use_morph_tables
        self.suf2_buckets = suf2_buckets
        self.suf3_buckets = suf3_buckets
        self.suf4_buckets = suf4_buckets
        self.pre3_buckets = pre3_buckets
        self.lex_ple_rank = lex_ple_rank
        self.use_post_engram = use_post_engram
        self.post_engram_buckets_2g = post_engram_buckets_2g
        self.post_engram_buckets_3g = post_engram_buckets_3g
        self.post_engram_dim = post_engram_dim
        self.rosa_layer0 = rosa_layer0
        self.rosa_canon_fallback = rosa_canon_fallback
        self.rosa_mid_canon = rosa_mid_canon
        self.pointer = pointer
        self.pointer_heads = pointer_heads
        self.cache_heads = cache_heads
        self.pointer_multilayer = pointer_multilayer
        self.pointer_scale = pointer_scale
        self.pointer_null_key = pointer_null_key
        self.pointer_dist_buckets = pointer_dist_buckets
        self.mos_rank = mos_rank
        self.use_cont_branch = use_cont_branch
        self.use_canon_suffix_branch = use_canon_suffix_branch
        self.suffix_discount_v5 = suffix_discount_v5
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    a, b, c, d, e, f, g, h_, i = coeff.float().unbind(0)
    z = x.float()
    y = z * (a + b * z.relu() + c * (-z).relu())
    y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
    y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
    y = y + h_ * (z - 3.0).relu().square() + i * (-z - 3.0).relu().square()
    return y.to(x.dtype)


def _init_spline7(h: int) -> nn.Parameter:
    init = torch.zeros((9, h), dtype=torch.float32)
    init[1] = 1.0
    return nn.Parameter(init)


_U32 = 0xFFFFFFFF
_SEED_A = 0x243F6A88
_SEED_B = 0x85A308D3
_SEED_C = 0x13198A2E
_SEED_D = 0x03707344


def _lowbias32(x: torch.Tensor) -> torch.Tensor:
    x = x & _U32
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & _U32
    x = ((x ^ (x >> 15)) * 0x846CA68B) & _U32
    return (x ^ (x >> 16)) & _U32


def _hash_pair(a: torch.Tensor, b: torch.Tensor, seed: int, mod: int) -> torch.Tensor:
    return _lowbias32(((a << 14) | (b & 0x3FFF)) ^ seed) % mod


def _hash_seq(parts: tuple[torch.Tensor, ...], seed: int, mod: int) -> torch.Tensor:
    h = _lowbias32(parts[0] ^ seed)
    for idx, p in enumerate(parts[1:], 1):
        h = _lowbias32(h ^ (p + idx * 0x9E3779B9))
    return h % mod


class CausalCanonConv(nn.Module):
    def __init__(self, d: int, k: int = 4, init_identity: bool = True):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        if init_identity:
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
            same_doc = F.pad(doc_id[:, off:] == doc_id[:, :-off], (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class PostEngramModule(nn.Module):
    """DeepSeek Engram post-backbone: tablas dedicadas 2g/3g/skip (doble hash) + context-gating + Conv1d causal."""

    def __init__(self, d: int, b2: int, b3: int, edim: int, eos_id: int = 1):
        super().__init__()
        self.d = d
        self.b2 = b2
        self.b3 = b3
        self.eos_id = eos_id
        # 8 tablas: raw2×2, canon2×2, canon3×2, canon_skip2×2
        self.mods = (b2, b2, b2, b2, b3, b3, b3, b3)
        self.embs = nn.ModuleList(nn.Embedding(m, edim) for m in self.mods)
        cat_d = 8 * edim
        self.w_k = nn.Linear(cat_d, d, bias=False)
        self.w_v = nn.Linear(cat_d, d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.dw_conv = CausalCanonConv(d, k=4, init_identity=False)

    def forward(self, h: torch.Tensor, ids: torch.Tensor, cid: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        eos = self.eos_id
        t = ids.size(1)
        not_eos = ids != eos
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos)
        v2 = not_eos & (prev1 != eos)
        if t > 0:
            v2[:, 0] = False
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos)
        v3 = v2 & (prev2 != eos)
        if t > 1:
            v3[:, :2] = False
        else:
            v3.zero_()

        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos)
        m2 = v2.unsqueeze(-1).to(h.dtype)
        m3 = v3.unsqueeze(-1).to(h.dtype)

        feats = [
            self.embs[0](_hash_pair(prev1, ids, _SEED_C, self.b2)).to(h.dtype) * m2,
            self.embs[1](_hash_pair(prev1, ids, _SEED_D, self.b2)).to(h.dtype) * m2,
            self.embs[2](_hash_pair(cprev1, cid, _SEED_C, self.b2)).to(h.dtype) * m2,
            self.embs[3](_hash_pair(cprev1, cid, _SEED_D, self.b2)).to(h.dtype) * m2,
            self.embs[4](_hash_seq((cprev2, cprev1, cid), _SEED_C, self.b3)).to(h.dtype) * m3,
            self.embs[5](_hash_seq((cprev2, cprev1, cid), _SEED_D, self.b3)).to(h.dtype) * m3,
            self.embs[6](_hash_pair(cprev2, cid, _SEED_C, self.b3)).to(h.dtype) * m3,
            self.embs[7](_hash_pair(cprev2, cid, _SEED_D, self.b3)).to(h.dtype) * m3,
        ]
        e_cat = rms_norm(torch.cat(feats, dim=-1))
        k_t = self.w_k(e_cat)
        v_t = self.w_v(e_cat)
        dot = (rms_norm(h).float() * rms_norm(k_t).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(h.dtype)
        gv = alpha * v_t
        gv = gv + F.silu(self.dw_conv(gv, doc_id))
        return h + gv * m2


class SharedSplineFFN(nn.Module):
    def __init__(self, d: int, h: int, use_gate: bool = False):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.spline_coeff = _init_spline7(h)
        self.shared_gate = nn.Linear(d, 1, bias=False) if use_gate else None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.down(apply_spline_kan7(self.up(z), self.spline_coeff))
        if self.shared_gate is not None:
            out = out * (2.0 * torch.sigmoid(self.shared_gate(z)))
        return out


def _grouped_mm_fn():
    if hasattr(F, "grouped_mm"):
        return F.grouped_mm
    if hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm
    return None


def _moe_dispatch_fallback(
    sorted_x: torch.Tensor,
    load: torch.Tensor,
    d: int,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    expert_spline: torch.Tensor | None,
) -> torch.Tensor:
    chunks = sorted_x.split(load.tolist())
    outs = []
    for ei, tc in enumerate(chunks):
        if tc.numel() == 0:
            outs.append(tc.new_empty((0, d)))
        else:
            hm = F.linear(tc, w_up[ei].to(tc.dtype))
            if expert_spline is not None:
                hm = apply_spline_kan7(hm, expert_spline)
            else:
                hm = F.relu(hm).square()
            outs.append(F.linear(hm, w_down[ei].to(tc.dtype)))
    return torch.cat(outs, dim=0)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _moe_dispatch_fallback = torch.compiler.disable(_moe_dispatch_fallback)


def _moe_dispatch(
    flat_x: torch.Tensor,
    flat_idx: torch.Tensor,
    flat_w: torch.Tensor,
    n_tok: int,
    k: int,
    n_experts: int,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    expert_spline: torch.Tensor | None,
    force_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    load = torch.zeros(n_experts, device=flat_idx.device, dtype=torch.int64)
    load.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int64))
    order = flat_idx.argsort(stable=True)
    sorted_x = flat_x[order]
    d = flat_x.size(-1)

    gmm = _grouped_mm_fn()
    use_bf16_gmm = (
        not force_fallback
        and gmm is not None
        and sorted_x.is_cuda
        and (sorted_x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
    )
    if use_bf16_gmm:
        offs = load.cumsum(0, dtype=torch.int32)
        sx = sorted_x.bfloat16()
        wu = w_up.bfloat16()
        wd = w_down.bfloat16()
        h_mid = gmm(sx, wu.transpose(-1, -2), offs=offs)
        if expert_spline is not None:
            h_mid = apply_spline_kan7(h_mid, expert_spline).bfloat16()
        else:
            h_mid = F.relu(h_mid).square().bfloat16()
        sorted_y = gmm(h_mid, wd.transpose(-1, -2), offs=offs).to(flat_x.dtype)
    else:
        sorted_y = _moe_dispatch_fallback(sorted_x, load, d, w_up, w_down, expert_spline)

    unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
    weighted = unsorted * flat_w[:, None]
    out = weighted.view(n_tok, k, d).sum(dim=1) if k > 1 else weighted
    return out, load


class TitanBlock(nn.Module):
    def __init__(self, c: TitanConfig, layer_idx: int):
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.attn_dim = c.attn_dim if c.attn_dim > 0 else d
        self.head_dim = c.head_dim
        self.heads = self.attn_dim // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        self.sdpa_query_block = c.sdpa_query_block
        self.sdpa_window = int(c.layer_windows[layer_idx])
        self.is_global_attn = self.sdpa_window <= 0
        self._force_fallback_moe = False
        assert self.heads % self.kv_heads == 0

        self.xsa = c.xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.qkv = nn.Linear(d, self.attn_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.attn_dim, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        self.canon_a = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None

        self.is_moe = layer_idx in set(c.moe_layers)
        self.moe_experts = c.moe_experts
        self.moe_topk = c.moe_topk
        self.moe_bias_balance = c.moe_bias_balance
        self.shared_ffn = SharedSplineFFN(d, c.moe_shared_dim, use_gate=(self.is_moe and c.moe_shared_gate))
        if self.is_moe:
            self.router = nn.Linear(d, c.moe_experts, bias=False)
            if c.moe_bias_balance:
                self.register_buffer("router_bias", torch.zeros(c.moe_experts, dtype=torch.float32))
                self.register_buffer("load_accum", torch.zeros(c.moe_experts, dtype=torch.float32), persistent=False)
            self.w_up = nn.Parameter(torch.empty(c.moe_experts, c.moe_expert_dim, d))
            self.w_down = nn.Parameter(torch.empty(c.moe_experts, d, c.moe_expert_dim))
            self.expert_spline_coeff = _init_spline7(c.moe_expert_dim) if c.moe_spline_experts else None
        else:
            self.router = None
            self.w_up = None
            self.w_down = None
            self.expert_spline_coeff = None

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = z.shape
        q, k, v = self.qkv(z).split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        v_local = v
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v_mix = (1.0 - lam) * v + lam * v0
        else:
            v_mix = v

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v_mix.repeat_interleave(rep, dim=1)
            v_xsa = v_local.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full, v_xsa = k, v_mix, v_local

        mask = attn_mask
        if mask is not None:
            blk = self.sdpa_query_block
            win = self.sdpa_window
            if blk > 0 and t > blk:
                parts = []
                for i in range(0, t, blk):
                    j = min(t, i + blk)
                    # En ventana deslizante W, el bloque de consultas [i, j) solo necesita claves [max(0, i-W+1), j)
                    k0 = max(0, i - win + 1) if win > 0 else 0
                    parts.append(
                        F.scaled_dot_product_attention(
                            q[:, :, i:j], k_full[:, :, k0:j], v_full[:, :, k0:j],
                            attn_mask=mask[:, :, i:j, k0:j],
                        )
                    )
                a = torch.cat(parts, dim=2)
            else:
                a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.xsa:
            u = F.normalize(v_xsa.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _route_moe(self, z: torch.Tensor, router_tok_w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = z.shape
        x = z.flatten(0, 1)
        n_tok = x.size(0)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = F.linear(x.float(), self.router.weight.float())
        sel_scores = scores + self.router_bias if self.moe_bias_balance else scores
        k = self.moe_topk
        _, top_idx = sel_scores.topk(k, dim=-1)
        raw_top = scores.gather(-1, top_idx)
        raw_sig = raw_top.sigmoid()
        top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)

        flat_idx = top_idx.reshape(-1)
        flat_x = x.repeat_interleave(k, dim=0)
        flat_w = top_w.reshape(-1)

        out, load = _moe_dispatch(
            flat_x, flat_idx, flat_w, n_tok, k, self.moe_experts,
            self.w_up, self.w_down, self.expert_spline_coeff,
            force_fallback=self._force_fallback_moe,
        )
        if router_tok_w is not None:
            # wRouter: ponderación por idioma SOLO en el balanceo de entrenamiento (nunca en inferencia)
            tw = router_tok_w.float().unsqueeze(1).expand(b, t).reshape(n_tok)
            tw_k = tw.repeat_interleave(k)
            w_load = torch.zeros(self.moe_experts, device=flat_idx.device, dtype=torch.float32)
            w_load.scatter_add_(0, flat_idx, tw_k)
            if self.training and self.moe_bias_balance:
                self.load_accum.add_(w_load.detach())
            probs = scores.softmax(-1)
            probs_mean = (probs * tw[:, None]).sum(0) / tw.sum().clamp_min(1e-6)
            frac = w_load / w_load.sum().clamp_min(1e-6)
        else:
            if self.training and self.moe_bias_balance:
                self.load_accum.add_(load.detach().float())
            probs_mean = scores.softmax(-1).mean(0)
            frac = load.float() / max(1, flat_idx.numel())
        balance = (self.moe_experts * probs_mean * frac).sum()
        return out.view_as(z), balance

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
        router_tok_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)
        x = x + a_out
        zn = rms_norm(x)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        f_out = self.shared_ffn(zn)
        if self.is_moe:
            extra, bal = self._route_moe(zn, router_tok_w=router_tok_w)
            f_out = f_out + extra
        else:
            bal = x.new_zeros((), dtype=torch.float32)
        return x + f_out, v0_out, bal


class GolfoTitanLM(PreTrainedModel):
    config_class = TitanConfig
    _supports_sdpa = True

    def __init__(self, config: TitanConfig):
        super().__init__(config)
        c, d = config, config.hidden_size
        if c.shared_emb_cols > 0:
            if c.embed_dim > 0 or c.shared_emb_cols >= d:
                raise ValueError(f"shared_emb_cols={c.shared_emb_cols} incompatible con embed_dim={c.embed_dim}, d={d}")
            self.tokens = nn.Embedding(c.vocab_size, d - c.shared_emb_cols)
            self.tokens_proj = None
        elif c.embed_dim > 0 and c.embed_dim != d:
            self.tokens = nn.Embedding(c.vocab_size, c.embed_dim)
            self.tokens_proj = nn.Linear(c.embed_dim, d, bias=False)
        else:
            self.tokens = nn.Embedding(c.vocab_size, d)
            self.tokens_proj = None
        self.shared_emb_cols = c.shared_emb_cols
        self.shared_emb_gain = 0.020 / 0.007  # iguala RMS inicial entre head (0.007) y tokens (0.020)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None

        # Mapas deterministas del vocabulario (persistentes para compatibilidad con verificar.py)
        self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        self.register_buffer("suf2_table", torch.arange(c.vocab_size, dtype=torch.long) % c.suf2_buckets, persistent=True)
        self.register_buffer("suf3_table", torch.arange(c.vocab_size, dtype=torch.long) % c.suf3_buckets, persistent=True)
        self.register_buffer("suf4_table", torch.arange(c.vocab_size, dtype=torch.long) % c.suf4_buckets, persistent=True)
        self.register_buffer("pre3_table", torch.arange(c.vocab_size, dtype=torch.long) % c.pre3_buckets, persistent=True)

        # Composición sub-léxica FastText Char-Ngram (0 matmuls en lookup+suma; inv_cnt calculado al vuelo)
        if c.use_char_ngrams:
            self.register_buffer("char_ng_table", torch.zeros(c.vocab_size, c.max_char_ngrams, dtype=torch.long), persistent=True)
            self.char_ng_emb = nn.Embedding(c.char_buckets, c.char_dim, padding_idx=0)
            self.char_ng_proj = nn.Linear(c.char_dim, d, bias=False)
            self.char_ng_scale = nn.Parameter(torch.zeros(d))
        else:
            self.char_ng_emb = self.char_ng_proj = self.char_ng_scale = None

        # Memoria léxica L0 doble-hash lowbias32:
        # 2g (4 rasgos × 2 = 8 tablas), 3g/skip (3 rasgos × 2 = 6 tablas), 4g (1 rasgo × 2 = 2 tablas)
        hd = c.lex_half_dim
        self.lex_mods = (
            [c.lex_buckets_2g] * 4  # raw2, canon2
            + [c.lex_buckets_3g] * 2  # canon3
            + [c.lex_buckets_4g] * 2  # canon4
            + [c.lex_buckets_3g] * 2  # canon_skip2
            + [c.lex_buckets_2g] * 2  # cprev1 + suf3
            + [c.lex_buckets_3g] * 2  # raw3
            + [c.lex_buckets_2g] * 2  # prev_suf3 + cur_pre3
        )
        self.lex_embs = nn.ModuleList(nn.Embedding(m, hd) for m in self.lex_mods)
        total_lex_ch = 16 * hd
        n_lex_gates = 16
        if c.use_morph_tables:
            self.morph_suf2 = nn.Embedding(c.suf2_buckets, hd)
            self.morph_suf3 = nn.Embedding(c.suf3_buckets, hd)
            self.morph_suf4 = nn.Embedding(c.suf4_buckets, hd)
            self.morph_pre3 = nn.Embedding(c.pre3_buckets, hd)
            total_lex_ch += 4 * hd
            n_lex_gates += 4
        else:
            self.morph_suf2 = self.morph_suf3 = self.morph_suf4 = self.morph_pre3 = None

        self.lex_gates_0 = nn.Linear(d, n_lex_gates, bias=False)
        self.lex_proj_0 = nn.Linear(total_lex_ch, d, bias=False)
        if c.lex_ple_rank > 0:
            self.lex_ple_down = nn.Linear(total_lex_ch, c.lex_ple_rank, bias=False)
            self.lex_ple_gates = nn.ModuleList(
                nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1)
            )
            self.lex_ple_ups = nn.ModuleList(
                nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1)
            )
        else:
            self.lex_ple_down = self.lex_ple_gates = self.lex_ple_ups = None

        self.rosa_scale = nn.Parameter(torch.zeros(d)) if c.rosa_layer0 else None
        self.rosa_gate = nn.Linear(d, 1, bias=False) if c.rosa_layer0 else None
        self.rosa_mid_scale = nn.Parameter(torch.zeros(d)) if c.rosa_mid_canon else None
        self.rosa_mid_gate = nn.Linear(d, 1, bias=False) if c.rosa_mid_canon else None

        self.layers = nn.ModuleList(TitanBlock(c, i) for i in range(c.num_hidden_layers))
        if c.unet_skips:
            self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
        if c.attnres_final:
            self.attnres_q = nn.Parameter(torch.zeros(d))
            self.attnres_gamma = nn.Parameter(torch.zeros(()))
        else:
            self.attnres_q = self.attnres_gamma = None

        # DeepSeek Engram post-backbone (justo antes de lm_head)
        if c.use_post_engram:
            self.post_engram = PostEngramModule(
                d, c.post_engram_buckets_2g, c.post_engram_buckets_3g, c.post_engram_dim, c.eos_token_id
            )
        else:
            self.post_engram = None

        # Cabeza principal plena + rama MoS residual (d -> mos_rank -> V)
        self.head = nn.Linear(d, c.vocab_size, bias=False)
        if c.mos_rank > 0:
            self.mos_down = nn.Linear(d, c.mos_rank, bias=False)
            self.mos_up = nn.Linear(c.mos_rank, c.vocab_size, bias=False)
        else:
            self.mos_down = self.mos_up = None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.calib_b = nn.Parameter(torch.zeros((), dtype=torch.float32))

        # Puntero compacto multicapa (3*d*p): (pointer_heads - cache_heads) copian x_j y cache_heads predicen x_{j+1}
        assert c.pointer % c.pointer_heads == 0
        assert 0 <= c.cache_heads < c.pointer_heads
        self.ptr_heads = c.pointer_heads
        self.n_copy_heads = c.pointer_heads - c.cache_heads
        self.n_cache_heads = c.cache_heads
        self.ptr_hd = c.pointer // c.pointer_heads
        if c.pointer_multilayer:
            assert self.ptr_heads == 4
            self.pointer = nn.Linear(d, 7 * self.ptr_hd, bias=False)
            self.pointer_mid = nn.Linear(d, 5 * self.ptr_hd, bias=False)
        else:
            self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
            self.pointer_mid = None

        self.ptr_log_temp = nn.Parameter(torch.zeros(self.ptr_heads, dtype=torch.float32))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(self.ptr_heads, c.pointer_dist_buckets, dtype=torch.float32))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(self.ptr_heads, dtype=torch.float32))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(self.ptr_heads, 3, dtype=torch.float32))

        self.suf_recency = nn.Parameter(torch.full((5,), math.log(math.expm1(0.5)), dtype=torch.float32))
        self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0, dtype=torch.float32)) if c.suffix_discount_v5 else None

        # Ramas unificadas:
        # [gen_full, (gen_mos), ptr_copy_0..nc-1, cache_cont_0..nk-1, suf_1..4, suf_56skip, (cont u[t,j]), (canon_suf)]
        self.n_gen_branches = 2 if c.mos_rank > 0 else 1
        n_br = (
            self.n_gen_branches
            + self.ptr_heads
            + 5
            + (1 if c.use_cont_branch else 0)
            + (1 if c.use_canon_suffix_branch else 0)
        )
        n_stats = (14 if c.suffix_discount_v5 else 6) + (2 if c.use_cont_branch else 0)
        self.gate = nn.Linear(d, n_br, bias=False)
        self.router_stats = nn.Linear(n_stats, n_br, bias=False)

        # Buffers de posición/distancias no persistentes
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        tri = torch.ones(max_len, max_len, dtype=torch.bool).tril()
        self.register_buffer("tri", tri, persistent=False)
        self.register_buffer("tri_strict", torch.ones(max_len, max_len, dtype=torch.bool).tril(diagonal=-1), persistent=False)
        dist_m = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        self.register_buffer("dist_mat", dist_m, persistent=False)
        self._distinct_windows = sorted({int(w) for w in c.layer_windows if int(w) > 0})
        for w in self._distinct_windows:
            self.register_buffer(f"tri_win_{w}", tri & (dist_m < float(w)), persistent=False)

        nb = c.pointer_dist_buckets
        dist_l = dist_m.long()
        exact = min(8, nb)
        if nb <= exact:
            buckets = dist_l.clamp(max=nb - 1)
        else:
            max_d = max(exact + 1, max_len - 1)
            ratio = torch.log(dist_l.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
            far = exact + (ratio * (nb - exact - 1)).long()
            buckets = torch.where(dist_l < exact, dist_l, far.clamp(max=nb - 1))
        self.register_buffer("dist_buckets", buckets, persistent=False)

        init_b = [0.0] + ([-1.8] if c.mos_rank > 0 else []) + [-2.0] * self.ptr_heads + [-3.2, -2.6, -2.2, -1.8, -1.6]
        if c.use_cont_branch:
            init_b.append(-3.0)
        if c.use_canon_suffix_branch:
            init_b.append(-2.6)
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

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
        if self.mos_up is not None:
            nn.init.normal_(self.mos_up.weight, 0.0, 0.007)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if self.char_ng_emb is not None:
            nn.init.normal_(self.char_ng_emb.weight, 0.0, 0.01)
            with torch.no_grad():
                self.char_ng_emb.weight[0].zero_()
            nn.init.zeros_(self.char_ng_scale)
        for tbl in self.lex_embs:
            nn.init.normal_(tbl.weight, 0.0, 0.01)
        for tbl in (self.morph_suf2, self.morph_suf3, self.morph_suf4, self.morph_pre3):
            if tbl is not None:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
        nn.init.zeros_(self.lex_gates_0.weight)
        if self.lex_ple_gates is not None:
            for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
                nn.init.zeros_(gm.weight)
                nn.init.normal_(um.weight, 0.0, res_std)
        if self.post_engram is not None:
            for tbl in self.post_engram.embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.normal_(self.post_engram.w_v.weight, 0.0, res_std)
            with torch.no_grad():
                self.post_engram.gate_bias.fill_(-1.5)
                self.post_engram.dw_conv.weight.zero_()
        if self.rosa_scale is not None:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        if self.rosa_mid_scale is not None:
            nn.init.zeros_(self.rosa_mid_scale)
            nn.init.zeros_(self.rosa_mid_gate.weight)
        if self.attnres_q is not None:
            nn.init.zeros_(self.attnres_q)
            nn.init.zeros_(self.attnres_gamma)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.router_stats.weight)
        nn.init.zeros_(self.ptr_log_temp)
        nn.init.zeros_(self.ptr_dist_bias)
        nn.init.zeros_(self.ptr_freq_scale)
        nn.init.zeros_(self.ptr_lex_bias_h)
        with torch.no_grad():
            self.suf_recency.fill_(math.log(math.expm1(0.5)))
            self.suf56_log_w.copy_(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
            if self.suf_discount_raw is not None:
                self.suf_discount_raw.fill_(-1.0)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        if c.unet_skips:
            nn.init.zeros_(self.unet_scales)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn.shared_gate is not None:
                nn.init.zeros_(layer.shared_ffn.shared_gate.weight)
            if layer.is_moe:
                nn.init.normal_(layer.w_up, 0.0, 0.02)
                nn.init.normal_(layer.w_down, 0.0, res_std)

    def set_vocab_maps(self, vmaps: dict[str, torch.Tensor]):
        dev = self.canon_table.device
        self.canon_table.copy_(vmaps["canon_table"].to(dev))
        self.suf2_table.copy_(vmaps["suf2_table"].to(dev))
        self.suf3_table.copy_(vmaps["suf3_table"].to(dev))
        self.suf4_table.copy_(vmaps["suf4_table"].to(dev))
        self.pre3_table.copy_(vmaps["pre3_table"].to(dev))
        if self.char_ng_emb is not None and "char_ng_table" in vmaps:
            self.char_ng_table.copy_(vmaps["char_ng_table"].to(dev))

    def set_force_fallback_moe(self, enabled: bool) -> None:
        for layer in self.layers:
            layer._force_fallback_moe = enabled

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.005):
        for layer in self.layers:
            if layer.is_moe and layer.moe_bias_balance:
                if gamma > 0.0:
                    load = layer.load_accum
                    has_load = (load.sum() > 0).to(load.dtype)
                    expected = load.mean()
                    layer.router_bias.add_(has_load * gamma * torch.sign(expected - load))
                layer.load_accum.zero_()

    @torch.no_grad()
    def reset_load_accum(self):
        for layer in self.layers:
            if layer.is_moe and layer.moe_bias_balance:
                layer.load_accum.zero_()

    @staticmethod
    def _shift_diag(m: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(m)
        if m.size(1) > 1:
            out[:, 1:, 1:] = m[:, :-1, :-1]
        return out

    def _causal_suffix_masks(self, seq: torch.Tensor, allowed: torch.Tensor, strict_prev: torch.Tensor, max_order: int = 6):
        eq0 = (seq[:, :, None] == seq[:, None, :]) & strict_prev
        same_prev_doc = strict_prev & self._shift_diag(allowed)
        m1 = eq0
        m2 = m1 & self._shift_diag(eq0) & same_prev_doc
        m3 = m2 & self._shift_diag(m2) & same_prev_doc
        m4 = m3 & self._shift_diag(m3) & same_prev_doc
        if max_order <= 4:
            return eq0, same_prev_doc, m1, m2, m3, m4, None, None, None
        m5 = m4 & self._shift_diag(m4) & same_prev_doc
        m6 = m5 & self._shift_diag(m5) & same_prev_doc
        m_skip = m1 & self._shift_diag(self._shift_diag(eq0)) & same_prev_doc & self._shift_diag(same_prev_doc)
        return eq0, same_prev_doc, m1, m2, m3, m4, m5, m6, m_skip

    def _compute_lex_vectors(self, ids: torch.Tensor, cid: torch.Tensor) -> list[torch.Tensor]:
        c = self.config
        eos = c.eos_token_id
        not_eos = ids != eos
        v1 = not_eos.unsqueeze(-1)
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos)
        v2_mask = not_eos & (prev1 != eos)
        if ids.size(1) > 0:
            v2_mask[:, 0] = False
        v2 = v2_mask.unsqueeze(-1)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos)
        v3_mask = v2_mask & (prev2 != eos)
        if ids.size(1) > 1:
            v3_mask[:, :2] = False
        else:
            v3_mask.zero_()
        v3 = v3_mask.unsqueeze(-1)
        prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos)
        v4_mask = v3_mask & (prev3 != eos)
        if ids.size(1) > 2:
            v4_mask[:, :3] = False
        else:
            v4_mask.zero_()
        v4 = v4_mask.unsqueeze(-1)

        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos)
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos)
        suf2_id = self.suf2_table[ids]
        suf3_id = self.suf3_table[ids]
        suf4_id = self.suf4_table[ids]
        pre3_id = self.pre3_table[ids]
        prev_suf3 = F.pad(suf3_id[:, :-1], (1, 0), value=eos)

        feats = (
            ("pair", (prev1, ids), v2),
            ("pair", (cprev1, cid), v2),
            ("seq", (cprev2, cprev1, cid), v3),
            ("seq", (cprev3, cprev2, cprev1, cid), v4),
            ("pair", (cprev2, cid), v3),
            ("pair", (cprev1, suf3_id), v2),
            ("seq", (prev2, prev1, ids), v3),
            ("pair", (prev_suf3, pre3_id), v2),
        )
        vecs: list[torch.Tensor] = []
        for fi, (kind, pts, mk) in enumerate(feats):
            for hi, seed in enumerate((_SEED_A, _SEED_B)):
                ti = 2 * fi + hi
                mod = self.lex_mods[ti]
                ix = _hash_pair(pts[0], pts[1], seed, mod) if kind == "pair" else _hash_seq(pts, seed, mod)
                vecs.append(rms_norm(self.lex_embs[ti](ix)) * mk)
        if c.use_morph_tables and self.morph_suf2 is not None:
            vecs.append(rms_norm(self.morph_suf2(suf2_id)) * v1)
            vecs.append(rms_norm(self.morph_suf3(suf3_id)) * v1)
            vecs.append(rms_norm(self.morph_suf4(suf4_id)) * v1)
            vecs.append(rms_norm(self.morph_pre3(pre3_id)) * v1)
        return vecs

    def _rosa_layer0_inject(self, x_emb: torch.Tensor, base_emb: torch.Tensor, precomp_raw, precomp_can) -> torch.Tensor:
        t = x_emb.size(1)
        _, _, _, m2, m3, m4, m5, m6, _ = precomp_raw
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=x_emb.device, dtype=torch.long)[None, None, :]
            stride = t + 2
            prio = torch.zeros_like(m2, dtype=torch.long)
            if precomp_can is not None:
                _, _, _, cm2, cm3, cm4, _, _, _ = precomp_can
                prio = torch.maximum(prio, cm2.long() * pos_idx)
                prio = torch.maximum(prio, cm3.long() * (stride + pos_idx))
                prio = torch.maximum(prio, cm4.long() * (2 * stride + pos_idx))
            prio = torch.maximum(prio, m2.long() * (3 * stride + pos_idx))
            prio = torch.maximum(prio, m3.long() * (4 * stride + pos_idx))
            prio = torch.maximum(prio, m4.long() * (5 * stride + pos_idx))
            if m5 is not None and m6 is not None:
                prio = torch.maximum(prio, m5.long() * (6 * stride + pos_idx))
                prio = torch.maximum(prio, m6.long() * (7 * stride + pos_idx))
            best_val, best_j = prio.max(dim=-1)
            has_rosa = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
        base_cont = F.pad(base_emb[:, 1:, :], (0, 0, 0, 1))
        gathered = base_cont.gather(1, best_j.unsqueeze(-1).expand(-1, -1, base_emb.size(-1)))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * gathered

    def _rosa_mid_inject(self, h: torch.Tensor, precomp_raw, precomp_can) -> torch.Tensor:
        t = h.size(1)
        _, _, _, _, m3, m4, _, _, _ = precomp_raw
        with torch.no_grad():
            pos_idx = torch.arange(1, t + 1, device=h.device, dtype=torch.long)[None, None, :]
            stride = t + 2
            prio = torch.zeros_like(m3, dtype=torch.long)
            if precomp_can is not None:
                _, _, _, cm2, cm3, cm4, _, _, _ = precomp_can
                prio = torch.maximum(prio, cm2.long() * pos_idx)
                prio = torch.maximum(prio, cm3.long() * (stride + pos_idx))
                prio = torch.maximum(prio, m3.long() * (2 * stride + pos_idx))
                prio = torch.maximum(prio, cm4.long() * (3 * stride + pos_idx))
                prio = torch.maximum(prio, m4.long() * (4 * stride + pos_idx))
            else:
                prio = torch.maximum(prio, m3.long() * (stride + pos_idx))
                prio = torch.maximum(prio, m4.long() * (2 * stride + pos_idx))
            best_val, best_j = prio.max(dim=-1)
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)
        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        gathered = rms_norm(h_cont.gather(1, best_j.unsqueeze(-1).expand(-1, -1, h.size(-1))))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _suffix_branches(self, precomp_raw, precomp_can, t: int):
        c = self.config
        _, _, m1, m2, m3, m4, m5, m6, m_skip = precomp_raw
        dist_norm = self.dist_mat[:t, :t] / float(max(1, c.max_position_embeddings))
        decays = F.softplus(self.suf_recency.float())
        ow56 = F.softplus(self.suf56_log_w.float())

        div_list, ent_list = [], []
        if c.suffix_discount_v5 and self.suf_discount_raw is not None:
            discounts = torch.sigmoid(self.suf_discount_raw.float())
            raw_list = []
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
                raw_list.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))
        else:
            raw_list = [m1.float(), m2.float(), m3.float(), m4.float()]
        raw_list.append(ow56[0] * (m5 & ~m6).float() + ow56[1] * m6.float() + ow56[2] * (m_skip & ~m3).float())

        w_list, has_list = [], []
        for idx_k, rk in enumerate(raw_list):
            wk = rk * torch.exp(-decays[idx_k] * dist_norm)[None, :, :]
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            w_list.append(wk)
            has_list.append(has_k)

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c56 = torch.log1p((m5 | (m_skip & ~m3)).float().sum(dim=-1))
            max_ord = (
                m1.any(-1).float() + m2.any(-1).float() + m3.any(-1).float()
                + m4.any(-1).float() + m5.any(-1).float() + m6.any(-1).float()
            ) / 6.0
            feats = [c1, c2, c3, c4, c56, max_ord]
            if c.suffix_discount_v5:
                feats.extend(div_list)
                feats.extend(ent_list)
            stats = torch.stack(feats, dim=-1)

        canon_pkg = None
        if c.use_canon_suffix_branch and precomp_can is not None:
            _, _, _, cm2, cm3, cm4, _, _, _ = precomp_can
            cw = cm2.float() + 7.0 * cm3.float() + 56.0 * cm4.float()
            cden = cw.sum(dim=-1, keepdim=True)
            has_c = cden.squeeze(-1) > 0.0
            cw = torch.where(cden > 0.0, cw / cden.clamp_min(1e-12), torch.zeros_like(cw))
            canon_pkg = (cw, has_c)

        return w_list, has_list, stats, canon_pkg

    def _cont_branch(self, ids: torch.Tensor, copy_list: list[torch.Tensor], strict_prev: torch.Tensor):
        eos = self.config.eos_token_id
        a_mean = sum(cp.detach() for cp in copy_list) / float(len(copy_list))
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
        return cont_w, has_cont, torch.stack((stat_z, stat_c), dim=-1)

    def distributions(self, ids: torch.Tensor, aux: bool = False, router_tok_weights: torch.Tensor | None = None):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        doc = (ids == eos).cumsum(-1)
        same_doc = doc[:, :, None] == doc[:, None, :]
        allowed = same_doc & self.tri[:t, :t]
        strict_prev = same_doc & self.tri_strict[:t, :t]
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)

        cid = self.canon_table[ids]
        precomp_raw = self._causal_suffix_masks(ids, allowed, strict_prev, max_order=6)
        need_can = c.rosa_canon_fallback or c.rosa_mid_canon or c.use_canon_suffix_branch
        precomp_can = self._causal_suffix_masks(cid, allowed, strict_prev, max_order=4) if need_can else None

        if self.shared_emb_cols > 0:
            shared_part = F.embedding(ids, self.head.weight[:, : self.shared_emb_cols]) * self.shared_emb_gain
            priv_part = self.tokens(ids)
            tok_e = torch.cat((shared_part, priv_part), dim=-1)
        else:
            tok_e = self.tokens(ids)
            if self.tokens_proj is not None:
                tok_e = self.tokens_proj(tok_e)
        base_emb = rms_norm(tok_e)
        if base_emb.device.type != "meta" and torch.is_autocast_enabled(base_emb.device.type):
            base_emb = base_emb.to(torch.get_autocast_dtype(base_emb.device.type))

        x = base_emb
        # Composición sub-léxica Char-Ngram FastText (0 matmuls en lookup+promedio)
        if self.char_ng_emb is not None:
            ng_ids = self.char_ng_table[ids]  # [B, T, M]
            ng_e = self.char_ng_emb(ng_ids)   # [B, T, M, char_dim]; padding_idx=0 => 0
            ng_cnt = (ng_ids > 0).sum(dim=-1, keepdim=True).clamp_min(1).to(ng_e.dtype)
            ng_mean = ng_e.sum(dim=-2) / ng_cnt
            x = x + self.char_ng_scale.to(x.dtype) * rms_norm(self.char_ng_proj(ng_mean.to(x.dtype)))

        prev_x = F.pad(base_emb[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(base_emb[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        lex_vecs = self._compute_lex_vectors(ids, cid)
        g0 = torch.sigmoid(self.lex_gates_0(x) - 1.5).to(x.dtype)
        gated0 = [v.to(x.dtype) * g0[..., k : k + 1] for k, v in enumerate(lex_vecs)]
        x = x + self.lex_proj_0(torch.cat(gated0, dim=-1))
        u_ple = (
            rms_norm(self.lex_ple_down(torch.cat([v.to(x.dtype) for v in lex_vecs], dim=-1)))
            if self.lex_ple_down is not None
            else None
        )

        if self.rosa_scale is not None:
            x = self._rosa_layer0_inject(x, base_emb, precomp_raw, precomp_can)

        start = x
        if c.intra_doc_mask:
            attn_masks: dict[int, torch.Tensor | None] = {0: allowed.unsqueeze(1)}
            for w in self._distinct_windows:
                tw = getattr(self, f"tri_win_{w}")
                attn_masks[w] = (same_doc & tw[:t, :t]).unsqueeze(1)
        else:
            attn_masks = {0: None}
            for w in self._distinct_windows:
                tw = getattr(self, f"tri_win_{w}")
                attn_masks[w] = tw[:t, :t][None, None, :, :]
        cos, sin = self.cos[:, :, :t].to(x.dtype), self.sin[:, :, :t].to(x.dtype)

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        x_mid: torch.Tensor | None = None
        layer_states: list[torch.Tensor] | None = [] if self.attnres_q is not None else None

        for idx_l, layer in enumerate(self.layers):
            if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None:
                g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
            if idx_l == half_l:
                if self.rosa_mid_scale is not None:
                    h = self._rosa_mid_inject(h, precomp_raw, precomp_can)
                if self.pointer_mid is not None:
                    x_mid = rms_norm(h)
            if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]
            h, v0, bl = layer(h, start, cos, sin, v0, attn_masks[layer.sdpa_window], doc, router_tok_w=router_tok_weights)
            if layer_states is not None:
                layer_states.append(h)
            if c.unet_skips and idx_l < half_l:
                enc_skips.append(h)
            if layer.is_moe:
                balance = balance + bl
                n_moe += 1

        if layer_states is not None and self.attnres_q is not None:
            stack_h = torch.stack(layer_states, dim=0)
            w_depth = (rms_norm(stack_h).float() * self.attnres_q.float()).sum(dim=-1).softmax(dim=0)
            h = h + self.attnres_gamma.to(h.dtype) * (w_depth.unsqueeze(-1).to(h.dtype) * stack_h).sum(dim=0)

        # DeepSeek Engram post-backbone: memoria léxica context-gated justo antes de lm_head
        if self.post_engram is not None:
            h = self.post_engram(h, ids, cid, doc)

        x = rms_norm(h)

        # Puntero compacto multicapa (3*d*p):
        # primeras n_copy_heads copian x_j (permitido j <= t); últimas n_cache_heads predicen x_{j+1} (estricto j < t!)
        ph = self.ptr_heads
        pd = self.ptr_hd
        non_eos = (ids != eos).unsqueeze(-1)
        if self.pointer_mid is not None and x_mid is not None:
            q0, q1, q3, k0, k1, b0, b1 = self.pointer(x).split(pd, dim=-1)
            q2, k2, k3, b2, b3 = self.pointer_mid(x_mid).split(pd, dim=-1)
            pq_h = torch.stack((q0, q1, q2, q3), dim=1)
            kc = torch.stack((k0, k1, k2, k3), dim=1)
            kb = torch.stack((b0, b1, b2, b3), dim=1)
            pk_h = kc + F.pad(kb[:, :, :-1, :], (0, 0, 1, 0)) * non_eos.unsqueeze(1).to(kc.dtype)
        else:
            pq, pb, pc = self.pointer(x).chunk(3, -1)
            pkey = pc + F.pad(pb[:, :-1], (0, 0, 1, 0)) * non_eos.to(pc.dtype)
            pq_h = pq.view(b, t, ph, pd).transpose(1, 2)
            pk_h = pkey.view(b, t, ph, pd).transpose(1, 2)

        temps = (c.pointer_scale / math.sqrt(pd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
        sc = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        sc = sc + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
        with torch.no_grad():
            tok_freq = torch.log1p(((ids[:, :, None] == ids[:, None, :]) & allowed).sum(dim=-1).float())
            m1_p, m2_p, m3_p = precomp_raw[2], precomp_raw[3], precomp_raw[4]
            # Para copia x_j (j <= t): bono en j donde j-1 coincidía (m*_s); para cache x_{j+1} (j < t): bono directo en j (m*_p)!
            m1_s = (F.pad(m1_p[:, :, :-1], (1, 0), value=False) & allowed).float()
            m2_s = (F.pad(m2_p[:, :, :-1], (1, 0), value=False) & allowed).float()
            m3_s = (F.pad(m3_p[:, :, :-1], (1, 0), value=False) & allowed).float()
            m1_c, m2_c, m3_c = m1_p.float(), m2_p.float(), m3_p.float()
        sc = sc + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]
        lb = self.ptr_lex_bias_h.float()

        copy_list: list[torch.Tensor] = []
        null_copy: list[torch.Tensor | None] = []
        cache_list: list[torch.Tensor] = []
        null_cache: list[torch.Tensor | None] = []
        has_prev_any = strict_prev.any(dim=-1)  # False en t=0 o inicio de documento (necesario para cache j < t!)

        for hi in range(ph):
            is_cache = hi >= self.n_copy_heads
            if is_cache:
                sh = sc[:, hi] + lb[hi, 0] * m1_c + lb[hi, 1] * m2_c + lb[hi, 2] * m3_c
                # Estrictamente causal para emitir x_{j+1}: j < t mismo doc (=> j+1 <= t!)
                sh = sh.masked_fill(~strict_prev, float("-inf"))
            else:
                sh = sc[:, hi] + lb[hi, 0] * m1_s + lb[hi, 1] * m2_s + lb[hi, 2] * m3_s
                sh = sh.masked_fill(~allowed, float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=sh.device, dtype=torch.float32)
                fc = torch.cat([sh, null_col], dim=-1).softmax(-1)
                w_mat, w_null = fc[..., :-1], fc[..., -1]
            else:
                w_mat = torch.where(has_prev_any.unsqueeze(-1), sh.softmax(-1), torch.zeros_like(sh)) if is_cache else sh.softmax(-1)
                w_null = None
            if is_cache:
                cache_list.append(w_mat)
                null_cache.append(w_null)
            else:
                copy_list.append(w_mat)
                null_copy.append(w_null)

        w_list, has_list, stats_suf, canon_pkg = self._suffix_branches(precomp_raw, precomp_can, t)
        stats_all = stats_suf
        if c.use_cont_branch:
            cont_w, has_cont, stats2 = self._cont_branch(ids, copy_list, strict_prev)
            w_list.append(cont_w)
            has_list.append(has_cont)
            stats_all = torch.cat([stats_all, stats2], dim=-1)
        if canon_pkg is not None:
            cw, has_c = canon_pkg
            w_list.append(cw)
            has_list.append(has_c)

        raw_logits = self.head(x)
        mos_logits = self.mos_up(torch.tanh(self.mos_down(x))) if self.mos_down is not None else None

        r_logits = self.gate(x).float() + self.router_bias_init
        r_logits = r_logits + self.router_stats(stats_all.to(self.router_stats.weight.dtype)).float()
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        cache_masks = [~has_prev_any] * self.n_cache_heads
        branch_mask = torch.stack(
            [no_mask] * (self.n_gen_branches + self.n_copy_heads) + cache_masks + [~hk for hk in has_list],
            dim=-1,
        )
        r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
        mix_probs = r_logits.softmax(dim=-1)

        pkg = (raw_logits, mos_logits, copy_list, null_copy, cache_list, null_cache, mix_probs, w_list, cont_toks)
        if aux:
            return (*pkg, balance / max(1, n_moe))
        return pkg

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        router_tok_weights: torch.Tensor | None = None,
        ce_fn=None,
        z_loss_scale: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        raw_logits, mos_logits, copy_list, null_copy, cache_list, null_cache, mix_probs, w_list, cont_toks, balance = (
            self.distributions(ids, aux=True, router_tok_weights=router_tok_weights)
        )
        if ce_fn is not None and raw_logits.is_cuda:
            a = self.calib_a if c.logit_calib else None
            b = self.calib_b if c.logit_calib else None
            ce0, log_z0 = ce_fn(raw_logits.contiguous(), y, a, b)
            if mos_logits is not None:
                ce1, log_z1 = ce_fn(mos_logits.contiguous(), y, None, None)
            else:
                ce1 = log_z1 = None
        else:
            logits0 = raw_logits.float()
            if c.logit_calib:
                logits0 = logits0 + F.logsigmoid(self.calib_a * logits0 + self.calib_b)
            log_z0 = logits0.logsumexp(-1)
            ce0 = log_z0 - logits0.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            if mos_logits is not None:
                logits1 = mos_logits.float()
                log_z1 = logits1.logsumexp(-1)
                ce1 = log_z1 - logits1.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            else:
                ce1 = log_z1 = None

        id_eq = (ids[:, None, :] == y[:, :, None]).float()
        cont_eq = (cont_toks[:, None, :] == y[:, :, None]).float()

        w_gen0 = mix_probs[..., 0]
        w_gen1 = mix_probs[..., 1] if mos_logits is not None else None
        off = self.n_gen_branches
        p_non_gen = torch.zeros_like(w_gen0)

        for hi, (cpy, nm) in enumerate(zip(copy_list, null_copy)):
            wh = mix_probs[..., off + hi]
            if nm is not None:
                w_gen0 = w_gen0 + wh * nm
            p_non_gen = p_non_gen + wh * (cpy * id_eq).sum(dim=-1)
        off += self.n_copy_heads

        for hi, (cch, nm) in enumerate(zip(cache_list, null_cache)):
            wh = mix_probs[..., off + hi]
            if nm is not None:
                w_gen0 = w_gen0 + wh * nm
            p_non_gen = p_non_gen + wh * (cch * cont_eq).sum(dim=-1)
        off += self.n_cache_heads

        for ki, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., off + ki] * (wk * cont_eq).sum(dim=-1)

        log_p_gen = w_gen0.clamp_min(1e-30).log() - ce0
        if mos_logits is not None and ce1 is not None and w_gen1 is not None:
            log_p_gen = torch.logaddexp(log_p_gen, w_gen1.clamp_min(1e-30).log() - ce1)
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if row_weights is not None:
            main_loss = (tok_nll.mean(dim=-1) * row_weights.float()).mean()
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if c.moe_layers and c.moe_aux_weight > 0.0:
            loss = loss + c.moe_aux_weight * balance
        if c.z_loss_weight > 0.0:
            z_pen = log_z0.square().mean()
            if log_z1 is not None:
                z_pen = z_pen + 0.5 * log_z1.square().mean()
            loss = loss + (c.z_loss_weight * z_loss_scale) * z_pen
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, attention_mask=None, labels: torch.Tensor | None = None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Se requiere relleno a la derecha.")
        c = self.config
        raw_logits, mos_logits, copy_list, null_copy, cache_list, null_cache, mix_probs, w_list, cont_toks = (
            self.distributions(input_ids, aux=False)
        )
        logits0 = raw_logits.float()
        if c.logit_calib:
            logits0 = logits0 + F.logsigmoid(self.calib_a * logits0 + self.calib_b)

        t = input_ids.size(1)
        w_gen0 = mix_probs[..., 0:1]
        off = self.n_gen_branches

        cpy_total = None
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_copy)):
            wh = mix_probs[..., off + hi : off + hi + 1]
            if nm is not None:
                w_gen0 = w_gen0 + wh * nm.unsqueeze(-1)
            term = wh * cpy
            cpy_total = term if cpy_total is None else (cpy_total + term)
        off += self.n_copy_heads

        cont_total = None
        for hi, (cch, nm) in enumerate(zip(cache_list, null_cache)):
            wh = mix_probs[..., off + hi : off + hi + 1]
            if nm is not None:
                w_gen0 = w_gen0 + wh * nm.unsqueeze(-1)
            term = wh * cch
            cont_total = term if cont_total is None else (cont_total + term)
        off += self.n_cache_heads

        for ki, wk in enumerate(w_list):
            term = mix_probs[..., off + ki : off + ki + 1] * wk
            cont_total = term if cont_total is None else (cont_total + term)

        probs = w_gen0 * logits0.softmax(-1)
        if mos_logits is not None:
            probs = probs + mix_probs[..., 1:2] * mos_logits.float().softmax(-1)
        if cpy_total is not None:
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_total)
        if cont_total is not None:
            probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), cont_total)

        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(logprobs[:, :-1].reshape(-1, logprobs.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logprobs)


TitanConfig.register_for_auto_class()
GolfoTitanLM.register_for_auto_class("AutoModelForCausalLM")
