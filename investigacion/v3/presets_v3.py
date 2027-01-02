"""Presets de Golfo-Titán v3 (Opciones A @ 1.920 M y C @ 500 M estrictos) y auditoría dual exacta de FLOPs.

Corrige las dos sutilidades detectadas en Ronda 4:
1. Excluye `ptr_dist_bias` y `ptr_lex_bias_h` de la suma de matrices M (son sesgos elemento a elemento).
2. Fuerza el despacho MoE por `F.linear` durante `FlopCounterMode` para que PyTorch NUNCA omita las GEMM
   de expertos en CUDA (`grouped_mm` no siempre tiene regla registrada en FlopCounterMode).
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from .modeling_v3 import GolfoTitanLM, TitanConfig
from .optim_v3 import TitanOptim

MINIGOLFO_CAP = 300_000_000_000_000_000
SAFETY_CAP = 295_000_000_000_000_000
SEQ_LEN = 1000


@dataclass(frozen=True)
class TitanPreset:
    name: str
    description: str
    max_rows: int
    batch: int
    default_micro: int
    lr_muon: float
    lr_tokens: float
    lr_lex: float
    lr_head: float
    lr_floor: float
    ema_rate: float
    decay_frac: float
    lang_alpha_mid: float
    byte_lang_beta_mid: float
    wiki_boost_mid: float
    lang_alpha_cool: float
    byte_lang_beta_cool: float
    wiki_boost_cool: float
    model_kwargs: dict


_A14_WINDOWS = (128, 128, 0, 128, 128, 256, 0, 128, 128, 0, 128, 128, 256, 0)
_C16_WINDOWS = (256, 256, 256, 0, 256, 256, 256, 0, 256, 256, 256, 0, 256, 256, 256, 0)
_C18_WINDOWS = (256, 256, 256, 256, 0, 256, 256, 256, 0, 256, 256, 256, 256, 0, 256, 256, 256, 0)

_A1920_BASE = dict(
    hidden_size=320,
    embed_dim=0,
    shared_emb_cols=128,
    num_hidden_layers=14,
    attn_dim=256,
    head_dim=64,
    num_kv_heads=2,
    sdpa_query_block=128,
    layer_windows=_A14_WINDOWS,
    moe_layers=tuple(range(14)),
    moe_shared_dim=448,
    moe_shared_gate=True,
    moe_spline_experts=True,
    moe_aux_weight=0.005,
    moe_bias_balance=True,
    use_char_ngrams=True,
    char_buckets=16384,
    char_dim=32,
    max_char_ngrams=12,
    lex_buckets_2g=524288,
    lex_buckets_3g=524288,
    lex_buckets_4g=65536,
    lex_half_dim=32,
    use_morph_tables=True,
    lex_ple_rank=32,
    use_post_engram=True,
    post_engram_buckets_2g=262144,
    post_engram_buckets_3g=262144,
    post_engram_dim=16,
    rosa_layer0=True,
    rosa_canon_fallback=True,
    rosa_mid_canon=True,
    pointer=128,
    pointer_heads=4,
    cache_heads=2,
    pointer_multilayer=True,
    mos_rank=0,
    use_cont_branch=True,
    use_canon_suffix_branch=True,
    suffix_discount_v5=True,
)


TITAN_PRESETS: dict[str, TitanPreset] = {
    # Buque insignia A @ 1.920 M: MoE fino 160×128 top-6 + shared 448 + entrada plena parcial (128 comp)
    # + atención híbrida (8×W128 + 2×W256 + 4×Global) + lex_v6 524k×32 + Post-Engram + Char-Ngram + 2+2 Cache + AdEMAMix.
    "titan_a1920": TitanPreset(
        name="titan_a1920",
        description="Titán v3-A (1.920 M · 14L×320, 128 cols comp., MoE-160×128 top-6 + s448, lex524k×32 + PostEngram + CharNg + Cache)",
        max_rows=1_920_000,
        batch=128,
        default_micro=16,
        lr_muon=0.016,
        lr_tokens=0.009,
        lr_lex=0.008,
        lr_head=0.0018,
        lr_floor=0.005,
        ema_rate=0.004,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            **_A1920_BASE,
            moe_experts=160,
            moe_topk=6,
            moe_expert_dim=128,
        ),
    ),
    # Variante rápida A @ 1.920 M: MoE-64×256 top-3 (menos sobrecoste de despacho en GB10, misma anchura activa 768)
    "titan_a1920_top3": TitanPreset(
        name="titan_a1920_top3",
        description="Titán v3-A Top-3 (1.920 M · 14L×320, 128 cols comp., MoE-64×256 top-3 + s448, lex524k×32 + PostEngram + CharNg + Cache)",
        max_rows=1_920_000,
        batch=128,
        default_micro=16,
        lr_muon=0.016,
        lr_tokens=0.009,
        lr_lex=0.008,
        lr_head=0.0018,
        lr_floor=0.005,
        ema_rate=0.004,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            **_A1920_BASE,
            moe_experts=64,
            moe_topk=3,
            moe_expert_dim=256,
        ),
    ),
    # Variante A @ 1.920 M con MoS residual r=64 exacto en las 14 capas (shared=384 financia +12,3 PF de MoS-r64 < 292 PF)
    "titan_a1920_mos": TitanPreset(
        name="titan_a1920_mos",
        description="Titán v3-A MoS (1.920 M · 14L×320, 128 cols comp., MoE-160×128 top-6 + s384 + MoS-r64 + PostEngram + CharNg)",
        max_rows=1_920_000,
        batch=128,
        default_micro=16,
        lr_muon=0.016,
        lr_tokens=0.009,
        lr_lex=0.008,
        lr_head=0.0018,
        lr_floor=0.005,
        ema_rate=0.004,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            **{**_A1920_BASE,
               "moe_shared_dim": 384,
               "moe_experts": 160,
               "moe_topk": 6,
               "moe_expert_dim": 128,
               "mos_rank": 64},
        ),
    ),
    # Buque insignia OFICIAL #1 (v3.1 · 500.000 filas estrictas, filas_repetidas=0, B=50 / 10.000 pasos):
    # 18L×640 pleno, atención desacoplada Q=512/KV=256 (14×W256+4×Global), MoE-64×192 top-6 + s1024,
    # MoS-r64, lex_v6 524k×48 + PLE-48, PostEngram 262k×24, Char-Ngram, 4 cabezas de copia (cache=0), Canon k=8.
    "titan_c500_v31": TitanPreset(
        name="titan_c500_v31",
        description="Titán v3.1-C Oficial (500 M estrictos · 18L×640 Q=512/KV=256 B=50, MoE-64×192 top-6 + s1024, MoS-r64, lex524k×48 + PLE48 + PostEngram24 + CharNg + Canon8)",
        max_rows=500_000,
        batch=50,
        default_micro=25,
        lr_muon=0.0095,
        lr_tokens=0.0070,
        lr_lex=0.0065,
        lr_head=0.0014,
        lr_floor=0.005,
        ema_rate=0.002,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            hidden_size=640,
            embed_dim=0,
            shared_emb_cols=0,
            num_hidden_layers=18,
            attn_dim=512,
            head_dim=64,
            num_kv_heads=4,
            sdpa_query_block=128,
            layer_windows=_C18_WINDOWS,
            moe_layers=tuple(range(18)),
            moe_experts=64,
            moe_topk=6,
            moe_shared_dim=1024,
            moe_shared_gate=True,
            moe_expert_dim=192,
            moe_spline_experts=True,
            moe_aux_weight=0.005,
            moe_bias_balance=True,
            canon_kernel=8,
            use_char_ngrams=True,
            char_buckets=16384,
            char_dim=32,
            max_char_ngrams=12,
            lex_buckets_2g=524288,
            lex_buckets_3g=524288,
            lex_buckets_4g=65536,
            lex_half_dim=48,
            use_morph_tables=True,
            lex_ple_rank=48,
            use_post_engram=True,
            post_engram_buckets_2g=262144,
            post_engram_buckets_3g=262144,
            post_engram_dim=24,
            rosa_layer0=True,
            rosa_canon_fallback=True,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            cache_heads=0,
            pointer_multilayer=True,
            mos_rank=64,
            use_cont_branch=True,
            use_canon_suffix_branch=True,
            suffix_discount_v5=True,
        ),
    ),
    # Variante A v3.1 (1.920 M IsoFLOP, Datos ampliados): todas las victorias Fase 1B (MoS-r64 + maxlex 48/24 + cache=0 + Canon8)
    "titan_a1920_v31": TitanPreset(
        name="titan_a1920_v31",
        description="Titán v3.1-A (1.920 M · 14L×320, 128 cols comp., MoE-160×128 top-6 + s384, MoS-r64, lex524k×48 + PostEngram24 + CharNg + cache=0 + Canon8)",
        max_rows=1_920_000,
        batch=128,
        default_micro=32,
        lr_muon=0.016,
        lr_tokens=0.009,
        lr_lex=0.008,
        lr_head=0.0018,
        lr_floor=0.005,
        ema_rate=0.004,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            **{**_A1920_BASE,
               "canon_kernel": 8,
               "moe_shared_dim": 384,
               "moe_experts": 160,
               "moe_topk": 6,
               "moe_expert_dim": 128,
               "lex_half_dim": 48,
               "post_engram_dim": 24,
               "cache_heads": 0,
               "mos_rank": 64},
        ),
    ),
    # Buque insignia C @ 500 M estrictos (solo shard 0, cero riesgo Issue #17):
    # 16L×640, entrada y salida PLENAS independientes (640/640), 12×W256 + 4×Global, MoE-64×224 top-6 + shared 1152,
    # lex_v6 524k×32 + Post-Engram 24 + Char-Ngram + Cache + MoS-r64 + AdEMAMix!
    "titan_c500": TitanPreset(
        name="titan_c500",
        description="Titán v3-C (500 M estrictos · 16L×640 pleno, MoE-64×224 top-6 + s1152, lex524k×32 + PostEngram + CharNg + MoS-r64)",
        max_rows=500_000,
        batch=100,
        default_micro=10,
        lr_muon=0.011,
        lr_tokens=0.0075,
        lr_lex=0.0065,
        lr_head=0.0015,
        lr_floor=0.03,
        ema_rate=0.006,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            hidden_size=640,
            embed_dim=0,
            shared_emb_cols=0,
            num_hidden_layers=16,
            attn_dim=640,
            head_dim=64,
            num_kv_heads=5,
            sdpa_query_block=128,
            layer_windows=_C16_WINDOWS,
            moe_layers=tuple(range(16)),
            moe_experts=64,
            moe_topk=6,
            moe_shared_dim=1152,
            moe_shared_gate=True,
            moe_expert_dim=224,
            moe_spline_experts=True,
            moe_aux_weight=0.005,
            moe_bias_balance=True,
            use_char_ngrams=True,
            char_buckets=16384,
            char_dim=32,
            max_char_ngrams=12,
            lex_buckets_2g=524288,
            lex_buckets_3g=524288,
            lex_buckets_4g=65536,
            lex_half_dim=32,
            use_morph_tables=True,
            lex_ple_rank=32,
            use_post_engram=True,
            post_engram_buckets_2g=262144,
            post_engram_buckets_3g=262144,
            post_engram_dim=24,
            rosa_layer0=True,
            rosa_canon_fallback=True,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            cache_heads=2,
            pointer_multilayer=True,
            mos_rank=64,
            use_cont_branch=True,
            use_canon_suffix_branch=True,
            suffix_discount_v5=True,
        ),
    ),
    # Variante rápida C @ 500 M estrictos con MoE-24×448 top-3 (misma anchura activa 1344 que 64×224 top-6, <293 PF)
    "titan_c500_top3": TitanPreset(
        name="titan_c500_top3",
        description="Titán v3-C Top-3 (500 M estrictos · 16L×640 pleno, MoE-24×448 top-3 + s1152, lex524k×32 + PostEngram + CharNg + MoS-r64)",
        max_rows=500_000,
        batch=100,
        default_micro=10,
        lr_muon=0.011,
        lr_tokens=0.0075,
        lr_lex=0.0065,
        lr_head=0.0015,
        lr_floor=0.03,
        ema_rate=0.006,
        decay_frac=0.40,
        lang_alpha_mid=0.60,
        byte_lang_beta_mid=0.50,
        wiki_boost_mid=1.60,
        lang_alpha_cool=0.85,
        byte_lang_beta_cool=0.70,
        wiki_boost_cool=2.80,
        model_kwargs=dict(
            hidden_size=640,
            embed_dim=0,
            shared_emb_cols=0,
            num_hidden_layers=16,
            attn_dim=640,
            head_dim=64,
            num_kv_heads=5,
            sdpa_query_block=128,
            layer_windows=_C16_WINDOWS,
            moe_layers=tuple(range(16)),
            moe_experts=24,
            moe_topk=3,
            moe_shared_dim=1152,
            moe_shared_gate=True,
            moe_expert_dim=448,
            moe_spline_experts=True,
            moe_aux_weight=0.005,
            moe_bias_balance=True,
            use_char_ngrams=True,
            char_buckets=16384,
            char_dim=32,
            max_char_ngrams=12,
            lex_buckets_2g=524288,
            lex_buckets_3g=524288,
            lex_buckets_4g=65536,
            lex_half_dim=32,
            use_morph_tables=True,
            lex_ple_rank=32,
            use_post_engram=True,
            post_engram_buckets_2g=262144,
            post_engram_buckets_3g=262144,
            post_engram_dim=24,
            rosa_layer0=True,
            rosa_canon_fallback=True,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            cache_heads=2,
            pointer_multilayer=True,
            mos_rank=64,
            use_cont_branch=True,
            use_canon_suffix_branch=True,
            suffix_discount_v5=True,
        ),
    ),
}


def build_titan_preset(preset_name: str, **overrides) -> tuple[TitanPreset, GolfoTitanLM]:
    if preset_name not in TITAN_PRESETS:
        raise ValueError(f"Preset v3 desconocido: {preset_name}. Opciones: {sorted(TITAN_PRESETS)}")
    preset = TITAN_PRESETS[preset_name]
    kw = dict(preset.model_kwargs)
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return preset, GolfoTitanLM(TitanConfig(**kw))


def _layer_sdpa_pairs(seq_len: int, blk: int, win: int) -> tuple[int, int]:
    """Devuelve (pares_ideales, pares_bloques_reales) para una capa con ventana `win` (0=global)."""
    if win <= 0 or win >= seq_len:
        ideal = seq_len * (seq_len + 1) // 2
    else:
        ideal = win * seq_len - win * (win - 1) // 2
    if blk <= 0 or seq_len <= blk:
        return ideal, seq_len * seq_len
    total = 0
    for i in range(0, seq_len, blk):
        j = min(seq_len, i + blk)
        k0 = max(0, i - win + 1) if win > 0 else 0
        total += (j - i) * (j - k0)
    return ideal, total


def _extras_and_params_v3(net: GolfoTitanLM, opt: TitanOptim, max_rows: int, batch: int, seq_len: int = SEQ_LEN) -> dict:
    c = net.config
    steps = max_rows // batch
    tokens = steps * batch * seq_len
    n_tot = sum(p.numel() for p in net.parameters())
    n_buf_pers = sum(v.numel() for v in net.state_dict().values()) - n_tot

    inactive_exp = 0
    for layer in net.layers:
        if layer.is_moe:
            inactive_exp += (layer.moe_experts - layer.moe_topk) * (layer.w_up[0].numel() + layer.w_down[0].numel())

    # Tablas auxiliares con acceso disperso (convención líder: 1 fila activa por tabla, o max_char_ngrams filas en char_ng)
    sparse_tables = list(net.lex_embs)
    for tbl in (net.morph_suf2, net.morph_suf3, net.morph_suf4, net.morph_pre3):
        if tbl is not None:
            sparse_tables.append(tbl)
    if net.post_engram is not None:
        sparse_tables.extend(list(net.post_engram.embs))

    sparse_table_params = sum(t.weight.numel() for t in sparse_tables)
    sparse_row_params = sum(t.embedding_dim for t in sparse_tables)
    if net.char_ng_emb is not None:
        sparse_table_params += net.char_ng_emb.weight.numel()
        sparse_row_params += c.max_char_ngrams * net.char_ng_emb.embedding_dim

    n_sparse = len(sparse_tables) + (c.max_char_ngrams if net.char_ng_emb is not None else 0)
    n_act_todas = n_tot - inactive_exp
    n_act_fila = n_act_todas - (sparse_table_params - sparse_row_params)

    canon_params = sum(p.numel() for n, p in net.named_parameters() if ("canon_" in n or "dw_conv" in n))
    ns_trunk_step, ns_exp_step = opt.muon_flops_per_step()
    ns_trunk = ns_trunk_step * steps
    ns_exp = ns_exp_step * steps
    canon_flops = 6 * canon_params * tokens
    rosa_mult = (1 if c.rosa_layer0 else 0) + (1 if c.rosa_mid_canon else 0)
    rosa_flops = rosa_mult * 64 * seq_len * tokens
    idx_flops = 16 * n_sparse * tokens
    ema_flops = 3 * (n_tot + sum(l.moe_experts for l in net.layers if l.is_moe)) * steps
    ademamix_flops = opt.ademamix_extra_flops_per_step() * steps
    extras_x = ns_trunk + ns_exp + canon_flops + rosa_flops + idx_flops + ema_flops + ademamix_flops

    return {
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "parametros_totales": n_tot,
        "buffers_persistentes": n_buf_pers,
        "ratio_buffers_persistentes": round(n_buf_pers / max(1, n_tot), 6),
        "parametros_activos_fila": n_act_fila,
        "parametros_activos_todas": n_act_todas,
        "parametros_tablas_dispersas": sparse_table_params,
        "flops_6nd_fila": 6 * n_act_fila * tokens,
        "flops_6nd_todas": 6 * n_act_todas * tokens,
        "extras_x": extras_x,
        "ns_trunk": ns_trunk,
        "ns_exp": ns_exp,
        "canon_flops": canon_flops,
        "rosa_flops": rosa_flops,
        "idx_flops": idx_flops,
        "ema_flops": ema_flops,
        "ademamix_flops": ademamix_flops,
    }


def static_budget_v3(net: GolfoTitanLM, opt: TitanOptim, max_rows: int, batch: int, seq_len: int = SEQ_LEN) -> dict:
    """Contabilidad analítica exacta por capa (incluyendo ventanas deslizantes, Post-Engram, Char-Ngram y MoS)."""
    c = net.config
    info = _extras_and_params_v3(net, opt, max_rows, batch, seq_len)
    tokens = info["tokens"]
    eff_a = c.attn_dim if c.attn_dim > 0 else c.hidden_size

    # Matrices lineales activas M (excluyendo tablas lookup, escalas/sesgos 2D elemento a elemento y router_stats)
    skip_exact = {"tokens.weight", "unet_scales", "ptr_dist_bias", "ptr_lex_bias_h"}
    skip_prefix = ("lex_embs.", "morph_", "post_engram.embs.", "char_ng_emb.")
    m_mat = 0
    stats_w = 0
    for name, p in net.named_parameters():
        if name in skip_exact or name.startswith(skip_prefix):
            continue
        if name == "router_stats.weight":
            stats_w += p.numel()
            continue
        if p.ndim == 3 and name.endswith((".w_up", ".w_down")):
            m_mat += c.moe_topk * p[0].numel()
        elif p.ndim == 2 and "canon_" not in name and "dw_conv" not in name and "spline_coeff" not in name:
            m_mat += p.numel()
        elif name.endswith(".gate") and p.ndim == 1:
            m_mat += p.numel()

    mat_flops = (6 * m_mat + 4 * stats_w) * tokens
    ptr_qk = 6 * c.pointer * seq_len * tokens

    pairs_ideal_sum = 0
    pairs_blk_sum = 0
    for w in c.layer_windows:
        pi, pb = _layer_sdpa_pairs(seq_len, c.sdpa_query_block, w)
        pairs_ideal_sum += pi
        pairs_blk_sum += pb

    n_rows = tokens // seq_len
    sdpa_ideal = 12 * eff_a * pairs_ideal_sum * n_rows
    sdpa_blk = 12 * eff_a * pairs_blk_sum * n_rows
    sdpa_recomp_blk = 2 * eff_a * pairs_blk_sum * n_rows
    attnres_flops = (12 * c.num_hidden_layers * c.hidden_size * tokens) if c.attnres_final else 0

    x_extra = info["extras_x"]
    causal_ideal = mat_flops + ptr_qk + sdpa_ideal + attnres_flops + x_extra
    math_blk = mat_flops + ptr_qk + sdpa_blk + attnres_flops + x_extra
    math_blk_recomp = math_blk + sdpa_recomp_blk

    worst = max(info["flops_6nd_fila"], math_blk_recomp)
    return {
        **{k: info[k] for k in (
            "tokens", "steps", "batch", "parametros_totales", "buffers_persistentes",
            "ratio_buffers_persistentes", "parametros_activos_fila", "parametros_activos_todas",
            "parametros_tablas_dispersas", "flops_6nd_fila", "flops_6nd_todas",
        )},
        "flops_6nd_fila_mas_x": info["flops_6nd_fila"] + x_extra,
        "flops_causal_ideal": causal_ideal,
        "flops_math_bloques": math_blk,
        "flops_math_bloques_recomp_qk": math_blk_recomp,
        "flops_max_convencion_lider": worst,
        "margen_lider_pf": round((MINIGOLFO_CAP - worst) / 1e15, 3),
        "pasa_verificar_buffers": info["ratio_buffers_persistentes"] < 0.001,
        "desglose_pf": {
            "proyecciones": round(mat_flops / 1e15, 4),
            "puntero_qk_completo": round(ptr_qk / 1e15, 4),
            "sdpa_bloques_math": round(sdpa_blk / 1e15, 4),
            "sdpa_recomp_qk": round(sdpa_recomp_blk / 1e15, 4),
            "ns_tronco": round(info["ns_trunk"] / 1e15, 4),
            "ns_expertos": round(info["ns_exp"] / 1e15, 4),
            "canon_rosa_ema_idx_ademamix": round(
                (info["canon_flops"] + info["rosa_flops"] + info["ema_flops"] + info["idx_flops"] + info["ademamix_flops"]) / 1e15,
                4,
            ),
            "attnres_final": round(attnres_flops / 1e15, 4),
        },
    }


def audit_flops_live_v3(net: GolfoTitanLM, opt: TitanOptim, max_rows: int, batch: int, seq_len: int = SEQ_LEN) -> dict:
    """Auditoría real FlopCounterMode MATH por bloques forzando F.linear en expertos (evita omisión de grouped_mm)."""
    c = net.config
    dev = next(net.parameters()).device
    info = _extras_and_params_v3(net, opt, max_rows, batch, seq_len)
    was_train = net.training
    net.train()
    net.set_force_fallback_moe(True)
    net.reset_load_accum()
    net.zero_grad(set_to_none=True)

    ids = torch.randint(2, c.vocab_size, (1, seq_len), device=dev)
    y = torch.randint(2, c.vocab_size, (1, seq_len), device=dev)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as fc:
                loss, _ = net.objective(ids, y)
                loss.backward()
        row_flops = int(fc.get_total_flops())
    finally:
        net.set_force_fallback_moe(False)
        net.zero_grad(set_to_none=True)
        net.reset_load_accum()
        if not was_train:
            net.eval()

    eff_a = c.attn_dim if c.attn_dim > 0 else c.hidden_size
    pairs_blk_sum = sum(_layer_sdpa_pairs(seq_len, c.sdpa_query_block, w)[1] for w in c.layer_windows)
    n_rows = info["tokens"] // seq_len
    sdpa_recomp_blk = 2 * eff_a * pairs_blk_sum * n_rows
    fc_total = row_flops * n_rows + info["extras_x"]
    fc_recomp = fc_total + sdpa_recomp_blk
    return {
        "row_flops_math_bloques": row_flops,
        "flops_fc_bloques_mas_x": fc_total,
        "flops_fc_bloques_recomp_qk": fc_recomp,
        "flops_6nd_fila": info["flops_6nd_fila"],
        "flops_6nd_fila_mas_x": info["flops_6nd_fila"] + info["extras_x"],
        "within_300pf": max(info["flops_6nd_fila"], fc_recomp) <= MINIGOLFO_CAP,
        "within_295pf": max(info["flops_6nd_fila"], fc_recomp) <= SAFETY_CAP,
    }
