"""GolfoUltra configuration (self-contained: stdlib + transformers only).

Every architectural component has its own flag so that ablations can switch each one off cleanly.
The defaults describe the Minigolfo reference model: 12 layers, d=384, attention Q=256 (4x64) / KV=128 (2x64),
512 routed ReLU^2 experts x 192 (top-3) + one shared expert x 384 in every layer, 8 hashed n-gram tables
(8 x 262k x 64) with PLE re-injection, and the causal output mixture (generator + 4 pointer heads + 4 suffix
branches). The context is fixed at 1,000 tokens for training and evaluation.

The v2 options (router_type, lm_head_moe_experts, use_morph_embed, use_induction_pointer, use_canon_suffix,
use_doc_cache, lex_table_preset, norm_embed, lex_table_init_std, lex_gate_bias_init, lex_proj_zero_init) all
default to the v1 behaviour: a config that does not set them builds exactly the v1 model.

The v3 options (use_rosa, use_rosa_mid, use_multilayer_pointer, use_extended_suffix, use_dynamic_k, ffn_act) also
default off: a v1 or v2 config builds exactly the same model as before.

The v4 options (use_output_lex, lex_num_hashes, lex_num_tables 9..12, use_token_lag, use_logit_calib, z_loss_coef)
also default off: a v1, v2 or v3 config builds exactly the same model (and the same config dict) as before.

The v5 options (use_bigram_logits, bigram_gate_bias_init, use_attn_res, output_lex_preset) also default off. to_dict()
leaves them out while they are at their defaults, so a v1..v4 config serialises exactly as before.

The v5.5 options (lex_dropout, resid_dropout, routed_scaling_factor, swa_tile_aligned, moe_group_align) default to the
v5 behaviour and are left out of to_dict() at their defaults too (V55_DEFAULTS).

The v6 options (per_layer_num_experts / per_layer_top_k / per_layer_shared_intermediate, moe_latent_dim, router_type
token_hybrid, mixture_fusion, use_copy_pos_feats, use_mid_lex + mid_lex_*, lm_head_freq_split / lm_head_tail_dim)
default to the v5.5 behaviour and are left out of to_dict() at their defaults (V6_DEFAULTS).

The v7 options (routed_dropout, lex_whole_table_drop, use_final_skips + final_skip_layers / final_backout_layer,
use_delta_readout + delta_readout_heads / delta_readout_dim, use_long_suffix_16, use_copy_abstain +
copy_abstain_hidden, use_hybrid_copy_logit + hybrid_copy_eps_init) default to the v6 behaviour and are left out of
to_dict() at their defaults (V7_DEFAULTS). lex_table_preset "262k_10" (10 tables: the 8 v1 tables + canon_5g +
suf4_2g, sizes = the 10 largest primes below 2^18) is a new value of an existing key.

The v7.1 options (use_doc_trigger + doc_trigger_rank / doc_trigger_mode, use_signed_engram + engram_layers /
engram_post / engram_dim / engram_num_tables, use_sym_value_tables + sym_value_pairs) default to the v7 behaviour and
are left out of to_dict() at their defaults (V71_DEFAULTS).

The v8 options (shared_gate_scale_2, router_aux_mean / router_aux_softmax / router_bias_in_logits /
router_starved_floor, use_lex_mid_inject + lex_mid_layer, use_morph_to_head, use_mos_morph + mos_rank,
lm_head_init_std, logit_calib_mode, use_soft_xsa, pointer_scale, use_doc_routing + doc_routing_rank,
use_doc_trig_gate + doc_trig_gate_init) default to the v7.1 behaviour and are left out of to_dict() at their defaults
(V8_DEFAULTS). ffn_act "splinekan7_w7" (the #212 per-channel 9-coefficient spline) is a new value of an existing key.
"""
from transformers import PretrainedConfig

# The 8 largest primes below 2^18 (262097 = 11 * 23827 is not prime, hence 262079), 2^19, 2^20 and 2^21.
LEX_PRIMES_262K = [262139, 262133, 262127, 262121, 262111, 262109, 262103, 262079]
LEX_PRIMES_524K = [524287, 524269, 524261, 524257, 524243, 524231, 524221, 524219]
LEX_PRIMES_1M = [1048573, 1048571, 1048559, 1048549, 1048517, 1048507, 1048447, 1048433]
LEX_PRIMES_2M = [2097143, 2097133, 2097131, 2097097, 2097091, 2097083, 2097047, 2097041]
LEX_PRIME_PRESETS = {"262k": LEX_PRIMES_262K, "524k": LEX_PRIMES_524K, "1m": LEX_PRIMES_1M, "2m": LEX_PRIMES_2M}
# v4: the next 4 largest primes below each power of 2 (primes 9..12), used only when lex_num_tables > 8.
LEX_PRIMES_EXT = {"262k": [262069, 262051, 262049, 262027], "524k": [524203, 524201, 524197, 524189],
                  "1m": [1048423, 1048391, 1048387, 1048367], "2m": [2097031, 2097023, 2097013, 2096993]}
MAX_LEX_TABLES = 12
# v7 lex_table_preset "262k_10": the 10 largest primes below 2^18 and its own table list (modeling LEX_TABLES_262K_10)
LEX_262K_10 = "262k_10"
LEX_PRIMES_262K_10 = LEX_PRIMES_262K + LEX_PRIMES_EXT["262k"][:2]
LEX_TABLE_PRESETS = tuple(LEX_PRIME_PRESETS) + (LEX_262K_10,)
MAX_LEX_HASHES = 4
OUTPUT_LEX_TABLE_IDS = (0, 1, 3, 4)       # raw_2g, raw_3g, canon_3g, canon_4g (LEX_TABLES order)
ROUTER_TYPES = ("linear", "lowrank", "product_key")
ALL_ROUTER_TYPES = ROUTER_TYPES + ("token_hybrid",)   # v6 token_hybrid (ROUTER_TYPES keeps the v2 set)
MIXTURE_FUSIONS = ("convex", "log_linear")
FFN_ACTS = ("relu2", "splinekan7", "splinekan7_w7")   # v8: splinekan7_w7 (#212 per-channel)
# v5 keys and their defaults (left out of to_dict() while at these values)
V5_DEFAULTS = {"use_bigram_logits": False, "bigram_gate_bias_init": -2.0, "use_attn_res": False,
               "output_lex_preset": ""}
# v5.5 keys and their defaults (left out of to_dict() while at these values)
V55_DEFAULTS = {"lex_dropout": 0.0, "resid_dropout": 0.0, "routed_scaling_factor": 1.0, "swa_tile_aligned": False,
                "moe_group_align": 16}
# v6 keys and their defaults (left out of to_dict() while at these values)
V6_DEFAULTS = {"per_layer_num_experts": None, "per_layer_top_k": None, "per_layer_shared_intermediate": None,
               "moe_latent_dim": 0, "mixture_fusion": "convex", "use_copy_pos_feats": False, "use_mid_lex": False,
               "mid_lex_layer": -1, "mid_lex_dim": 64, "mid_lex_preset": "524k", "mid_lex_tables": 4,
               "lm_head_freq_split": 0, "lm_head_tail_dim": 160}
# v7 keys and their defaults (left out of to_dict() while at these values)
V7_DEFAULTS = {"routed_dropout": 0.0, "lex_whole_table_drop": 0.0, "use_final_skips": False,
               "final_skip_layers": None, "final_backout_layer": None, "use_delta_readout": False,
               "delta_readout_heads": 2, "delta_readout_dim": 128, "use_long_suffix_16": False,
               "use_copy_abstain": False, "copy_abstain_hidden": 64, "use_hybrid_copy_logit": False,
               "hybrid_copy_eps_init": 0.015}
# v7.1 keys and their defaults (left out of to_dict() while at these values)
V71_DEFAULTS = {"use_doc_trigger": False, "doc_trigger_rank": 128, "doc_trigger_mode": "bottleneck",
                "use_signed_engram": False, "engram_layers": None, "engram_post": True, "engram_dim": 32,
                "engram_num_tables": 6, "use_sym_value_tables": False, "sym_value_pairs": 2}
# v8 keys and their defaults (left out of to_dict() while at these values)
V8_DEFAULTS = {"shared_gate_scale_2": False, "router_aux_mean": False, "router_aux_softmax": False,
               "router_bias_in_logits": False, "router_starved_floor": 0.0, "use_lex_mid_inject": False,
               "lex_mid_layer": -1, "use_morph_to_head": False, "use_mos_morph": False, "mos_rank": 48,
               "lm_head_init_std": None, "logit_calib_mode": "linear", "use_soft_xsa": False, "pointer_scale": 1.0,
               "use_doc_routing": False, "doc_routing_rank": 32, "use_doc_trig_gate": False,
               "doc_trig_gate_init": 0.0}
LOGIT_CALIB_MODES = ("linear", "logsigmoid")
DOC_TRIGGER_MODES = ("bottleneck", "direct_vocab")
ENGRAM_MAX_TABLES = 6                      # v7.1 signed Engram: 6 n-gram hash formulas (#212 EngramModule)
LONG_SUFFIX_MIN, LONG_SUFFIX_MAX = 5, 16   # v7 use_long_suffix_16: exact suffix matches of 5..16 tokens


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin (the first 12 prime bases are exact for n < 3.3e24)."""
    n = int(n)
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n < 2:
        return False
    for p in bases:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def product_key_factors(num_experts: int) -> tuple[int, int]:
    """E = e1 * e2 with e1 = 2 ** floor(log2(E) / 2): 512 = 16 * 32, 1024 = 32 * 32, 2048 = 32 * 64."""
    e1 = 2 ** ((num_experts.bit_length() - 1) // 2)
    e2 = num_experts // e1
    assert e1 * e2 == num_experts, f"product_key router needs num_experts divisible by {e1}"
    return e1, e2


def _largest_primes_below(n: int, count: int) -> list:
    """The `count` largest primes < n, in decreasing order."""
    out, m = [], int(n) - 1
    while len(out) < count:
        assert m >= 2, "not enough primes below n"
        if _is_prime(m):
            out.append(m)
        m -= 1
    return out


def lex_subtable_primes(prime: int, num_hashes: int) -> list:
    """Sub-table sizes of one lexical table with num_hashes > 1 hashes: the num_hashes largest primes below
    prime // num_hashes (same total rows as one table of `prime`, up to rounding). num_hashes == 1: [prime]."""
    if num_hashes == 1:
        return [int(prime)]
    return _largest_primes_below(int(prime) // num_hashes, num_hashes)


class GolfoUltraConfig(PretrainedConfig):
    model_type = "golfo_ultra"

    def __init__(
        self,
        vocab_size: int = 16384,
        max_position_embeddings: int = 1000,
        # backbone
        hidden_size: int = 384,
        num_hidden_layers: int = 12,
        q_dim: int = 256,
        kv_dim: int = 128,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        head_dim: int = 64,
        rope_theta: float = 10000.0,
        partial_rotary_factor: float = 1.0,
        rms_norm_eps: float = 1e-6,
        qk_gain_init: float = 1.0,
        # attention FLOP savers
        swa_window: int = 0,               # 0 = every layer full causal; >0 = sliding window on non-global layers
        swa_global_every: int = 4,         # layers with (l + 1) % swa_global_every == 0 stay full causal
        use_cla: bool = False,             # odd layers reuse (k, v) of layer l - 1
        attn_block_size: int = 0,          # flex BlockMask block; 0 = 128, or 64 when swa_window == 128
        attn_impl: str = "auto",           # auto (flex when training on CUDA, else SDPA) | flex | sdpa
        # backbone blocks
        use_canon: bool = True,
        canon_kernel_size: int = 4,
        use_value_res: bool = True,
        value_res_init: float = 0.15,
        use_xsa: bool = True,
        use_head_gate: bool = True,
        use_unet_skips: bool = True,
        norm_embed: bool = False,          # x_tok = rms_norm(embed_tokens(ids)) (RMS 1, the residual scale)
        # output head
        lm_head_bottleneck_dim: int = 0,
        lm_head_moe_experts: int = 0,      # >0: sparse routed low-rank logit experts added to the generator logits
        lm_head_moe_topk: int = 2,
        lm_head_moe_rank: int = 64,
        # MoE (every layer)
        num_experts: int = 512,
        num_experts_per_tok: int = 3,
        moe_intermediate_size: int = 192,
        shared_intermediate_size: int = 384,
        n_shared_experts: int = 1,
        shared_expert_gated: bool = False,
        moe_impl: str = "auto",            # auto (torch._grouped_mm for bf16 on CUDA, else loop) | grouped | loop
        router_type: str = "linear",       # linear | lowrank (d -> router_rank -> E) | product_key (E = e1 * e2)
        router_rank: int = 64,
        aux_loss_coef: float = 0.0,        # Switch load-balance loss (training only)
        router_logit_l2_coef: float = 0.0,  # coef * mean(router_logits ** 2) (training only)
        bias_update_speed: float = 1e-3,   # aux-loss-free expert-bias step
        center_router_bias: bool = False,
        use_dynamic_k: bool = False,       # per-token k: top-k_max slots kept while biased score > router_threshold
        dynamic_k_min: int = 1,            # slots always kept
        dynamic_k_max: int = 8,            # slots considered (the target is num_experts_per_tok)
        dynamic_k_pid_speed: float = 0.005,  # router_threshold += speed * (mean k - target k) per optimizer step
        ffn_act: str = "relu2",            # relu2 | splinekan7 (relu2 + 7 learned quadratic-spline knots per layer)
        # lexical n-gram memory + per-layer embeddings
        use_lexical_memory: bool = True,
        lex_num_tables: int = 8,           # 1..12 (tables 9..12: raw_4g, canon_5g, canon_skip3g, suf3_3g)
        lex_table_primes: list | None = None,  # None = the lex_table_preset list
        lex_num_hashes: int = 1,           # >1: each table = that many hashed sub-tables (~prime / H rows), summed
        lex_table_preset: str = "262k",    # 262k | 524k | 1m | 2m: 8 primes just below 2^18 / 2^19 / 2^20 / 2^21;
                                           # v7 262k_10: 10 tables (v1 8 + canon_5g + suf4_2g), lex_num_tables=10
        lex_embed_dim: int = 64,
        lex_table_init_std: float = 1.0,   # lex (and morph) table rows N(0, std); v1: 1.0
        lex_gate_bias_init: float | None = None,  # None = v1 (nn.Linear default bias init); a float fills it
        lex_proj_zero_init: bool = False,  # zero-init lex.proj (the lexical injection starts at exactly 0)
        use_ple: bool = True,              # only active together with use_lexical_memory
        # v4: pre-head lexical shortcut (needs use_lexical_memory and lex_num_tables >= 5)
        use_output_lex: bool = False,      # z_head += out_lex_proj(gated rms(out_lex_tables[k](lex indices of k)))
        output_lex_dim: int = 64,
        output_lex_tables: int = 4,        # the first n of OUTPUT_LEX_TABLE_IDS (raw_2g, raw_3g, canon_3g, canon_4g)
        use_token_lag: bool = False,       # x_tok += a1 * x_tok[t - 1] + a2 * x_tok[t - 2] (same document, a = 0 init)
        use_logit_calib: bool = False,     # generator logits *= logit_scale (1 at init)
        z_loss_coef: float = 0.0,          # training: + coef * mean over targets of logsumexp(generator logits)^2
        # v5
        output_lex_preset: str = "",       # "" = the lex_table_preset sizes; 262k | 524k | 1m | 2m: own table sizes
        use_bigram_logits: bool = False,   # generator logits += 2 sigmoid(bigram_gate(hn)) * bigram_logits[ids] (V x V)
        bigram_gate_bias_init: float = -2.0,
        use_attn_res: bool = False,        # depth-wise attention residuals: softmax mix of [h0, delta_0..] per layer
        # v5.5
        lex_dropout: float = 0.0,          # training: dropout on the gated lexical rows before lex.proj, the PLE input
                                           # (before lex.ple_down) and the gated output-lex rows (before out_lex_proj)
        resid_dropout: float = 0.0,        # training: dropout on the attention and MoE outputs added to the residual
        routed_scaling_factor: float = 1.0,  # routed-expert output *= factor (DeepSeek-V3: 2.5); the shared expert not
        swa_tile_aligned: bool = False,    # SWA layers see whole block_size tiles: keys from the start of the tile
                                           # swa_window // block_size tiles before the query's (same executed tiles)
        moe_group_align: int = 16,         # rows of every expert group padded to a multiple of this (8: bf16 minimum)
        # v6
        per_layer_num_experts: list | None = None,  # length L: routed experts of layer l (overrides num_experts)
        per_layer_top_k: list | None = None,        # length L: top-k of layer l (overrides num_experts_per_tok)
        per_layer_shared_intermediate: list | None = None,  # length L: shared-expert width of layer l (overrides
                                           # shared_intermediate_size * n_shared_experts; 0 = no shared expert)
        moe_latent_dim: int = 0,           # >0: router + routed experts work in a d_lat latent (latent_down -> rms ->
                                           # experts -> latent_up); the shared expert stays full width
        mixture_fusion: str = "convex",    # convex | log_linear (gen logits + gated log1p(p_k / eps_k) evidence)
        use_copy_pos_feats: bool = False,  # mixture gate += proj([log1p(doc position) / log 1000,
                                           # log1p(longest suffix match) / log 32]) (zero-init projection)
        use_mid_lex: bool = False,         # context-gated n-gram readout injected before layer mid_lex_layer
        mid_lex_layer: int = -1,           # -1 = L // 2
        mid_lex_dim: int = 64,
        mid_lex_preset: str = "524k",      # own table sizes (indexed with the raw lexical hashes modulo these primes)
        mid_lex_tables: int = 4,           # the first n of OUTPUT_LEX_TABLE_IDS (raw_2g, raw_3g, canon_3g, canon_4g)
        lm_head_freq_split: int = 0,       # >0: logits = cat(lm_head_top(x) [split], lm_head_tail_up(rms(
                                           # lm_head_tail_down(x))) [V - split]) (exact softmax over all V)
        lm_head_tail_dim: int = 160,
        # v7
        routed_dropout: float = 0.0,       # training: dropout on the routed-expert output (before the shared expert is
                                           # added); with it, resid_dropout on the MoE covers the shared expert only
        lex_whole_table_drop: float = 0.0,  # training: per token, each lexical table's whole row is dropped with this
                                           # probability (rescaled 1 / (1 - p)) before gating / PLE (lex, mid, out lex)
        use_final_skips: bool = False,     # h_L += sum_i a_i * rms(h_{l_i}) - b * h_{backout} before the final norm
                                           # (zero-init scalars)
        final_skip_layers: list | None = None,  # None = [L // 3 - 1, L // 2 - 1] (layer outputs, 0-based)
        final_backout_layer: int | None = None,  # None = 2 L // 3; -1 = no backout term
        use_delta_readout: bool = False,   # causal delta readout: attention over earlier same-document prediction
                                           # errors rms(embed(ids[j + 1])) W_v - rms(h_j) W_p (j < t), zero-init output
        delta_readout_heads: int = 2,
        delta_readout_dim: int = 128,
        use_long_suffix_16: bool = False,  # + 1 mixture branch: exact suffix matches of 5..16 tokens (ids[j + 1])
        use_copy_abstain: bool = False,    # mixture router += zero-init MLP of per-branch candidate features (modal
                                           # mass, recency, cross-branch agreement, log p_gen(candidate)) and log Z_gen
        copy_abstain_hidden: int = 64,
        use_hybrid_copy_logit: bool = False,  # convex mixture: log p_mix + sum_k g_k log1p(P_k / eps_k) over the
                                           # suffix / cache branches, renormalised (zero-init gates)
        hybrid_copy_eps_init: float = 0.015,  # eps_k = softplus(raw_k) + 1e-3 starts at this value
        # v7.1
        use_doc_trigger: bool = False,     # low-rank bag of the distinct earlier tokens of the document (j < t),
                                           # zero-init projection into the head input or the generator logits
        doc_trigger_rank: int = 128,
        doc_trigger_mode: str = "bottleneck",  # bottleneck: + doc_trig_out(state) [r -> head input width] before
                                           # lm_head; direct_vocab: + doc_trig_out(state) [r -> V] on the logits
        use_signed_engram: bool = False,   # #212 signed Engram: 6 hashed n-gram tables (+-1 sign) per site, context
                                           # dot gate, causal conv 4, zero-init scale, after the engram_layers
        engram_layers: list | None = None,  # None = the mirror pair (L // 3 - 1, L - L // 3) (5 and 12 at L = 18)
        engram_post: bool = True,          # + 1 site after the last layer (before the final skips / delta readout)
        engram_dim: int = 32,
        engram_num_tables: int = 6,
        use_sym_value_tables: bool = False,  # v += gate_l * rms(value_table_i(ids)) per KV head in layers i and
                                           # L - 1 - i (i < sym_value_pairs), zero-init gates
        sym_value_pairs: int = 2,
        # v8
        shared_gate_scale_2: bool = False,  # shared expert *= 2 sigmoid(shared_gate(z)) (#212: exactly 1 at zero init)
        router_aux_mean: bool = False,     # training aux (Switch + router-logit L2) summed over the MoE layers / L
        router_aux_softmax: bool = False,  # Switch balance P_e = mean softmax(router logits) (#212) instead of the
                                           # sigmoid scores normalised per token
        router_bias_in_logits: bool = False,  # top-k of logits + expert_bias (#212 raw-logit space) instead of
                                           # sigmoid(logits) + expert_bias; weights sigmoid(top logits) / sum (clamp 1e-6)
        router_starved_floor: float = 0.0,  # >0: bias step only lifts experts with load / mean < floor (+speed) and
                                           # decays positive biases of experts above the mean (-speed / 4, floor 0)
        use_lex_mid_inject: bool = False,  # #212 mid-depth lexical reinjection: h += lex_mid_proj(cat_k sigmoid(
                                           # lex_mid_gate(rms h) - 2)_k * row_k) with the input lexical rows (zero-init)
        lex_mid_layer: int = -1,           # -1 = L // 2 (before that layer)
        use_morph_to_head: bool = False,   # lm_head weight += morph_to_head(morph mean rows) [V, head input] (zero init)
        use_mos_morph: bool = False,       # 2-component MoS head: p_gen = pi_1 softmax(l1) + pi_2 softmax(mos_b(mos_a(
                                           # hn)) [+ morph rows]), pi = softmax(mos_gate(hn)) (bias 0 / -2, #212)
        mos_rank: int = 48,
        lm_head_init_std: float | None = None,  # None = initializer_range (#212: 0.007)
        logit_calib_mode: str = "linear",  # use_logit_calib: linear (logits * scale) | logsigmoid (logits +
                                           # logsigmoid(a logits + b), a = b = 0 at init, #212)
        use_soft_xsa: bool = False,        # XSA projection scaled per head by clamp(xsa_alpha, 0, 1.5) (init 1, #212)
        pointer_scale: float = 1.0,        # pointer score temperature multiplier (#212: 1.65)
        use_doc_routing: bool = False,     # router logits += doc_route_proj(rms(document state)) per MoE layer
                                           # (zero init); the state is the doc trigger's (use_doc_trigger) or a
                                           # strict same-document sum of doc_route_emb rows (j < t)
        doc_routing_rank: int = 32,        # own document-state width (ignored with use_doc_trigger: its rank)
        use_doc_trig_gate: bool = False,   # doc trigger output *= 2 sigmoid(doc_trig_gate) (a learnable scalar)
        doc_trig_gate_init: float = 0.0,   # doc_trig_gate at init (0: exactly 1)
        ple_dim: int = 32,
        # character n-gram (2-4) embeddings of every vocabulary entry, added to the token embedding
        use_morph_embed: bool = False,
        morph_dim: int = 64,
        morph_max_ngrams: int = 16,
        morph_vocab_size: int = 32768,
        # causal output mixture
        use_output_mixture: bool = True,
        pointer_heads: int = 4,
        pointer_dim: int = 32,             # per head
        pointer_dist_buckets: int = 32,
        num_suffix_branches: int = 4,      # exact 1..k-gram suffix continuation branches (k <= 4)
        suffix_recency_init: float = 1.0,  # softplus(r_k) at init: weight exp(-1.0 * (t - j) / 1000)
        suffix_discount_init: float = -1.0,  # d_k at init: first-occurrence discount sigmoid(-1) = 0.27
        use_induction_pointer: bool = False,  # pointer heads H//2.. predict ids[j + 1] (j < t) instead of ids[j]
        use_canon_suffix: bool = False,    # + num_suffix_branches suffix branches matched on canon_id (needs lex)
        use_doc_cache: bool = False,       # + 1 recency-weighted unigram cache branch over the current document
        doc_cache_decay_init: float = 1.0,  # softplus(cache_decay) at init: weight exp(-1.0 * (t - j) / 1000)
        use_extended_suffix: bool = False,  # + 1 suffix branch (5-gram, 6-gram, skip-bigram) + 2S concentration stats
        use_multilayer_pointer: bool = False,  # pointer head H-2 reads the mid-depth state, head H-1 its keys
        mix_bias_init: list | None = None,  # [gen, ptr_1..H, suf_1..k, csuf_1..k, cache, suf_ext]; None = defaults
        # ROSA: retrieval of the token after the longest earlier suffix match, injected into the residual stream
        use_rosa: bool = False,            # before layer 0: embedding of ids[j* + 1] (orders 2..rosa_max_order)
        rosa_max_order: int = 6,
        use_rosa_mid: bool = False,        # before layer L // 2: hidden state at j* + 1 (canon ids, orders 2..4)
        # init
        initializer_range: float = 0.02,
        embed_init_std: float = 0.02,
        router_init_std: float = 0.006,
        # tokens
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.partial_rotary_factor = partial_rotary_factor
        self.rms_norm_eps = rms_norm_eps
        self.qk_gain_init = qk_gain_init
        self.swa_window = swa_window
        self.swa_global_every = swa_global_every
        self.use_cla = use_cla
        self.attn_block_size = attn_block_size
        self.attn_impl = attn_impl
        self.use_canon = use_canon
        self.canon_kernel_size = canon_kernel_size
        self.use_value_res = use_value_res
        self.value_res_init = value_res_init
        self.use_xsa = use_xsa
        self.use_head_gate = use_head_gate
        self.use_unet_skips = use_unet_skips
        self.norm_embed = norm_embed
        self.lm_head_bottleneck_dim = lm_head_bottleneck_dim
        self.lm_head_moe_experts = lm_head_moe_experts
        self.lm_head_moe_topk = lm_head_moe_topk
        self.lm_head_moe_rank = lm_head_moe_rank
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.n_shared_experts = n_shared_experts
        self.shared_expert_gated = shared_expert_gated
        self.moe_impl = moe_impl
        self.router_type = router_type
        self.router_rank = router_rank
        self.aux_loss_coef = aux_loss_coef
        self.router_logit_l2_coef = router_logit_l2_coef
        self.bias_update_speed = bias_update_speed
        self.center_router_bias = center_router_bias
        self.use_dynamic_k = use_dynamic_k
        self.dynamic_k_min = dynamic_k_min
        self.dynamic_k_max = dynamic_k_max
        self.dynamic_k_pid_speed = dynamic_k_pid_speed
        self.ffn_act = ffn_act
        self.use_lexical_memory = use_lexical_memory
        self.lex_num_tables = lex_num_tables
        self.lex_table_preset = lex_table_preset
        assert lex_table_preset in LEX_TABLE_PRESETS, f"lex_table_preset must be one of {list(LEX_TABLE_PRESETS)}"
        if lex_table_primes is not None:
            self.lex_table_primes = list(lex_table_primes)
        elif lex_table_preset == LEX_262K_10:
            self.lex_table_primes = list(LEX_PRIMES_262K_10)
        else:
            self.lex_table_primes = list(LEX_PRIME_PRESETS[lex_table_preset]) + \
                (LEX_PRIMES_EXT[lex_table_preset][:lex_num_tables - 8] if lex_num_tables > 8 else [])
        self.lex_num_hashes = lex_num_hashes
        self.lex_embed_dim = lex_embed_dim
        self.lex_table_init_std = lex_table_init_std
        self.lex_gate_bias_init = lex_gate_bias_init
        self.lex_proj_zero_init = lex_proj_zero_init
        self.use_ple = use_ple
        self.ple_dim = ple_dim
        self.use_output_lex = use_output_lex
        self.output_lex_dim = output_lex_dim
        self.output_lex_tables = output_lex_tables
        self.use_token_lag = use_token_lag
        self.use_logit_calib = use_logit_calib
        self.z_loss_coef = z_loss_coef
        self.output_lex_preset = output_lex_preset
        self.use_bigram_logits = use_bigram_logits
        self.bigram_gate_bias_init = bigram_gate_bias_init
        self.use_attn_res = use_attn_res
        self.lex_dropout = lex_dropout
        self.resid_dropout = resid_dropout
        self.routed_scaling_factor = routed_scaling_factor
        self.swa_tile_aligned = swa_tile_aligned
        self.moe_group_align = moe_group_align
        self.per_layer_num_experts = list(per_layer_num_experts) if per_layer_num_experts is not None else None
        self.per_layer_top_k = list(per_layer_top_k) if per_layer_top_k is not None else None
        self.per_layer_shared_intermediate = list(per_layer_shared_intermediate) \
            if per_layer_shared_intermediate is not None else None
        self.moe_latent_dim = moe_latent_dim
        self.mixture_fusion = mixture_fusion
        self.use_copy_pos_feats = use_copy_pos_feats
        self.use_mid_lex = use_mid_lex
        self.mid_lex_layer = mid_lex_layer
        self.mid_lex_dim = mid_lex_dim
        self.mid_lex_preset = mid_lex_preset
        self.mid_lex_tables = mid_lex_tables
        self.lm_head_freq_split = lm_head_freq_split
        self.lm_head_tail_dim = lm_head_tail_dim
        self.routed_dropout = routed_dropout
        self.lex_whole_table_drop = lex_whole_table_drop
        self.use_final_skips = use_final_skips
        self.final_skip_layers = list(final_skip_layers) if final_skip_layers is not None else None
        self.final_backout_layer = final_backout_layer
        self.use_delta_readout = use_delta_readout
        self.delta_readout_heads = delta_readout_heads
        self.delta_readout_dim = delta_readout_dim
        self.use_long_suffix_16 = use_long_suffix_16
        self.use_copy_abstain = use_copy_abstain
        self.copy_abstain_hidden = copy_abstain_hidden
        self.use_hybrid_copy_logit = use_hybrid_copy_logit
        self.hybrid_copy_eps_init = hybrid_copy_eps_init
        self.use_doc_trigger = use_doc_trigger
        self.doc_trigger_rank = doc_trigger_rank
        self.doc_trigger_mode = doc_trigger_mode
        self.use_signed_engram = use_signed_engram
        self.engram_layers = list(engram_layers) if engram_layers is not None else None
        self.engram_post = engram_post
        self.engram_dim = engram_dim
        self.engram_num_tables = engram_num_tables
        self.use_sym_value_tables = use_sym_value_tables
        self.sym_value_pairs = sym_value_pairs
        self.shared_gate_scale_2 = shared_gate_scale_2
        self.router_aux_mean = router_aux_mean
        self.router_aux_softmax = router_aux_softmax
        self.router_bias_in_logits = router_bias_in_logits
        self.router_starved_floor = router_starved_floor
        self.use_lex_mid_inject = use_lex_mid_inject
        self.lex_mid_layer = lex_mid_layer
        self.use_morph_to_head = use_morph_to_head
        self.use_mos_morph = use_mos_morph
        self.mos_rank = mos_rank
        self.lm_head_init_std = lm_head_init_std
        self.logit_calib_mode = logit_calib_mode
        self.use_soft_xsa = use_soft_xsa
        self.pointer_scale = pointer_scale
        self.use_doc_routing = use_doc_routing
        self.doc_routing_rank = doc_routing_rank
        self.use_doc_trig_gate = use_doc_trig_gate
        self.doc_trig_gate_init = doc_trig_gate_init
        self.use_morph_embed = use_morph_embed
        self.morph_dim = morph_dim
        self.morph_max_ngrams = morph_max_ngrams
        self.morph_vocab_size = morph_vocab_size
        self.use_output_mixture = use_output_mixture
        self.pointer_heads = pointer_heads
        self.pointer_dim = pointer_dim
        self.pointer_dist_buckets = pointer_dist_buckets
        self.num_suffix_branches = num_suffix_branches
        self.suffix_recency_init = suffix_recency_init
        self.suffix_discount_init = suffix_discount_init
        self.use_induction_pointer = use_induction_pointer
        self.use_canon_suffix = use_canon_suffix
        self.use_doc_cache = use_doc_cache
        self.doc_cache_decay_init = doc_cache_decay_init
        self.use_extended_suffix = use_extended_suffix
        self.use_multilayer_pointer = use_multilayer_pointer
        self.use_rosa = use_rosa
        self.rosa_max_order = rosa_max_order
        self.use_rosa_mid = use_rosa_mid
        if mix_bias_init is None:
            mix_bias_init = [0.0] + [-2.0] * pointer_heads + [-3.2, -2.6, -2.2, -1.8][:num_suffix_branches]
            if use_canon_suffix:
                mix_bias_init += [-3.6, -3.0, -2.6, -2.2][:num_suffix_branches]
            if use_doc_cache:
                mix_bias_init += [-3.0]
            if use_extended_suffix:
                mix_bias_init += [-2.0]
            if use_long_suffix_16:
                mix_bias_init += [-1.6]
        self.mix_bias_init = list(mix_bias_init)
        self.initializer_range = initializer_range
        self.embed_init_std = embed_init_std
        self.router_init_std = router_init_std
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.validate()

    def validate(self):
        assert self.num_attention_heads * self.head_dim == self.q_dim, "q_dim must be num_attention_heads * head_dim"
        assert self.num_key_value_heads * self.head_dim == self.kv_dim, "kv_dim must be num_key_value_heads * head_dim"
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.head_dim % 2 == 0 and 0.0 < self.partial_rotary_factor <= 1.0
        assert self.swa_window >= 0 and self.swa_global_every >= 1
        assert self.attn_impl in ("auto", "flex", "sdpa"), self.attn_impl
        assert self.moe_impl in ("auto", "grouped", "loop"), self.moe_impl
        assert 1 <= self.num_experts_per_tok <= self.num_experts
        assert self.router_type in ALL_ROUTER_TYPES, self.router_type
        if self.router_type in ("lowrank", "token_hybrid"):
            assert self.router_rank >= 1
        L = self.num_hidden_layers
        for name in ("per_layer_num_experts", "per_layer_top_k", "per_layer_shared_intermediate"):
            v = getattr(self, name)
            assert v is None or (len(v) == L and all(isinstance(x, int) for x in v)), f"{name}: {L} ints"
        for l in range(L):
            E_l, k_l = self.layer_num_experts(l), self.layer_top_k(l)
            assert E_l >= 1 and 1 <= k_l <= E_l, f"layer {l}: need 1 <= top_k ({k_l}) <= num_experts ({E_l})"
            assert self.layer_shared_intermediate(l) >= 0
            if self.router_type == "product_key":
                product_key_factors(E_l)
            if self.use_dynamic_k:
                assert self.dynamic_k_min <= k_l <= self.dynamic_k_max <= E_l, f"layer {l}: dynamic_k bounds"
        assert self.moe_latent_dim >= 0
        if self.lm_head_moe_experts:
            assert 1 <= self.lm_head_moe_topk <= self.lm_head_moe_experts and self.lm_head_moe_rank >= 1
        if self.use_morph_embed:
            assert self.morph_dim >= 1 and self.morph_max_ngrams >= 1 and self.morph_vocab_size >= 2
        assert self.n_shared_experts >= 0 and self.canon_kernel_size >= 1
        assert 1 <= self.lex_num_tables <= MAX_LEX_TABLES, f"{MAX_LEX_TABLES} lexical tables are defined"
        assert len(self.lex_table_primes) >= self.lex_num_tables
        assert 1 <= self.lex_num_hashes <= MAX_LEX_HASHES, f"lex_num_hashes must be in 1..{MAX_LEX_HASHES}"
        assert all(_is_prime(int(p)) for p in self.lex_table_primes), "every lex_table_primes entry must be prime"
        assert 1 <= self.num_suffix_branches <= 4, "suffix branches cover 1..4-grams"
        assert self.pointer_heads >= 1 and self.pointer_dim >= 1 and self.pointer_dist_buckets >= 1
        assert not self.use_induction_pointer or self.pointer_heads >= 2, "use_induction_pointer needs >= 2 heads"
        assert not self.use_canon_suffix or self.use_lexical_memory, "use_canon_suffix reads lex.canon_id"
        assert len(self.mix_bias_init) == self.num_mix_branches, "mix_bias_init length"
        assert self.ffn_act in FFN_ACTS, self.ffn_act
        if self.use_dynamic_k:
            assert 1 <= self.dynamic_k_min <= self.num_experts_per_tok <= self.dynamic_k_max <= self.num_experts
            assert self.dynamic_k_pid_speed >= 0.0
        assert self.mixture_fusion in MIXTURE_FUSIONS, self.mixture_fusion
        assert self.mixture_fusion == "convex" or self.use_output_mixture, "mixture_fusion log_linear needs the mixture"
        assert not self.use_copy_pos_feats or self.use_output_mixture, "use_copy_pos_feats feeds the mixture gate"
        if self.use_mid_lex:
            assert self.use_lexical_memory, "use_mid_lex reuses the lexical memory's n-gram hashes"
            assert 1 <= self.mid_lex_tables <= len(OUTPUT_LEX_TABLE_IDS) and self.mid_lex_dim >= 1
            assert self.lex_num_tables > OUTPUT_LEX_TABLE_IDS[self.mid_lex_tables - 1], \
                "use_mid_lex needs the lexical tables it reads (lex_num_tables >= 5 for 4 tables)"
            assert self.mid_lex_preset in LEX_PRIME_PRESETS, f"mid_lex_preset must be one of {list(LEX_PRIME_PRESETS)}"
            assert 0 <= self.mid_lex_layer_idx < self.num_hidden_layers, "mid_lex_layer out of range"
        if self.lm_head_freq_split:
            assert 0 < self.lm_head_freq_split < self.vocab_size and self.lm_head_tail_dim >= 1
            assert not self.lm_head_bottleneck_dim, "lm_head_freq_split replaces the bottleneck head"
        assert not (self.use_extended_suffix or self.use_multilayer_pointer) or self.use_output_mixture, \
            "use_extended_suffix / use_multilayer_pointer are output-mixture branches"
        assert not self.use_multilayer_pointer or (self.pointer_heads >= 4 and self.num_hidden_layers >= 2), \
            "use_multilayer_pointer needs >= 4 pointer heads and >= 2 layers"
        assert not self.use_rosa or self.rosa_max_order >= 2, "ROSA retrieves matches of order >= 2"
        assert not self.use_rosa_mid or (self.use_rosa and self.num_hidden_layers >= 2), "use_rosa_mid needs use_rosa"
        assert not self.tie_word_embeddings, "GolfoUltra keeps the input embedding and the LM head untied"
        if self.use_output_lex:
            assert self.use_lexical_memory, "use_output_lex reuses the lexical memory's n-gram indices"
            assert 1 <= self.output_lex_tables <= len(OUTPUT_LEX_TABLE_IDS) and self.output_lex_dim >= 1
            assert self.lex_num_tables > OUTPUT_LEX_TABLE_IDS[self.output_lex_tables - 1], \
                "use_output_lex needs the lexical tables it reads (lex_num_tables >= 5 for 4 tables)"
        assert self.z_loss_coef >= 0.0
        assert self.output_lex_preset == "" or self.output_lex_preset in LEX_PRIME_PRESETS, \
            f"output_lex_preset must be '' or one of {list(LEX_PRIME_PRESETS)}"
        assert 0.0 <= self.lex_dropout < 1.0 and 0.0 <= self.resid_dropout < 1.0, "dropout probabilities in [0, 1)"
        assert self.routed_scaling_factor > 0.0
        assert self.moe_group_align >= 8 and self.moe_group_align % 8 == 0, \
            "moe_group_align: a multiple of 8 rows (torch._grouped_mm needs 16-byte aligned bf16 groups)"
        if self.swa_tile_aligned:
            assert self.swa_window % self.block_size == 0, "swa_tile_aligned needs swa_window % block_size == 0"
        # v7
        if self.lex_table_preset == LEX_262K_10:
            assert self.lex_num_tables == 10, "lex_table_preset 262k_10 needs lex_num_tables=10"
        assert 0.0 <= self.routed_dropout < 1.0 and 0.0 <= self.lex_whole_table_drop < 1.0, \
            "dropout probabilities in [0, 1)"
        if self.use_final_skips:
            assert self.num_hidden_layers >= 3, "use_final_skips needs >= 3 layers"
            assert self.final_skip_layer_ids and all(0 <= l < self.num_hidden_layers - 1
                                                     for l in self.final_skip_layer_ids), "final_skip_layers range"
            assert len(set(self.final_skip_layer_ids)) == len(self.final_skip_layer_ids), "final_skip_layers repeat"
            b = self.final_backout_layer_id
            assert b is None or 0 <= b < self.num_hidden_layers - 1, "final_backout_layer range"
        if self.use_delta_readout:
            assert self.delta_readout_heads >= 1 and self.delta_readout_dim % self.delta_readout_heads == 0
        assert not (self.use_long_suffix_16 or self.use_copy_abstain or self.use_hybrid_copy_logit) or \
            self.use_output_mixture, "use_long_suffix_16 / use_copy_abstain / use_hybrid_copy_logit need the mixture"
        assert not self.use_copy_abstain or self.copy_abstain_hidden >= 1
        if self.use_hybrid_copy_logit:
            assert self.mixture_fusion == "convex", "use_hybrid_copy_logit adds evidence to the convex mixture"
            assert self.hybrid_copy_eps_init > 1e-3, "hybrid_copy_eps_init must exceed the 1e-3 floor"
        # v7.1
        if self.use_doc_trigger:
            assert self.doc_trigger_rank >= 1, "doc_trigger_rank >= 1"
            assert self.doc_trigger_mode in DOC_TRIGGER_MODES, self.doc_trigger_mode
        if self.use_signed_engram:
            assert 1 <= self.engram_num_tables <= ENGRAM_MAX_TABLES and self.engram_dim >= 1
            sites = self.engram_layer_ids
            assert sites or self.engram_post, "use_signed_engram needs at least one site"
            assert all(0 <= l < self.num_hidden_layers for l in sites), "engram_layers range"
            assert len(set(sites)) == len(sites), "engram_layers repeat"
        if self.use_sym_value_tables:
            assert 1 <= self.sym_value_pairs and 2 * self.sym_value_pairs <= self.num_hidden_layers, \
                "sym_value_pairs: 1 <= pairs and 2 * pairs <= num_hidden_layers"
        # v8
        if self.shared_gate_scale_2:
            assert self.shared_expert_gated, "shared_gate_scale_2 rescales the shared-expert gate (shared_expert_gated)"
        if self.router_bias_in_logits:
            assert not self.use_dynamic_k, "router_bias_in_logits: the dynamic-k threshold lives in sigmoid space"
        assert self.router_starved_floor >= 0.0
        if self.router_starved_floor > 0:
            assert not self.center_router_bias, "router_starved_floor keeps biases >= 0 (no centring)"
        if self.use_lex_mid_inject:
            assert self.use_lexical_memory, "use_lex_mid_inject reuses the lexical memory's rows"
            assert 0 <= self.lex_mid_layer_idx < self.num_hidden_layers, "lex_mid_layer out of range"
        if self.use_morph_to_head:
            assert self.use_morph_embed, "use_morph_to_head reads the morph mean rows (use_morph_embed)"
            assert not self.lm_head_freq_split, "use_morph_to_head adds to the single lm_head matrix"
        if self.use_mos_morph:
            assert self.mos_rank >= 1
            assert not self.use_morph_embed or self.mos_rank == self.morph_dim, \
                "use_mos_morph with use_morph_embed adds the morph rows to mos_b: mos_rank == morph_dim"
        assert self.lm_head_init_std is None or self.lm_head_init_std > 0
        assert self.logit_calib_mode in LOGIT_CALIB_MODES, self.logit_calib_mode
        assert self.pointer_scale > 0
        if self.use_doc_routing:
            assert self.doc_routing_in_dim >= 1
        assert not self.use_doc_trig_gate or self.use_doc_trigger, "use_doc_trig_gate gates the doc trigger"

    def to_dict(self) -> dict:
        """PretrainedConfig.to_dict without the v5 / v5.5 / v6 / v7 / v7.1 / v8 keys that are at their defaults (v1..v4
        configs serialise as before; from_pretrained fills the missing keys with the same defaults)."""
        d = super().to_dict()
        for k, v in {**V5_DEFAULTS, **V55_DEFAULTS, **V6_DEFAULTS, **V7_DEFAULTS, **V71_DEFAULTS, **V8_DEFAULTS}.items():
            if k in d and d[k] == v and type(d[k]) is type(v):
                d.pop(k)
        return d

    # ------------------------------------------------------------------ derived layout
    def layer_num_experts(self, layer_idx: int) -> int:
        """Routed experts of layer l (v6 per_layer_num_experts, else num_experts)."""
        v = self.per_layer_num_experts
        return int(v[layer_idx]) if v is not None else self.num_experts

    def layer_top_k(self, layer_idx: int) -> int:
        """Top-k (dynamic-k target) of layer l (v6 per_layer_top_k, else num_experts_per_tok)."""
        v = self.per_layer_top_k
        return int(v[layer_idx]) if v is not None else self.num_experts_per_tok

    def layer_shared_intermediate(self, layer_idx: int) -> int:
        """Shared-expert hidden width of layer l (v6 per_layer_shared_intermediate, else shared_intermediate_size *
        n_shared_experts); 0 = no shared expert."""
        v = self.per_layer_shared_intermediate
        return int(v[layer_idx]) if v is not None else self.shared_intermediate_size * self.n_shared_experts

    @property
    def moe_in_dim(self) -> int:
        """Width the router and the routed experts read: moe_latent_dim if set, else hidden_size."""
        return self.moe_latent_dim or self.hidden_size

    @property
    def mid_lex_layer_idx(self) -> int:
        return self.num_hidden_layers // 2 if self.mid_lex_layer < 0 else self.mid_lex_layer

    @property
    def mid_lex_ids(self) -> tuple:
        return OUTPUT_LEX_TABLE_IDS[:self.mid_lex_tables] if self.use_mid_lex else ()

    @property
    def mid_lex_primes(self) -> list:
        return [LEX_PRIME_PRESETS[self.mid_lex_preset][k] for k in self.mid_lex_ids]

    def is_global_layer(self, layer_idx: int) -> bool:
        return self.swa_window == 0 or (layer_idx + 1) % self.swa_global_every == 0

    def produces_kv(self, layer_idx: int) -> bool:
        return not (self.use_cla and layer_idx % 2 == 1)

    @property
    def ple_active(self) -> bool:
        return bool(self.use_lexical_memory and self.use_ple)

    @property
    def block_size(self) -> int:
        if self.attn_block_size:
            return self.attn_block_size
        return 128  # Hopper flex_attention native 128x128 tile (BLOCK_M/N=128)

    @property
    def lex_max_lag(self) -> int:
        """Largest n-gram lag read by the active lexical tables (lex_num_tables <= 9: 3, canon_5g: 4)."""
        return 4 if self.use_lexical_memory and self.lex_num_tables >= 10 else 3

    @property
    def output_lex_primes(self) -> list | None:
        """Sizes of the output-lex tables (output_lex_preset set): the preset's prime of each table id read."""
        if not (self.use_output_lex and self.output_lex_preset):
            return None
        return [LEX_PRIME_PRESETS[self.output_lex_preset][k] for k in self.output_lex_ids]

    @property
    def output_lex_ids(self) -> tuple:
        return OUTPUT_LEX_TABLE_IDS[:self.output_lex_tables] if self.use_output_lex else ()

    @property
    def num_mix_branches(self) -> int:
        n_suf = self.num_suffix_branches * (2 if self.use_canon_suffix else 1)
        return 1 + self.pointer_heads + n_suf + int(self.use_doc_cache) + int(self.use_extended_suffix) + \
            int(self.use_long_suffix_16)

    @property
    def num_mix_stats(self) -> int:
        return (3 * self.num_suffix_branches + 1) * (2 if self.use_canon_suffix else 1) + \
            (2 * self.num_suffix_branches if self.use_extended_suffix else 0) + (2 if self.use_long_suffix_16 else 0)

    # ------------------------------------------------------------------ v7 derived layout
    @property
    def final_skip_layer_ids(self) -> tuple:
        """Layers whose outputs feed the final skips (use_final_skips): final_skip_layers, or [L // 3 - 1, L // 2 - 1]
        (layers 5 and 8 at L = 18)."""
        if not self.use_final_skips:
            return ()
        if self.final_skip_layers is not None:
            return tuple(int(l) for l in self.final_skip_layers)
        L = self.num_hidden_layers
        return tuple(dict.fromkeys((L // 3 - 1, L // 2 - 1)))

    @property
    def final_backout_layer_id(self) -> int | None:
        """Layer whose raw output is subtracted (use_final_skips): final_backout_layer, 2 L // 3 (layer 12 at L = 18)
        if None, no backout if -1."""
        if not self.use_final_skips or self.final_backout_layer == -1:
            return None
        return 2 * self.num_hidden_layers // 3 if self.final_backout_layer is None else int(self.final_backout_layer)

    @property
    def num_copy_abstain_inputs(self) -> int:
        """use_copy_abstain MLP input: hn, the router stats, 4 features per non-generator branch, log Z_gen."""
        return self.hidden_size + self.num_mix_stats + 4 * (self.num_mix_branches - 1) + 1

    @property
    def hybrid_branch_ids(self) -> tuple:
        """Router indices (gen = 0) of the branches with hybrid copy evidence: every suffix, canonical suffix, cache,
        extended-suffix and long-suffix branch (the pointer heads keep the plain convex mixture)."""
        if not self.use_hybrid_copy_logit:
            return ()
        return tuple(range(1 + self.pointer_heads, self.num_mix_branches))

    @property
    def num_induction_heads(self) -> int:
        return self.pointer_heads - self.pointer_heads // 2 if self.use_induction_pointer else 0

    # ------------------------------------------------------------------ v7.1 derived layout
    @property
    def engram_layer_ids(self) -> tuple:
        """Layers after which a signed Engram site runs (use_signed_engram): engram_layers, or the mirror pair
        (i, L - 1 - i) with i = max(L // 3 - 1, 0) (#212: layers 5 and 12 at L = 18)."""
        if not self.use_signed_engram:
            return ()
        if self.engram_layers is not None:
            return tuple(int(l) for l in self.engram_layers)
        i = max(self.num_hidden_layers // 3 - 1, 0)
        return tuple(dict.fromkeys((i, self.num_hidden_layers - 1 - i)))

    @property
    def num_engram_sites(self) -> int:
        return len(self.engram_layer_ids) + int(self.engram_post) if self.use_signed_engram else 0

    @property
    def sym_value_layer_ids(self) -> tuple:
        """(layer, table index) of every layer reading a symmetric value table: (i, i) and (L - 1 - i, i)."""
        if not self.use_sym_value_tables:
            return ()
        L = self.num_hidden_layers
        return tuple((l, i) for i in range(self.sym_value_pairs) for l in (i, L - 1 - i))

    @property
    def doc_trigger_out_dim(self) -> int:
        """Width doc_trig_out writes: the head input (lm_head_bottleneck_dim or hidden_size) or the vocabulary."""
        if self.doc_trigger_mode == "direct_vocab":
            return self.vocab_size
        return self.lm_head_bottleneck_dim or self.hidden_size

    # ------------------------------------------------------------------ v8 derived layout
    @property
    def lex_mid_layer_idx(self) -> int:
        """Layer before which use_lex_mid_inject runs: lex_mid_layer, or L // 2 (#212 half_l)."""
        return self.num_hidden_layers // 2 if self.lex_mid_layer < 0 else self.lex_mid_layer

    @property
    def doc_routing_in_dim(self) -> int:
        """Width of the document state read by doc_route_proj: the doc trigger rank (shared state) or doc_routing_rank."""
        return self.doc_trigger_rank if self.use_doc_trigger else self.doc_routing_rank

    @property
    def doc_routing_own_state(self) -> bool:
        """use_doc_routing builds its own state (doc_route_emb bag) when the doc trigger is off."""
        return self.use_doc_routing and not self.use_doc_trigger
