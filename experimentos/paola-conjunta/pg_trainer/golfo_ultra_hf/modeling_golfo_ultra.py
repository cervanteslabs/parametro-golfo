"""GolfoUltra: fine-grained MoE decoder with lexical n-gram memory and a causal output mixture.

Self-contained (stdlib + torch + transformers): the exporter copies this file and configuration_golfo_ultra.py
next to the weights, so `AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True)` needs nothing else.
Training and evaluation run the same forward. The context is at most `max_position_embeddings` (1,000) tokens.

Strict causality and document isolation. `<eos>` (id 1) opens a new document: doc_id = cumsum(ids == eos).
Every cross-position operation (attention, Canon convolutions, lexical n-grams, pointer, suffix matches) only
reads positions j <= t of the same document, so logits[t] depend on ids[doc_start(t) .. t] only.

Layer l (h0 = embed(ids) + lexical injection, x0 = h0):
  h += W_ple_up_l(u * sigmoid(W_ple_gate_l(rms(h)) - 2))                  l >= 1 (PLE)
  h += s_l * h_enc[L-1-l]  (decoder half)  ;  h += m_l * x0                (U-Net skips, x0 mix; zero init)
  z = canon_a(norm(h)); h += o_proj(head_gate(xsa(attn(z))))               (SWA / global, CLA, value residual)
  z = canon_c(norm(h)); h += moe(z)                                        (shared + top-k routed ReLU^2)

Output: with use_output_mixture the returned `logits` are log p_mix (exactly normalised log-probabilities, so
log_softmax(logits) == logits); otherwise they are the generator logits lm_head(norm(h)).

v2 options (all off by default, the v1 model is unchanged without them):
  router_type lowrank / product_key   cheaper MoE routers (d -> r -> E, or E = e1 x e2 additive keys)
  lm_head_moe_experts > 0             generator logits += top-k routed low-rank logit experts (zero-init outputs)
  use_morph_embed                     x_tok += s * proj(mean of hashed char 2-4-gram embeddings of the token)
  use_induction_pointer               pointer heads H//2.. point at j < t and predict ids[j + 1]
  use_canon_suffix                    extra suffix branches matched on case/accent-folded canon ids
  use_doc_cache                       recency-weighted unigram cache of the current document

v3 options (all off by default, v1 and v2 models are unchanged without them):
  use_rosa (+ use_rosa_mid)           h += s * sigmoid(gate(rms(h))) * rms(embed(ids[j* + 1])) before layer 0, where
                                      j* < t is the most recent position with the longest suffix match (order 2..6)
                                      in the document; use_rosa_mid adds the hidden state at j* + 1 (canon ids,
                                      order 2..4) before layer L // 2. Zero-init scales: the step-0 model is unchanged.
  use_multilayer_pointer              pointer head H-2 reads the mid-depth state, head H-1 attends from the final
                                      state to mid-depth keys (same projection and score FLOPs)
  use_extended_suffix                 + 1 suffix branch (5-gram, 6-gram and skip-bigram matches) and 2 concentration
                                      stats per suffix branch (max weight, sum of squared weights)
  use_dynamic_k                       per-token number of routed experts (k_min..k_max slots whose biased score
                                      exceeds router_threshold); the threshold tracks the target k between steps
  ffn_act splinekan7                  MoE activation relu(x)^2 + sum_i c_i relu(x - knot_i)^2 (c = 0 at init)

v4 options (all off by default, v1, v2 and v3 models are unchanged without them):
  lex_num_tables 9..12                + raw_4g, canon_5g, canon_skip3g, suf3_3g lexical tables
  lex_num_hashes H > 1                each lexical table = H sub-tables (~prime / H rows each) read with H
                                      independent hashes of the same n-gram and summed before the rms_norm
  use_output_lex                      z_head += out_lex_proj(cat_k sigmoid(out_lex_gate(hn))_k * rms(out_k(idx_k)))
                                      just before lm_head, reusing the lexical indices of raw_2g, raw_3g, canon_3g,
                                      canon_4g (own tables; out_lex_proj zero init: the step-0 logits are unchanged)
  use_token_lag                       x_tok += a1 * x_tok[t - 1] + a2 * x_tok[t - 2] (same document, a = 0 init)
  use_logit_calib                     generator logits *= logit_scale (1 at init)
  z_loss_coef > 0                     training aux += coef * mean over targets of logsumexp(generator logits)^2

v5 options (all off by default, v1..v4 models are unchanged without them):
  use_bigram_logits                   generator logits += 2 sigmoid(bigram_gate(hn)) * bigram_logits[ids[t]], a V x V
                                      gathered table (zero init: the step-0 logits are unchanged); before the routed
                                      head, the logit scale and the mixture
  use_attn_res                        depth-wise attention residuals: layer l >= 1 reads h_in = sum_i alpha_i v_i over
                                      v = [h0, delta_0, .., delta_{l-1}] (delta_j = output - input of layer j, which
                                      includes the PLE / U-Net / x0 / mid-ROSA injections of layer j), alpha =
                                      softmax_i(rms(v_i) . attn_res_q[l]) (fp32); the final norm reads the same mix of
                                      all L + 1 entries with attn_res_q_out. Zero-init queries: uniform averages
  output_lex_preset                   own output-lex table sizes (the preset's primes), indexed with the lexical
                                      memory's raw n-gram hashes modulo those primes

v5.5 options (all at the v5 behaviour by default):
  lex_dropout / resid_dropout         training-only dropout on the gated lexical rows (before lex.proj, lex.ple_down
                                      and out_lex_proj) and on the attention / MoE outputs added to the residual
  routed_scaling_factor               routed-expert output *= factor before the shared expert is added
  swa_tile_aligned                    SWA layers attend to keys k >= (q // B - swa_window // B) * B (B = block_size):
                                      whole tiles, the same tiles the plain window executes; causal, same document
  moe_group_align                     expert-group row padding (GROUP_ALIGN = 16 by default, 8 for bf16 grouped GEMMs)

v6 options (all at the v5.5 behaviour by default):
  per_layer_num_experts / per_layer_top_k / per_layer_shared_intermediate
                                      per-layer E_l, k_l and shared-expert width (0 = no shared expert on that layer)
  moe_latent_dim                      router + routed experts on z_lat = rms(latent_down(z)) [d_lat]; the routed output
                                      goes back through latent_up before the routed scale; the shared expert reads z
  router_type token_hybrid            router logits = tok_router[ids[t]] (V x E_l table) + router_up(router_down(x))
  mixture_fusion log_linear           fused logits = gen + sum_k softplus(a_k) log1p(P_k(v) / eps_k) over the copy /
                                      suffix / cache branches (OutputMixture docstring); log_probs = log_softmax(fused)
  use_copy_pos_feats                  mixture gate += zero-init proj of [log1p(doc position), log1p(longest suffix
                                      match)] (both reset at <eos>)
  use_mid_lex                         h += mid_lex.proj(mem * sigmoid(rms(key(mem)) . rms(h) / sqrt(d) + b)) before layer
                                      mid_lex_layer, mem = own n-gram tables read with the lexical hashes (zero-init proj)
  lm_head_freq_split                  generator logits = cat(lm_head_top(x) [ids < split], lm_head_tail_up(rms(
                                      lm_head_tail_down(x))) [ids >= split]), an exact softmax over all V
  (train config) gen_anchor_coef      training NLL = (1 - lam) NLL_mix + lam NLL_gen (enable_gen_anchor)

v7 options (all at the v6 behaviour by default):
  routed_dropout                      training dropout on the routed-expert output; with it (or the dynamic schedule)
                                      resid_dropout on the MoE covers the shared expert only
  lex_whole_table_drop                training: per token, each lexical table row is dropped whole (rescaled) before
                                      gating / PLE (lexical memory, mid-depth readout, output lex)
  enable_dynamic_dropout              (train config dropout_schedule) the four rates come from the dropout_rates
                                      buffer (set_dropout_rates; in place, no recompile) instead of the config
  enable_router_weights               (train config router_weight_*) MoE balance statistics weighted per token: the
                                      bias update and the Switch aux use weighted loads, the health stats unweighted
  use_final_skips                     h_L += sum_i a_i rms(h_{l_i}) - b h_{backout} before the final norm (a, b = 0 init)
  use_delta_readout                   h += sigmoid(gate(rms h) - 1.5) * o(attention over earlier same-document
                                      prediction errors rms(embed(ids[j + 1])) W_v - rms(h_j) W_p, j < t); zero-init o
  use_long_suffix_16                  + 1 mixture branch: exact suffix matches of 5..16 tokens (exact doubling) with a
                                      skip-bigram fallback, predicting ids[j + 1]
  use_copy_abstain                    mixture router += zero-init MLP of per-branch candidate features (modal mass,
                                      recency, cross-branch agreement, log p_gen(candidate)) and log Z_gen
  use_hybrid_copy_logit               convex mixture log p_mix + sum_k g_k log1p(P_k / eps_k) over the suffix / cache
                                      branches, renormalised (zero-init g, eps_k from hybrid_copy_eps_init)
  lex_table_preset 262k_10            10 lexical tables (v1 8 + canon_5g + suf4_2g) of the 10 largest primes < 2^18
  (train config) z_loss_cooldown_half z-loss *= the z_loss_scale buffer (enable_z_loss_scale)

v7.1 options (all at the v7 behaviour by default):
  use_doc_trigger                     state_t = sum_{j < t, same document, ids[j] new in the document} s[ids[j]] *
                                      U[ids[j]] / sqrt(1 + #distinct earlier tokens) (one [T, T] x [T, r] bmm), then
                                      + doc_trig_out(state) (zero init) on the head input (bottleneck) or on the
                                      generator logits (direct_vocab); lex_dropout on the state in training
  use_signed_engram                   after each engram layer (and after the stack with engram_post): h += s *
                                      conv4(v_proj(m) * sigmoid(rms(k_proj(m)) . rms(h) / sqrt(d) - 1.5)), m = cat of
                                      +-1-signed rms rows of 6 hashed raw / canonical 2-3-gram tables (#212 Engram;
                                      zero-init s, conv reset at <eos>)
  use_sym_value_tables                v += g_l * rms(value_table_i(ids)) per KV head in layers i and L - 1 - i
                                      (i < sym_value_pairs; zero-init g_l)
"""
import json
import math
import unicodedata
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_golfo_ultra import (LEX_262K_10, LONG_SUFFIX_MAX, LONG_SUFFIX_MIN, GolfoUltraConfig,
                                        _largest_primes_below, lex_subtable_primes, product_key_factors)

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # pragma: no cover
    create_block_mask = flex_attention = None

# Rows of every expert group are padded to a multiple of GROUP_ALIGN. torch._grouped_mm needs 16-byte aligned
# groups (bf16: 8 rows, fp8: 16). In the loop path the padding keeps each GEMM at >= 16 rows, which makes
# every row's result independent of how many other tokens picked the same expert (exact causality in fp32).
GROUP_ALIGN = 16
GROUPED_MM = getattr(torch, "_grouped_mm", None)
GROUPED_MM_MAX_GROUPS = 512  # experts per torch._grouped_mm call (1024 groups raise on H200)
NEG_INF = float("-inf")
ROSA_MID_ORDER = 4                      # longest suffix order matched by the mid-depth ROSA retrieval
SPLINE_KNOTS = (-2.0, -1.0, -0.3, 0.0, 0.3, 1.0, 2.0)
DYNAMIC_K_THRESHOLD_INIT = 0.5          # sigmoid(0): the PID moves it to the target k within a few steps
DYNAMIC_K_THRESHOLD_RANGE = (0.01, 2.0)
OUTPUT_LEX_GATE_BIAS_INIT = -1.5        # out_lex_gate: zero weight, bias -1.5 (sigmoid 0.18 at init)
TOK_ROUTER_INIT_STD = 0.01              # v6 token_hybrid: per-token router logit table N(0, 0.01)
LOG_LINEAR_GATE_BIAS_INIT = -2.0        # v6 log_linear: evidence gate softplus(-2) = 0.13 at init
MID_LEX_GATE_BIAS_INIT = -1.5           # v6 mid-depth readout: context gate bias (zero-init projection)
COPY_POS_NORM = (math.log(1000.0), math.log(32.0))  # v6 copy position features: log1p(x) / these
LONG_SUFFIX_GROWTH = 2.5                # v7 long suffix branch: weight 2.5^(len - 5) / sqrt(1 + (t - j) / 8)
LONG_SUFFIX_DIST_SCALE = 8.0
ABSTAIN_LOG_SCALE = 10.0                # v7 copy abstain: log p_gen(candidate) / 10, log Z_gen / 10
ABSTAIN_REC_NORM = math.log(1001.0)     # v7 copy abstain: log1p(t - last occurrence) / log 1001
DELTA_TEMP_SCALE = 1.5                  # v7 delta readout: score scale 1.5 / sqrt(head dim) * exp(log_temp)
DELTA_GATE_OFFSET = 1.5                 # v7 delta readout: output gate sigmoid(gate_proj(hn) - 1.5)
DELTA_WRITE_BIAS_INIT = 2.0             # v7 delta readout: write gate logsigmoid(write_proj(hn)), bias 2
DELTA_DECAY_INIT = -1.0                 # v7 delta readout: distance decay softplus(-1) log1p(t - j)
DROPOUT_MIN_KEEP = 1e-4                 # v7 dynamic dropout: rescale 1 / max(1 - p, 1e-4)
DOC_TRIGGER_INIT_STD = 0.02             # v7.1 doc trigger: U rows N(0, 0.02), source scales 1, zero-init output
ENGRAM_BUCKETS = 65536                  # v7.1 signed Engram: site i uses the largest primes < 65536 - 131 i
ENGRAM_SALT_STRIDE = 131
ENGRAM_CONV_K = 4                       # causal depthwise conv over 4 positions (reset at <eos>)
ENGRAM_GATE_OFFSET = 1.5                # context gate sigmoid(score - 1.5)
ENGRAM_SIGN_MULT = 2654435761           # count-sketch sign bit: ((hash * 2654435761 + 17 (k + 1)) >> 16) & 1
SYM_VALUE_INIT_STD = 0.02               # v7.1 symmetric value tables N(0, 0.02), zero-init gates
SPLINE_W7_KNOTS = (0.75, 1.75, 3.0)     # v8 splinekan7_w7 (#212): extra knots at +-0.75, +-1.75, +-3
LEX_MID_GATE_OFFSET = 2.0               # v8 lex_mid_inject: per-table gate sigmoid(lex_mid_gate(rms h) - 2)
MOS_B_INIT_STD = 0.01                   # v8 MoS head: mos_b rows N(0, 0.01), mos_gate bias (0, -2) (#212)
MOS_GATE_BIAS_INIT = (0.0, -2.0)
SOFT_XSA_MAX = 1.5                      # v8 soft XSA: per-head alpha clamped to [0, 1.5] (#212)
DOC_ROUTE_INIT_STD = 0.02               # v8 doc routing: own document-bag rows N(0, 0.02), zero-init projection
STARVED_DECAY = 0.25                    # v8 router_starved_floor: positive biases of busy experts decay speed / 4
V8_PARAM_PREFIXES = ("lex_mid_gate.", "lex_mid_proj.", "morph_to_head.", "mos_a.", "mos_b.", "mos_gate.", "calib_a",
                     "calib_b", "doc_route_emb.", "doc_trig_gate")
V8_PARAM_SUFFIXES = (".moe.doc_route_proj.weight", ".moe.spline_kan", ".moe.shared_spline_kan", ".attn.xsa_alpha")


# ------------------------------------------------------------------------------------------------ helpers
def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, init: float = 1.0):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x):
        return rms_norm(x, self.eps) * self.weight.to(x.dtype)


def shift_right(x: torch.Tensor, n: int, dim: int = 1, value=0) -> torch.Tensor:
    """x shifted by n positions along `dim` (out[t] = x[t - n]), filled with `value` at the start."""
    if n == 0:
        return x
    T = x.shape[dim]
    pad_shape = list(x.shape)
    pad_shape[dim] = min(n, T)
    pad = torch.full(pad_shape, value, dtype=x.dtype, device=x.device)
    return torch.cat([pad, x.narrow(dim, 0, T - min(n, T))], dim=dim)


def doc_ids_from_input(ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Document index per position: `<eos>` opens the next document (it belongs to the document it opens)."""
    return (ids == eos_id).to(torch.int32).cumsum(-1, dtype=torch.int32)


def same_doc_lag(doc: torch.Tensor, n: int) -> torch.Tensor:
    """valid[b, t] = (t >= n) and doc[b, t - n] == doc[b, t]."""
    if n == 0:
        return torch.ones_like(doc, dtype=torch.bool)
    return shift_right(doc, n, value=-1) == doc


def suffix_match_lengths(seq: torch.Tensor, strict: torch.Tensor, max_len: int) -> torch.Tensor:
    """int32 [B, T, T]: min(max_len, length of the longest common suffix of seq[.. t] and seq[.. j]) over the pairs
    in `strict` (j < t, same document), 0 elsewhere.

    m_1[b, t, j] = seq[t] == seq[j] & strict; the true length is the run of m_1 along the diagonal (t, j), (t - 1,
    j - 1), ... Exact doubling: after the pass with span s, length = min(true, 2 s): where length == s, the s tokens
    ending at t match and length += min(true at (t - s, j - s), s). ceil(log2(max_len)) [T, T] passes."""
    length = ((seq[:, :, None] == seq[:, None, :]) & strict).to(torch.int32)
    span = 1
    while span < max_len:
        prev = shift_right(shift_right(length, span, dim=1), span, dim=2)
        length = torch.where(length == span, length + prev, length)
        span *= 2
    return length.clamp_max(max_len)


def rosa_retrieve(seq: torch.Tensor, doc: torch.Tensor, max_order: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Longest earlier suffix match per position (vectorised over [B, T, T], no loop over T).

    k_best[b, t, j] = min(max_order, longest common suffix of seq[.. t] and seq[.. j]) over j < t in the same
    document (suffix_match_lengths, exact doubling; v1..v6 summed the nested masks m_1..m_max_order, the same
    integers). j*[b, t] = argmax_j of k_best * (T + 1) + j over k_best >= 2: the most recent j with the longest order
    in 2..max_order.
    Returns (src [B, T] = j* + 1 where matched, else t; has_match [B, T]). j* < t gives j* + 1 <= t, and
    doc[j*] == doc[t] with a non-decreasing doc gives doc[j* + 1] == doc[t], so src is causal and in t's document.
    """
    B, T = seq.shape
    pos = torch.arange(T, device=seq.device)
    strict = (pos[:, None] > pos[None, :])[None] & (doc[:, :, None] == doc[:, None, :])
    k_best = suffix_match_lengths(seq, strict, max_order)
    score = torch.where(k_best >= 2, k_best * (T + 1) + pos.to(torch.int32)[None, None, :], -1)
    best, j_star = score.max(-1)
    has_match = best >= 0
    return torch.where(has_match, j_star + 1, pos[None, :]), has_match


def attn_res_mix(blocks: list, q: torch.Tensor, eps: float) -> torch.Tensor:
    """Depth-wise attention residual: sum_i alpha_i v_i over v = stack(blocks) [n, B, T, d], alpha = softmax over i
    (fp32) of the parameter-free rms_norm(v_i) . q. Per position only (causal); elementwise products and sums."""
    S = torch.stack(blocks, dim=0)
    K = S * torch.rsqrt(S.float().pow(2).mean(-1, keepdim=True) + eps).to(S.dtype)
    scores = (K * q.to(S.dtype).view(1, 1, 1, -1)).sum(dim=-1).float()
    alpha = torch.softmax(scores, dim=0).to(S.dtype)
    return (alpha.unsqueeze(-1) * S).sum(dim=0)


def rope_tables(T: int, rot_dim: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = theta ** (-torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim)
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None]
    return ang.cos(), ang.sin()  # [T, rot_dim / 2]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, T, H, D]; rotates the first 2 * cos.shape[-1] channels (half-split convention)."""
    r = cos.shape[-1]
    x_rot, x_pass = x[..., : 2 * r], x[..., 2 * r:]
    x1, x2 = x_rot[..., :r].float(), x_rot[..., r:].float()
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)
    return torch.cat([out, x_pass], dim=-1) if x_pass.shape[-1] else out


def log_distance_buckets(T: int, num_buckets: int, max_len: int, device) -> torch.Tensor:
    """[T, T] bucket of the distance t - j (clamped at 0): exact below 8, log-spaced up to max_len."""
    pos = torch.arange(T, device=device)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / exact) / math.log(max_d / exact)
    far = exact + (ratio * (num_buckets - exact - 1)).long()
    return torch.where(dist < exact, dist, far.clamp(max=num_buckets - 1))


def autocast_dtype(x: torch.Tensor) -> torch.dtype:
    if x.device.type == "cuda" and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    return x.dtype


# ------------------------------------------------------------------------------- tokenizer-derived maps
def _bytelevel_decoder() -> dict:
    """GPT-2 ByteLevel alphabet: printable unicode char -> byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def canonical_forms(token: str, decoder: dict) -> str | None:
    """ByteLevel -> UTF-8 -> NFKC -> strip leading whitespace -> casefold. None for partial UTF-8 byte pieces."""
    try:
        text = bytes(decoder[ch] for ch in token).decode("utf-8", errors="strict")
    except (KeyError, UnicodeDecodeError):
        return None
    canon = unicodedata.normalize("NFKC", text).lstrip(" \t\n\r").casefold().strip()
    return canon or text.casefold()


def build_lexical_maps(tokenizer_json: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic (canon_id, suf3_id, pref3_id) maps over the vocabulary, built from tokenizer.json only.

    Tokens with the same canonical form share canon_id; suf3/pref3 group tokens by the last/first 3 characters of
    their canonical form. Special tokens 0/1 map to themselves, every other class id starts at 2, and partial UTF-8
    byte pieces keep a class of their own (no false collisions).
    """
    with open(tokenizer_json, encoding="utf-8") as f:
        vocab = json.load(f)["model"]["vocab"]
    decoder = _bytelevel_decoder()
    n = max(vocab.values()) + 1
    maps = [[0] * n for _ in range(3)]
    classes = [{}, {}, {}]
    for token, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            for m in maps:
                m[tid] = tid
            continue
        canon = canonical_forms(token, decoder)
        keys = (canon, canon[-3:], canon[:3]) if canon is not None else ((f"\0frag{tid}",) * 3)
        for m, cls, key in zip(maps, classes, keys):
            m[tid] = cls.setdefault(key, len(cls) + 2)
    return tuple(torch.tensor(m, dtype=torch.long) for m in maps)


def build_suffix4_map(tokenizer_json: str) -> torch.Tensor:
    """v7 suf4_id over the vocabulary (lex_table_preset 262k_10): tokens grouped by the last 4 characters of their
    canonical form, with the build_lexical_maps conventions (0/1 map to themselves, classes from 2, partial UTF-8
    pieces get a class of their own)."""
    with open(tokenizer_json, encoding="utf-8") as f:
        vocab = json.load(f)["model"]["vocab"]
    decoder = _bytelevel_decoder()
    out, classes = [0] * (max(vocab.values()) + 1), {}
    for token, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            out[tid] = tid
            continue
        canon = canonical_forms(token, decoder)
        out[tid] = classes.setdefault(canon[-4:] if canon is not None else f"\0frag{tid}", len(classes) + 2)
    return torch.tensor(out, dtype=torch.long)


def apply_dropout(x: torch.Tensor, p) -> torch.Tensor:
    """Training dropout at rate p: a float (F.dropout, skipped at 0: the v5.5 path) or a 0-D fp32 tensor (v7 dynamic
    schedule: x * (rand >= p) / max(1 - p, DROPOUT_MIN_KEEP), the same graph at every rate, identity values at 0)."""
    if isinstance(p, torch.Tensor):
        keep = (1.0 - p).clamp_min(DROPOUT_MIN_KEEP)
        return x * ((torch.rand_like(x, dtype=torch.float32) >= p).float() / keep).to(x.dtype)
    return F.dropout(x, p=p, training=True) if p > 0 else x


def dropout_active(p) -> bool:
    return isinstance(p, torch.Tensor) or p > 0


def whole_table_dropout(parts: list, p) -> list:
    """v7 lex_whole_table_drop: per position, each table's row [B, T, e] is kept with probability 1 - p and rescaled
    by 1 / (1 - p) (p a float or a 0-D fp32 tensor). Position-local, so causal and document-local."""
    B, T = parts[0].shape[:2]
    keep = (1.0 - p).clamp_min(DROPOUT_MIN_KEEP) if isinstance(p, torch.Tensor) else 1.0 - p
    scale = (torch.rand(B, T, len(parts), device=parts[0].device) >= p).float() / keep
    return [x * scale[..., k:k + 1].to(x.dtype) for k, x in enumerate(parts)]


def _fnv1a32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def build_morph_maps(tokenizer_json: str, max_ngrams: int, morph_vocab_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic character n-gram ids per vocabulary entry, built from tokenizer.json only.

    Token text = ByteLevel -> UTF-8 (partial UTF-8 byte pieces keep their ByteLevel string), wrapped as
    "<" + text + ">". Its distinct character 2-, 3- and 4-grams (in that order, left to right) are hashed with
    FNV-1a (32 bit) into 1 .. morph_vocab_size - 1 and truncated to max_ngrams; 0 pads. Special tokens get none.
    Returns (ids [V, max_ngrams] int32, count [V] int32).
    """
    with open(tokenizer_json, encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"]["vocab"]
    special = {t["id"] for t in tok.get("added_tokens", []) if t.get("special")} | {0, 1}
    decoder = _bytelevel_decoder()
    n = max(vocab.values()) + 1
    ids = torch.zeros(n, max_ngrams, dtype=torch.int32)
    count = torch.zeros(n, dtype=torch.int32)
    for token, tid in vocab.items():
        if tid in special:
            continue
        try:
            text = bytes(decoder[ch] for ch in token).decode("utf-8", errors="strict")
        except (KeyError, UnicodeDecodeError):
            text = token
        word = "<" + text + ">"
        grams = []
        for size in (2, 3, 4):
            for i in range(len(word) - size + 1):
                g = word[i:i + size]
                if g not in grams:
                    grams.append(g)
        hashed = [1 + _fnv1a32(g.encode("utf-8")) % (morph_vocab_size - 1) for g in grams[:max_ngrams]]
        ids[tid, :len(hashed)] = torch.tensor(hashed, dtype=torch.int32)
        count[tid] = len(hashed)
    return ids, count


# ------------------------------------------------------------------------------------------- attention
def dense_attention_mask(doc: torch.Tensor, window: int, tile: int = 0) -> torch.Tensor:
    """[B, 1, T, T] bool: j <= t, same document, and t - j < window (window 0 = unlimited).
    tile > 0 (swa_tile_aligned): j >= (t // tile - window // tile) * tile instead of t - j < window."""
    T = doc.shape[1]
    pos = torch.arange(T, device=doc.device)
    rel = pos[:, None] - pos[None, :]
    allowed = (rel >= 0)[None] & (doc[:, :, None] == doc[:, None, :])
    if window and tile:
        allowed = allowed & (pos[None, :] >= (pos[:, None] // tile - window // tile) * tile)[None]
    elif window:
        allowed = allowed & (rel < window)[None]
    return allowed[:, None]


def flex_block_mask(doc: torch.Tensor, window: int, block_size: int, compile_mask: bool = True,
                    tile_aligned: bool = False):
    """Flex BlockMask with exactly the dense_attention_mask semantics (tile = block_size when tile_aligned); masked
    blocks are skipped by the kernel."""
    B, T = doc.shape
    n_prev = window // block_size

    def mask_mod(b, h, q_idx, kv_idx):
        keep = (q_idx >= kv_idx) & (doc[b, q_idx] == doc[b, kv_idx])
        if window and tile_aligned:
            keep = keep & (kv_idx >= (q_idx // block_size - n_prev) * block_size)
        elif window:
            keep = keep & (q_idx - kv_idx < window)
        return keep

    return create_block_mask(mask_mod, B, None, T, T, device=doc.device, BLOCK_SIZE=block_size,
                             _compile=compile_mask and doc.device.type == "cuda")


class CanonConv(nn.Module):
    """Causal depthwise convolution over the last k positions, reset at document boundaries (identity init)."""

    def __init__(self, dim: int, k: int):
        super().__init__()
        w = torch.zeros(k, dim)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, lag_valid: list) -> torch.Tensor:
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for o in range(1, w.shape[0]):
            out = out + shift_right(x, o) * lag_valid[o].unsqueeze(-1).to(x.dtype) * w[o]
        return out


class GolfoUltraAttention(nn.Module):
    def __init__(self, c: GolfoUltraConfig, layer_idx: int):
        super().__init__()
        d, hd = c.hidden_size, c.head_dim
        self.layer_idx, self.n_head, self.n_kv, self.head_dim = layer_idx, c.num_attention_heads, \
            c.num_key_value_heads, hd
        self.is_global = c.is_global_layer(layer_idx)
        self.window = 0 if self.is_global else c.swa_window
        self.produces_kv = c.produces_kv(layer_idx)
        self.use_xsa = c.use_xsa
        self.q_proj = nn.Linear(d, c.q_dim, bias=False)
        self.o_proj = nn.Linear(c.q_dim, d, bias=False)
        self.q_norm = RMSNorm(hd, c.rms_norm_eps, init=c.qk_gain_init)
        if self.produces_kv:
            self.k_proj = nn.Linear(d, c.kv_dim, bias=False)
            self.v_proj = nn.Linear(d, c.kv_dim, bias=False)
            self.k_norm = RMSNorm(hd, c.rms_norm_eps)
        self.value_res = (nn.Parameter(torch.full((c.num_key_value_heads,), float(c.value_res_init)))
                          if c.use_value_res and self.produces_kv and layer_idx >= 1 else None)
        self.head_gate = nn.Linear(d, c.num_attention_heads, bias=False) if c.use_head_gate else None
        sym = dict(c.sym_value_layer_ids)  # v7.1: per-KV-head gate on the shared value table (zero init)
        self.sym_v_table = sym.get(layer_idx)
        self.sym_v_gate = nn.Parameter(torch.zeros(c.num_key_value_heads)) if layer_idx in sym else None
        # v8 soft XSA: per-head strength of the self-value removal (1 = v1 XSA), clamped to [0, SOFT_XSA_MAX]
        self.xsa_alpha = nn.Parameter(torch.ones(c.num_attention_heads)) if c.use_xsa and c.use_soft_xsa else None

    def forward(self, z, cos, sin, shared_kv, v0, mask, ve=None):
        """v7.1 ve [B, T, kv_dim]: this layer's symmetric value-table rows (use_sym_value_tables), added to the values
        before the value residual (a CLA layer adds them to its own copy of the shared values)."""
        B, T, _ = z.shape
        q = apply_rope(self.q_norm(self.q_proj(z).view(B, T, self.n_head, self.head_dim)), cos, sin)
        if self.produces_kv:
            k = apply_rope(self.k_norm(self.k_proj(z).view(B, T, self.n_kv, self.head_dim)), cos, sin)
            v = self.v_proj(z).view(B, T, self.n_kv, self.head_dim)
            if self.sym_v_gate is not None:
                v = self._add_value_table(v, ve)
            if v0 is None:
                v0 = v
            elif self.value_res is not None:
                lam = self.value_res.to(v.dtype).view(1, 1, -1, 1)
                v = (1 - lam) * v + lam * v0
        else:
            k, v = shared_kv
            if self.sym_v_gate is not None:
                v = self._add_value_table(v, ve)
        rep = self.n_head // self.n_kv
        qh = q.transpose(1, 2)
        if isinstance(mask, torch.Tensor):  # dense bool mask -> exact SDPA
            kh = k.repeat_interleave(rep, dim=2).transpose(1, 2)
            vh = v.repeat_interleave(rep, dim=2).transpose(1, 2)
            a = F.scaled_dot_product_attention(qh, kh.to(qh.dtype), vh.to(qh.dtype), attn_mask=mask)
        else:  # flex BlockMask: masked blocks are never computed
            a = flex_attention(qh, k.transpose(1, 2).to(qh.dtype), v.transpose(1, 2).to(qh.dtype),
                               block_mask=mask, enable_gqa=rep > 1)
        a = a.transpose(1, 2)  # [B, T, H, D]
        if self.use_xsa:  # remove the component along the token's own value vector
            vq = v.repeat_interleave(rep, dim=2).to(a.dtype)
            u = vq / (vq.norm(dim=-1, keepdim=True) + 1e-6)
            if self.xsa_alpha is not None:  # v8 soft XSA: a - clamp(alpha_h, 0, 1.5) (a . u) u (#212)
                alp = self.xsa_alpha.clamp(0.0, SOFT_XSA_MAX).to(a.dtype).view(1, 1, -1, 1)
                a = a - alp * ((a * u).sum(-1, keepdim=True) * u)
            else:
                a = a - (a * u).sum(-1, keepdim=True) * u
        if self.head_gate is not None:
            a = a * (2.0 * torch.sigmoid(self.head_gate(z))).unsqueeze(-1).to(a.dtype)
        kv = (k, v) if self.produces_kv else shared_kv
        return self.o_proj(a.reshape(B, T, -1)), kv, v0

    def _add_value_table(self, v, ve):
        """v [B, T, n_kv, hd] + g * rms(ve per KV head) (#212 symmetric value embeddings; position-local)."""
        assert ve is not None, "use_sym_value_tables: pass the value-table rows"
        rows = rms_norm(ve.view(v.shape).to(v.dtype))
        return v + self.sym_v_gate.to(v.dtype).view(1, 1, -1, 1) * rows


# ------------------------------------------------------------------------------------------------- MoE
class SplineReLU2(torch.autograd.Function):
    """relu(x)^2 + sum_i c_i relu(x - knot_i)^2 (C1 piecewise quadratic, >= fp32 inside, output in x.dtype).

    Saves only x and c for the backward: d/dx = 2 relu(x) + sum_i 2 c_i relu(x - knot_i),
    d/dc_i = sum g * relu(x - knot_i)^2. With c = 0 the output is relu(x)^2 exactly."""

    @staticmethod
    def forward(ctx, x, coeff):
        ct = torch.promote_types(x.dtype, torch.float32)
        xf, cf = x.to(ct), coeff.to(ct)
        r = F.relu(xf)
        y = r * r
        for i, knot in enumerate(SPLINE_KNOTS):
            rk = F.relu(xf - knot)
            y = y + cf[i] * (rk * rk)
        ctx.save_for_backward(x, coeff)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, coeff = ctx.saved_tensors
        ct = torch.promote_types(x.dtype, torch.float32)
        xf, gf, cf = x.to(ct), g.to(ct), coeff.to(ct)
        dx = 2.0 * F.relu(xf)
        dc = []
        for i, knot in enumerate(SPLINE_KNOTS):
            rk = F.relu(xf - knot)
            dx = dx + (2.0 * cf[i]) * rk
            dc.append((gf * rk * rk).sum())
        return (gf * dx).to(x.dtype), torch.stack(dc).to(coeff.dtype)


def spline_relu2(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    return SplineReLU2.apply(x, coeff)


def spline_kan7_w7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """v8 ffn_act splinekan7_w7: #212 per-channel C1 quadratic spline (modeling_w7.py apply_spline_kan7), fp32 inside.
    coeff [9, H] = (a, b, c, d1, d2, d3, e1, e2, e3) over the last dim of x:
    a z + b relu(z)^2 - c relu(-z)^2 + sum_i d_i relu(z - k_i)^2 - sum_i e_i relu(-z - k_i)^2, k = (0.75, 1.75, 3).
    y(0) = 0 for any coeff; coeff = (0, 1, 0, ...) is relu(z)^2 exactly. Elementwise only (no matmul)."""
    z = x.float()
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(dim=0)
    k1, k2, k3 = SPLINE_W7_KNOTS
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = (out + d1 * (z - k1).relu().square() + d2 * (z - k2).relu().square() + d3 * (z - k3).relu().square()
           - e1 * (-z - k1).relu().square() - e2 * (-z - k2).relu().square() - e3 * (-z - k3).relu().square())
    return out.to(x.dtype)


def spline_w7_init(h: int) -> nn.Parameter:
    """[9, h] coefficients with b = 1 (exact relu^2 at init); no RNG draw."""
    init = torch.zeros(9, h)
    init[1] = 1.0
    return nn.Parameter(init)


def expert_ffn_loop(xs, counts, w_up, w_down, align: int = GROUP_ALIGN, act: str = "relu2"):
    """Rows sorted by expert -> expert outputs (act: ReLU^2, SiLU or a callable), one GEMM pair per non-empty expert
    (rows padded to a multiple of `align`)."""
    outs, start = [], 0
    for e, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        xe = xs[start:start + c]
        pad = (-c) % align
        if pad:
            xe = torch.cat([xe, xe.new_zeros(pad, xe.shape[1])])
        if callable(act):
            h = act(F.linear(xe, w_up[e]))
        elif act == "relu2":
            h = F.relu(F.linear(xe, w_up[e])).square()
        else:
            h = F.silu(F.linear(xe, w_up[e]))
        outs.append(F.linear(h, w_down[e])[:c])
        start += c
    return torch.cat(outs) if outs else xs.new_zeros(0, w_down.shape[1])


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    expert_ffn_loop = torch.compiler.disable(expert_ffn_loop)  # host sync on counts: keep it out of graphs


def grouped_mm_chunked(a, b, offs, mm, max_groups: int = GROUPED_MM_MAX_GROUPS):
    """`mm(a, b, offs)` for more than `max_groups` groups (torch._grouped_mm on H200 rejects 1024 groups) as
    consecutive calls of at most `max_groups` groups over row slices of `a`. Every row is computed exactly once,
    as in the single call (same FLOPs). The chunk row bounds need one host sync, so this runs eagerly."""
    G, M = b.shape[0], a.shape[0]
    bounds = offs[max_groups - 1:G - 1:max_groups].tolist()  # row end of every chunk but the last
    outs = []
    for c, (s, e) in enumerate(zip([0] + bounds, bounds + [M])):
        g0, g1 = c * max_groups, min((c + 1) * max_groups, G)
        outs.append(mm(a[s:e], b[g0:g1], offs=(offs[g0:g1] - s).to(torch.int32)))
    return torch.cat(outs)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    grouped_mm_chunked = torch.compiler.disable(grouped_mm_chunked)  # host sync on the chunk bounds


def expert_ffn_grouped(xs, sorted_e, counts, w_up, w_down, mm, act: str = "relu2", align: int = GROUP_ALIGN):
    """Static-shape grouped-GEMM path (no host sync). Each expert group is padded to a multiple of GROUP_ALIGN
    (at least GROUP_ALIGN rows) inside a buffer of fixed size M; the last group absorbs the slack.
    The activation is cast back to the GEMM dtype before the second _grouped_mm (h * h and SiLU upcast to fp32
    under autocast). More than GROUPED_MM_MAX_GROUPS experts: the GEMMs run in chunks of that many experts over
    the same buffer (grouped_mm_chunked). `align` = moe_group_align (GROUP_ALIGN by default)."""
    Nk, d = xs.shape
    E, A = counts.numel(), align
    padded = torch.clamp_min((counts + A - 1) // A * A, A)
    pad_end = torch.cumsum(padded, 0)
    start = torch.cumsum(counts, 0) - counts
    dest = (pad_end - padded)[sorted_e] + torch.arange(Nk, device=xs.device) - start[sorted_e]
    M = (Nk + E * A + A - 1) // A * A
    offs = torch.cat([pad_end[:-1], pad_end.new_full((1,), M)]).to(torch.int32)
    xb = xs.new_zeros(M, d).index_copy(0, dest, xs)
    if E > GROUPED_MM_MAX_GROUPS:
        mm = partial(grouped_mm_chunked, mm=mm)
    if callable(act):
        h = act(mm(xb, w_up.transpose(-2, -1), offs=offs)).to(xs.dtype)
    elif act == "relu2":
        h = F.relu(mm(xb, w_up.transpose(-2, -1), offs=offs))
        h = (h * h).to(xs.dtype)
    else:
        h = F.silu(mm(xb, w_up.transpose(-2, -1), offs=offs)).to(xs.dtype)
    return mm(h, w_down.transpose(-2, -1), offs=offs)[dest]


def routed_expert_outputs(x, idx, w, w_up, w_down, n_experts: int, use_grouped: bool, loop_align: int,
                          act: str = "relu2", group_align: int = GROUP_ALIGN):
    """Top-k dispatch: sum_k w[:, k] * expert_{idx[:, k]}(x) as fp32 [N, out], plus the per-expert row counts."""
    N, k = idx.shape
    dtype = autocast_dtype(x)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=n_experts)
    xs = x[order // k].to(dtype)
    w_up, w_down = w_up.to(dtype), w_down.to(dtype)
    if use_grouped:
        ys = expert_ffn_grouped(xs, flat[order], counts, w_up, w_down, GROUPED_MM, act, group_align)
    else:
        ys = expert_ffn_loop(xs, counts, w_up, w_down, loop_align, act)
    y = ys.new_zeros(ys.shape).index_copy(0, order, ys).view(N, k, -1)
    return (y.float() * w.unsqueeze(-1)).sum(1), counts


def routed_pair_outputs(x, idx, w, keep, w_up, w_down, n_experts: int, use_grouped: bool, loop_align: int,
                        act="relu2", group_align: int = GROUP_ALIGN):
    """Dispatch of the kept (token, slot) pairs only (keep [N, k] bool): sum over kept slots of
    w[:, s] * expert_{idx[:, s]}(x) as fp32 [N, out], plus the per-expert row counts. Unkept slots cost nothing."""
    N, k = idx.shape
    dtype = autocast_dtype(x)
    slots = keep.reshape(-1).nonzero().squeeze(-1)          # kept flat slot ids, token-major
    flat = idx.reshape(-1)[slots]
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=n_experts)
    src = slots[order]
    tok = src // k
    xs = x[tok].to(dtype)
    w_up, w_down = w_up.to(dtype), w_down.to(dtype)
    if use_grouped:
        ys = expert_ffn_grouped(xs, flat[order], counts, w_up, w_down, GROUPED_MM, act, group_align)
    else:
        ys = expert_ffn_loop(xs, counts, w_up, w_down, loop_align, act)
    contrib = ys.float() * w.reshape(-1)[src].unsqueeze(-1)
    return contrib.new_zeros(N, contrib.shape[1]).index_add(0, tok, contrib), counts


def dynamic_k_routing(logits, expert_bias, threshold, k_min: int, k_max: int):
    """Per-token k: the top-k_max of scores + bias (sorted); slot s is kept if s < k_min or its biased score exceeds
    `threshold` (a prefix, so k_min <= k_t <= k_max). Kept weights are normalised to sum 1."""
    scores = torch.sigmoid(logits)
    top_vals, idx = torch.topk(scores.detach() + expert_bias, k_max, dim=-1, sorted=True)
    rank = torch.arange(k_max, device=logits.device)[None, :]
    keep = (rank < k_min) | (top_vals > threshold)
    w = scores.gather(1, idx) * keep.to(scores.dtype)
    return scores, idx, w / (w.sum(-1, keepdim=True) + 1e-9), keep


def sigmoid_topk_routing(logits, expert_bias, k: int):
    """scores = sigmoid(logits); top-k of scores + bias (the bias only selects); weights normalised to sum 1."""
    scores = torch.sigmoid(logits)
    idx = torch.topk(scores.detach() + expert_bias, k, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    return scores, idx, w / (w.sum(-1, keepdim=True) + 1e-9)


def logit_topk_routing(logits, expert_bias, k: int):
    """v8 router_bias_in_logits (#212): top-k of logits + bias (the bias only selects, in raw-logit space);
    weights sigmoid(selected logits) / sum (clamped at 1e-6). scores = sigmoid(logits) for the default aux."""
    scores = torch.sigmoid(logits)
    idx = torch.topk(logits.detach() + expert_bias, k, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    return scores, idx, w / w.sum(-1, keepdim=True).clamp_min(1e-6)


def routing_aux_loss(module, logits, scores, counts, n_tokens: int, tok_w: torch.Tensor | None = None):
    """Training-only router losses: Switch E * sum_e f_e * P_e (aux_loss_coef) + coef * mean(logits ** 2).
    v7 tok_w [N] (enable_router_weights): counts are the weighted selections, f_e = counts / (sum w * k) and
    P_e = sum_n w_n p_ne / sum w.
    v8 module.aux_softmax (router_aux_softmax): p_ne = softmax(logits)_ne (#212) in place of the sigmoid scores
    normalised per token."""
    aux = None
    if module.aux_loss_coef > 0:
        probs = logits.float().softmax(-1) if module.aux_softmax else scores / scores.sum(-1, keepdim=True)
        if tok_w is None:
            f = counts.float() / (n_tokens * module.top_k)
            p = probs.mean(0)
        else:
            wsum = tok_w.sum().clamp_min(1e-9)
            f = counts.float() / (wsum * module.top_k)
            p = (probs * tok_w[:, None]).sum(0) / wsum
        aux = module.aux_loss_coef * module.n_experts * (f.detach() * p).sum()
    if module.router_logit_l2_coef > 0:
        l2 = module.router_logit_l2_coef * logits.square().mean()
        aux = l2 if aux is None else aux + l2
    return aux


class GolfoUltraMoE(nn.Module):
    """Shared ReLU^2 expert + top-k of E fine-grained ReLU^2 experts with sigmoid-normalised routing.

    scores = sigmoid(router(x)); experts chosen by top-k of scores + expert_bias (the bias only selects);
    weights = selected scores / (sum + 1e-9). expert_bias is a persistent buffer updated outside autograd.
    router_type: linear (d x E), lowrank (router_up(router_down(x)), d x r + r x E) or product_key
    (logit[i * e2 + j] = router_k1(x)[i] + router_k2(x)[j], E = e1 * e2, d x (e1 + e2)). Logits are fp32.
    v3: use_dynamic_k routes each token to k_min..k_max experts (dynamic_k_routing against the persistent
    router_threshold buffer, which update_expert_biases moves toward the target k); ffn_act splinekan7 applies
    spline_relu2 with this layer's spline_coeff in the routed and shared experts.
    v6: E, k and the shared width are this layer's (config.layer_num_experts / layer_top_k /
    layer_shared_intermediate); moe_latent_dim > 0 runs the router and the routed experts on
    z_lat = latent_norm(latent_down(z)) and adds latent_up(routed output) (the shared expert still reads z);
    router_type token_hybrid: logits = tok_router[ids[t]] + router_up(router_down(x)) (position-local).
    """

    def __init__(self, c: GolfoUltraConfig, layer_idx: int = 0):
        super().__init__()
        d, he = c.hidden_size, c.moe_intermediate_size
        E = c.layer_num_experts(layer_idx)
        self.layer_idx = layer_idx
        self.n_experts, self.top_k, self.impl = E, c.layer_top_k(layer_idx), c.moe_impl
        self.group_align = c.moe_group_align
        self.loop_align = c.moe_group_align  # 1 only for FLOP-counter cross-checks
        self.routed_scale = float(c.routed_scaling_factor)
        self.resid_dropout, self.routed_dropout = c.resid_dropout, c.routed_dropout
        self.aux_loss_coef, self.router_logit_l2_coef = c.aux_loss_coef, c.router_logit_l2_coef
        self.router_type = c.router_type
        self.latent_dim = c.moe_latent_dim
        if self.latent_dim:  # v6 latent MoE: router and routed experts in d_lat
            self.latent_down = nn.Linear(d, self.latent_dim, bias=False)
            self.latent_norm = RMSNorm(self.latent_dim, c.rms_norm_eps)
            self.latent_up = nn.Linear(self.latent_dim, d, bias=False)
        di = c.moe_in_dim
        if c.router_type == "linear":
            self.router = nn.Linear(di, E, bias=False)
        elif c.router_type in ("lowrank", "token_hybrid"):
            if c.router_type == "token_hybrid":  # v6: per-token logit table (a gather) + low-rank context router
                self.tok_router = nn.Embedding(c.vocab_size, E)
            self.router_down = nn.Linear(di, c.router_rank, bias=False)
            self.router_up = nn.Linear(c.router_rank, E, bias=False)
        else:
            e1, e2 = product_key_factors(E)
            self.router_k1 = nn.Linear(di, e1, bias=False)
            self.router_k2 = nn.Linear(di, e2, bias=False)
        self.register_buffer("expert_bias", torch.zeros(E, dtype=torch.float32))
        self.register_buffer("expert_load", torch.zeros(E, dtype=torch.float32), persistent=False)
        self.w_up = nn.Parameter(torch.empty(E, he, di))
        self.w_down = nn.Parameter(torch.empty(E, di, he))
        hs = c.layer_shared_intermediate(layer_idx)
        self.shared_up = nn.Linear(d, hs, bias=False) if hs else None
        self.shared_down = nn.Linear(hs, d, bias=False) if hs else None
        self.shared_gate = nn.Linear(d, 1, bias=False) if hs and c.shared_expert_gated else None
        self.dynamic_k = c.use_dynamic_k
        if self.dynamic_k:
            self.k_min, self.k_max, self.pid_speed = c.dynamic_k_min, c.dynamic_k_max, c.dynamic_k_pid_speed
            self.register_buffer("router_threshold", torch.tensor(DYNAMIC_K_THRESHOLD_INIT, dtype=torch.float32))
            self.register_buffer("actual_k_sum", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("actual_k_tokens", torch.zeros((), dtype=torch.float32), persistent=False)
        self.spline_coeff = nn.Parameter(torch.zeros(len(SPLINE_KNOTS))) if c.ffn_act == "splinekan7" else None
        # v8 (no RNG draws at construction)
        self.aux_softmax = c.router_aux_softmax
        self.bias_in_logits = c.router_bias_in_logits
        self.shared_gate_scale = 2.0 if c.shared_gate_scale_2 else None
        self.spline_kan = self.shared_spline_kan = None
        if c.ffn_act == "splinekan7_w7":  # #212: one [9, he] spline for the layer's routed experts, one for the shared
            self.spline_kan = spline_w7_init(he)
            self.shared_spline_kan = spline_w7_init(hs) if hs else None
        with torch.random.fork_rng(devices=[]):  # zero-init (init_golfo_weights): every other weight is unchanged
            self.doc_route_proj = nn.Linear(c.doc_routing_in_dim, E, bias=False) if c.use_doc_routing else None

    def use_grouped(self, dtype, device) -> bool:
        ok = GROUPED_MM is not None and dtype == torch.bfloat16 and device.type == "cuda"
        assert self.impl != "grouped" or ok, "moe_impl='grouped' needs torch._grouped_mm and bf16 on CUDA"
        return ok and self.impl != "loop"

    def router_logits(self, x, ids=None):
        """fp32 router logits [N, E] (call with autocast disabled). token_hybrid needs the flat input ids [N]."""
        xf = x.float()
        if self.router_type == "linear":
            return F.linear(xf, self.router.weight.float())
        if self.router_type == "lowrank":
            return F.linear(F.linear(xf, self.router_down.weight.float()), self.router_up.weight.float())
        if self.router_type == "token_hybrid":
            assert ids is not None, "router_type token_hybrid needs the input ids"
            return self.tok_router(ids).float() + \
                F.linear(F.linear(xf, self.router_down.weight.float()), self.router_up.weight.float())
        a = F.linear(xf, self.router_k1.weight.float())
        b = F.linear(xf, self.router_k2.weight.float())
        return (a.unsqueeze(-1) + b.unsqueeze(-2)).reshape(x.shape[0], self.n_experts)

    @torch.no_grad()
    def router_row_norms(self) -> torch.Tensor:
        """Per-expert router weight norms (health log): linear rows, router_up rows (lowrank), ||k1_i + k2_j||."""
        if self.router_type == "linear":
            return self.router.weight.float().norm(dim=1)
        if self.router_type in ("lowrank", "token_hybrid"):
            return self.router_up.weight.float().norm(dim=1)
        k1, k2 = self.router_k1.weight.float(), self.router_k2.weight.float()
        return (k1[:, None, :] + k2[None, :, :]).norm(dim=-1).reshape(-1)

    def routed(self, x, idx, w):
        return routed_expert_outputs(x, idx, w, self.w_up, self.w_down, self.n_experts,
                                     self.use_grouped(autocast_dtype(x), x.device), self.loop_align,
                                     group_align=self.group_align)

    def act(self):
        if self.spline_kan is not None:
            return partial(spline_kan7_w7, coeff=self.spline_kan)
        return "relu2" if self.spline_coeff is None else partial(spline_relu2, coeff=self.spline_coeff)

    def forward(self, z, ids=None, tok_w=None, drop=None, doc_state=None):
        """z [B, T, d] -> (output [B, T, d], aux or None). ids [B, T]: only read by router_type token_hybrid.
        v7 (training): tok_w [B, T] per-token balance weights (enable_router_weights: expert_load gets the weighted
        selections, expert_load_unw the counts, the Switch aux is weighted); drop = (shared rate, routed rate) floats
        or 0-D tensors: dropout on the shared-expert and the routed outputs separately (None: the block applies
        resid_dropout to the whole output, the v5.5 path).
        v8 doc_state [B, T, r] (use_doc_routing): rms-normalised causal document state; router logits +=
        doc_route_proj(doc_state)."""
        B, T, d = z.shape
        x = z.reshape(-1, d)
        if self.latent_dim:  # v6: router and routed experts read z_lat
            x = self.latent_norm(self.latent_down(z)).reshape(-1, self.latent_dim)
        keep = None
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.router_logits(x, ids.reshape(-1) if ids is not None else None)
            if self.doc_route_proj is not None:  # v8 document-conditioned routing (zero-init)
                assert doc_state is not None, "use_doc_routing: pass the document state"
                logits = logits + F.linear(doc_state.reshape(-1, doc_state.shape[-1]).float(),
                                           self.doc_route_proj.weight.float())
            if self.dynamic_k:
                scores, idx, w, keep = dynamic_k_routing(logits, self.expert_bias, self.router_threshold,
                                                         self.k_min, self.k_max)
            elif self.bias_in_logits:
                scores, idx, w = logit_topk_routing(logits, self.expert_bias, self.top_k)
            else:
                scores, idx, w = sigmoid_topk_routing(logits, self.expert_bias, self.top_k)
        if keep is not None:
            y, counts = routed_pair_outputs(x, idx, w, keep, self.w_up, self.w_down, self.n_experts,
                                            self.use_grouped(autocast_dtype(x), x.device), self.loop_align, self.act(),
                                            self.group_align)
        elif self.spline_coeff is not None or self.spline_kan is not None:
            y, counts = routed_expert_outputs(x, idx, w, self.w_up, self.w_down, self.n_experts,
                                              self.use_grouped(autocast_dtype(x), x.device), self.loop_align,
                                              self.act(), self.group_align)
        else:
            y, counts = self.routed(x, idx, w)
        if self.latent_dim:  # v6: back to the model width
            y = self.latent_up(y.view(B, T, self.latent_dim).to(z.dtype))
        if self.routed_scale != 1.0:  # v5.5 routed_scaling_factor (fp32, before the shared expert)
            y = y * self.routed_scale
        y = y.view(B, T, d).to(z.dtype)
        if drop is not None and self.training and dropout_active(drop[1]):  # v7 routed_dropout
            y = apply_dropout(y, drop[1])
        if self.shared_up is not None:
            if self.spline_coeff is not None:
                s = self.shared_down(spline_relu2(self.shared_up(z), self.spline_coeff))
            elif self.shared_spline_kan is not None:  # v8
                s = self.shared_down(spline_kan7_w7(self.shared_up(z), self.shared_spline_kan))
            else:
                s = self.shared_down(F.relu(self.shared_up(z)).square())
            if self.shared_gate is not None:
                if self.shared_gate_scale is not None:  # v8 shared_gate_scale_2 (#212: 1 at zero init)
                    s = s * (self.shared_gate_scale * torch.sigmoid(self.shared_gate(z)))
                else:
                    s = s * torch.sigmoid(self.shared_gate(z))
            if drop is not None and self.training and dropout_active(drop[0]):  # v7: resid_dropout, shared only
                s = apply_dropout(s, drop[0])
            y = y + s
        aux = None
        if self.training:
            wf = None
            with torch.no_grad():
                if tok_w is not None:  # v7 weighted balance statistics
                    wf = tok_w.reshape(-1).float()
                    sel = wf[:, None].expand(idx.shape)
                    if keep is not None:
                        sel = sel * keep.float()
                    wcounts = torch.zeros(self.n_experts, device=wf.device).index_add_(0, idx.reshape(-1),
                                                                                       sel.reshape(-1))
                    self.expert_load += wcounts
                    self.expert_load_unw += counts.float()
                else:
                    self.expert_load += counts.float()
                if keep is not None:
                    self.actual_k_sum += keep.sum().float()
                    self.actual_k_tokens += x.shape[0]
            if wf is None:
                aux = routing_aux_loss(self, logits, scores, counts, x.shape[0])
            else:
                aux = routing_aux_loss(self, logits, scores, wcounts, x.shape[0], wf)
        return y, aux


class HeadMoE(nn.Module):
    """Sparse routed low-rank logit experts on top of the generator head (lm_head_moe_experts > 0):

        gen_logits += sum_k w_k * w_head_out[e_k] @ silu(w_head_in[e_k] @ hn)     hn = norm(h) [d]

    with M experts of rank r (w_head_in [M, r, d], w_head_out [M, V, r]). Routing is the MoE's: fp32 sigmoid
    scores of head_router(hn), top-k with the aux-free head_expert_bias, normalised weights, Switch aux loss.
    w_head_out starts at zero, so the step-0 logits are exactly the base head's.
    """

    def __init__(self, c: GolfoUltraConfig):
        super().__init__()
        d, M, r, V = c.hidden_size, c.lm_head_moe_experts, c.lm_head_moe_rank, c.vocab_size
        self.n_experts, self.top_k, self.impl = M, c.lm_head_moe_topk, c.moe_impl
        self.group_align = c.moe_group_align
        self.loop_align = c.moe_group_align
        self.aux_loss_coef, self.router_logit_l2_coef = c.aux_loss_coef, c.router_logit_l2_coef
        self.aux_softmax = False  # v8 router_aux_softmax applies to the trunk MoE layers only
        self.head_router = nn.Linear(d, M, bias=False)
        self.register_buffer("head_expert_bias", torch.zeros(M, dtype=torch.float32))
        self.register_buffer("head_expert_load", torch.zeros(M, dtype=torch.float32), persistent=False)
        self.w_head_in = nn.Parameter(torch.empty(M, r, d))
        self.w_head_out = nn.Parameter(torch.empty(M, V, r))

    use_grouped = GolfoUltraMoE.use_grouped

    def forward(self, hn):
        """hn [B, T, d] -> (fp32 logit residual [B, T, V], aux loss or None)."""
        B, T, d = hn.shape
        x = hn.reshape(-1, d)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.head_router.weight.float())
            scores, idx, w = sigmoid_topk_routing(logits, self.head_expert_bias, self.top_k)
        y, counts = routed_expert_outputs(x, idx, w, self.w_head_in, self.w_head_out, self.n_experts,
                                          self.use_grouped(autocast_dtype(x), x.device), self.loop_align, "silu",
                                          self.group_align)
        aux = None
        if self.training:
            with torch.no_grad():
                self.head_expert_load += counts.float()
            aux = routing_aux_loss(self, logits, scores, counts, x.shape[0])
        return y.view(B, T, -1), aux


class GolfoUltraBlock(nn.Module):
    def __init__(self, c: GolfoUltraConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mlp_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.canon_a = CanonConv(c.hidden_size, c.canon_kernel_size) if c.use_canon else None
        self.canon_c = CanonConv(c.hidden_size, c.canon_kernel_size) if c.use_canon else None
        self.attn = GolfoUltraAttention(c, layer_idx)
        self.moe = GolfoUltraMoE(c, layer_idx)
        self.resid_dropout = c.resid_dropout
        self.routed_dropout = c.routed_dropout

    def forward(self, h, cos, sin, shared_kv, v0, mask, lag_valid, ids=None, tok_w=None, drop=None, ve=None,
                doc_state=None):
        """v7: tok_w [B, T] MoE balance weights (training); drop = (resid rate, routed rate) 0-D tensors from the
        dynamic dropout schedule (None: the config rates). v7.1 ve: symmetric value-table rows (or None).
        v8 doc_state: the routing document state (use_doc_routing) or None."""
        z = self.attn_norm(h)
        if self.canon_a is not None:
            z = self.canon_a(z, lag_valid)
        a, kv, v0 = self.attn(z, cos, sin, shared_kv, v0, mask, ve)
        resid = drop[0] if drop is not None else self.resid_dropout
        if self.training and dropout_active(resid):  # v5.5: position-local, so causal and document-local
            a = apply_dropout(a, resid)
        h = h + a
        z = self.mlp_norm(h)
        if self.canon_c is not None:
            z = self.canon_c(z, lag_valid)
        split = self.training and (drop is not None or self.routed_dropout > 0)  # v7: shared / routed rates
        moe_drop = (resid, drop[1] if drop is not None else self.routed_dropout) if split else None
        m, aux = self.moe(z, ids, tok_w, moe_drop, doc_state)
        if self.training and not split and self.resid_dropout > 0:
            m = F.dropout(m, p=self.resid_dropout, training=True)
        return h + m, kv, v0, aux


# ------------------------------------------------------------------------------------- lexical memory
# (lags of the n-gram, which token map each lag reads) for the 8 tables, in order.
LEX_TABLES = (
    ("raw_2g", ((1, "raw"), (0, "raw"))),
    ("raw_3g", ((2, "raw"), (1, "raw"), (0, "raw"))),
    ("canon_2g", ((1, "canon"), (0, "canon"))),
    ("canon_3g", ((2, "canon"), (1, "canon"), (0, "canon"))),
    ("canon_4g", ((3, "canon"), (2, "canon"), (1, "canon"), (0, "canon"))),
    ("canon_skip2g", ((2, "canon"), (0, "canon"))),
    ("suf3_2g", ((1, "canon"), (0, "suf"))),
    ("pref_suf", ((1, "canon"), (0, "pref"), (0, "suf"))),
    # v4 (lex_num_tables 9..12)
    ("raw_4g", ((3, "raw"), (2, "raw"), (1, "raw"), (0, "raw"))),
    ("canon_5g", ((4, "canon"), (3, "canon"), (2, "canon"), (1, "canon"), (0, "canon"))),
    ("canon_skip3g", ((3, "canon"), (1, "canon"), (0, "canon"))),
    ("suf3_3g", ((2, "canon"), (1, "canon"), (0, "suf"))),
)
# v7 lex_table_preset 262k_10: the 8 v1 tables, canon_5g and a canonical-bigram x 4-char-suffix table
LEX_TABLES_262K_10 = LEX_TABLES[:8] + (LEX_TABLES[9], ("suf4_2g", ((1, "canon"), (0, "suf4"))))
# Odd multipliers < 2^31 per n-gram slot (ids < 2^15, so sums stay far below 2^63).
LEX_MULTS = (1000003, 2147483587, 1640531527, 805306457, 1315423911)
# lex_num_hashes > 1: hash h >= 1 uses LEX_HASH_MULTS[h - 1] and the seed 7919 * (k + 1) + LEX_HASH_SALT * h.
LEX_HASH_MULTS = ((1597334677, 1431655751, 1073741827, 1876543211, 1234567891),
                  (1500450271, 1999999973, 1188899981, 1610612741, 1388888891),
                  (1220703125, 1717986919, 1952257861, 1103515245, 1664525017))
LEX_HASH_SALT = 104729


class LexicalMemory(nn.Module):
    """K hashed n-gram tables (zero matmul: gathers) -> gated projection into h0, plus the PLE input u.

    An n-gram is valid only if all of its positions are inside the window and in the current document; invalid
    n-grams read row 0 and are multiplied by 0.
    v4 lex_num_hashes H > 1: table k is H sub-tables tables[k][h] of sub_primes[k][h] rows (the H largest primes
    below prime_k // H); hash h of the n-gram indexes sub-table h, and the H rows are summed before the rms_norm.
    v7: lex_table_preset 262k_10 uses LEX_TABLES_262K_10 (suf4_id buffer, set by set_lexical_maps); training-only
    lex_whole_table_drop drops whole table rows per position before the gate and the PLE input; `drop` = (lex rate,
    whole-table rate) 0-D tensors from the dynamic schedule replace the config rates.
    """

    def __init__(self, c: GolfoUltraConfig):
        super().__init__()
        K, e, d = c.lex_num_tables, c.lex_embed_dim, c.hidden_size
        self.specs = LEX_TABLES_262K_10 if c.lex_table_preset == LEX_262K_10 else LEX_TABLES[:K]
        self.primes = [int(p) for p in c.lex_table_primes[:K]]
        self.num_hashes = c.lex_num_hashes
        if self.num_hashes == 1:
            self.tables = nn.ModuleList(nn.Embedding(p, e) for p in self.primes)
        else:
            self.sub_primes = [lex_subtable_primes(p, self.num_hashes) for p in self.primes]
            self.tables = nn.ModuleList(nn.ModuleList(nn.Embedding(q, e) for q in sp) for sp in self.sub_primes)
        self.gate = nn.Linear(d, K, bias=True)
        self.proj = nn.Linear(K * e, d, bias=False)
        self.ple_down = nn.Linear(K * e, c.ple_dim, bias=False) if c.ple_active else None
        self.dropout = c.lex_dropout
        self.whole_table_drop = c.lex_whole_table_drop
        self.register_buffer("canon_id", torch.arange(c.vocab_size, dtype=torch.long))
        self.register_buffer("suf3_id", torch.arange(c.vocab_size, dtype=torch.long))
        self.register_buffer("pref3_id", torch.arange(c.vocab_size, dtype=torch.long))
        self.uses_suf4 = any(src == "suf4" for _, slots in self.specs for _, src in slots)
        if self.uses_suf4:  # v7 262k_10
            self.register_buffer("suf4_id", torch.arange(c.vocab_size, dtype=torch.long))

    def indices(self, ids: torch.Tensor, lag_valid: list, with_acc: bool = False) -> list:
        """[(idx, valid)] per table: idx [B, T] (lex_num_hashes == 1) or [B, T, H] (one index per hash).
        with_acc: [(idx, valid, acc)] with the raw hash accumulators acc (before the modulo, same shape as idx)."""
        maps = {"raw": ids, "canon": self.canon_id[ids], "suf": self.suf3_id[ids], "pref": self.pref3_id[ids]}
        if self.uses_suf4:
            maps["suf4"] = self.suf4_id[ids]
        out = []
        for k, ((_, slots), prime) in enumerate(zip(self.specs, self.primes)):
            acc = torch.full_like(ids, 7919 * (k + 1))
            valid = torch.ones_like(ids, dtype=torch.bool)
            for i, (lag, src) in enumerate(slots):
                acc = acc + (shift_right(maps[src], lag) + 1) * LEX_MULTS[i]
                valid = valid & lag_valid[lag]
            if self.num_hashes == 1:
                e = (torch.where(valid, acc % prime, torch.zeros_like(acc)), valid)
                out.append(e + (acc,) if with_acc else e)
                continue
            idx, accs = [torch.where(valid, acc % self.sub_primes[k][0], torch.zeros_like(acc))], [acc]
            for h in range(1, self.num_hashes):
                acc_h = torch.full_like(ids, 7919 * (k + 1) + LEX_HASH_SALT * h)
                for i, (lag, src) in enumerate(slots):
                    acc_h = acc_h + (shift_right(maps[src], lag) + 1) * LEX_HASH_MULTS[h - 1][i]
                idx.append(torch.where(valid, acc_h % self.sub_primes[k][h], torch.zeros_like(acc_h)))
                accs.append(acc_h)
            e = (torch.stack(idx, -1), valid)
            out.append(e + (torch.stack(accs, -1),) if with_acc else e)
        return out

    @staticmethod
    def lookup(tbl: nn.Module, idx: torch.Tensor) -> torch.Tensor:
        """Rows of one table: tbl(idx), or the sum over the H sub-tables of tbl[h](idx[..., h])."""
        if isinstance(tbl, nn.Embedding):
            return tbl(idx)
        out = tbl[0](idx[..., 0])
        for h in range(1, len(tbl)):
            out = out + tbl[h](idx[..., h])
        return out

    def forward(self, ids, x_tok, lag_valid, indices: list | None = None, drop=None, return_parts: bool = False):
        """(injection [B, T, d], PLE input u or None). `indices` = self.indices(ids, lag_valid) if precomputed.
        v7 drop = (lex rate, whole-table rate) 0-D tensors (dynamic schedule) or None (config rates).
        v8 return_parts: also the K table rows (rms-normalised, invalid = 0, after the whole-table drop, before
        lex_dropout) as a third element, for use_lex_mid_inject."""
        parts = []
        if indices is None:
            indices = self.indices(ids, lag_valid)
        for tbl, (idx, valid, *_) in zip(self.tables, indices):
            row = self.lookup(tbl, idx)
            parts.append(rms_norm(row) * valid.unsqueeze(-1).to(row.dtype))
        if self.training:  # v7 lex_whole_table_drop
            wt = drop[1] if drop is not None else self.whole_table_drop
            if dropout_active(wt):
                parts = whole_table_dropout(parts, wt)
        g = torch.sigmoid(self.gate(rms_norm(x_tok)))
        gated = torch.cat([p * g[..., k:k + 1].to(p.dtype) for k, p in enumerate(parts)], dim=-1)
        lex_p = drop[0] if drop is not None else self.dropout
        drop_on = self.training and dropout_active(lex_p)  # v5.5 lex_dropout
        if drop_on:
            gated = apply_dropout(gated, lex_p)
        inject = self.proj(gated)
        u = None
        if self.ple_down is not None:
            rows = torch.cat(parts, dim=-1)
            if drop_on:
                rows = apply_dropout(rows, lex_p)
            u = rms_norm(self.ple_down(rows))
        return (inject, u, parts) if return_parts else (inject, u)


# ------------------------------------------------------------------------------------- output mixture
@dataclass
class MixturePieces:
    gen_logits: torch.Tensor      # [B, T, V] fp32
    w_gen: torch.Tensor           # [B, T] generator weight incl. the pointer null mass
    copy_w: torch.Tensor          # [B, T, T] weight on ids[j] (copy heads + document cache)
    suf_w: torch.Tensor           # [B, T, T] weight on ids[j + 1] (suffix + canonical suffix + induction heads)
    cont: torch.Tensor            # [B, T] ids[j + 1] (0 at the last position, never selected)
    branch_w: torch.Tensor        # [B, T, n_branches] router weights
    ind_w: torch.Tensor | None = None    # [B, T] mass of the induction heads inside suf_w (telemetry, detached)
    cache_w: torch.Tensor | None = None  # [B, T] mass of the document cache inside copy_w (telemetry, detached)
    # v6 mixture_fusion log_linear: fused logits [B, T, V] (copy_w / suf_w are None) and the per-position telemetry
    # masses (detached): sum of the copy-head + cache gates, sum of the suffix + induction gates
    fused_logits: torch.Tensor | None = None
    ptr_mass: torch.Tensor | None = None
    suf_mass: torch.Tensor | None = None
    # v7 use_hybrid_copy_logit: fused_logits are already log-probabilities (x - logsumexp(x), more accurate in fp32 than
    # log_softmax for rows with one dominant entry)
    log_normalized: bool = False


class OutputMixture(nn.Module):
    """Generator + neural copy pointer + exact 1..k-gram suffix continuation, mixed by a causal router.

    v2 branches (config flags): induction pointer heads (j < t, predict ids[j + 1]), canonical suffix branches
    (matches on canon_id, predict the raw ids[j + 1]) and a document unigram cache (weight on ids[j], j <= t).
    Router order: [gen, ptr_1..H, suf_1..S, csuf_1..S (use_canon_suffix), cache (use_doc_cache),
    suf_ext (use_extended_suffix)].
    v3: use_multilayer_pointer splits the pointer projection: heads 0..H-3 read hn (ptr_proj), head H-2 reads the
    mid-depth state h_mid, head H-1 takes q from hn and its keys from h_mid (ptr_proj_mid); the projection has
    3 * H * dp outputs in total, as without it. use_extended_suffix adds the suf_ext branch (normalised
    exp(suf_ext_log_w)-weighted 5-gram, 6-gram and skip-bigram matches, j < t, predicting ids[j + 1]) and the
    router stats max_j P_k and sum_j P_k^2 of the S suffix branches.
    v6: use_copy_pos_feats adds copy_pos_proj([log1p(t - doc_start) / log 1000, log1p(longest raw suffix match
    order) / log 32]) to the router logits (zero-init). mixture_fusion log_linear replaces the convex mixture by
    fused = gen_logits + sum_k softplus(a_k) * log1p(P_k(v) / (softplus(ll_log_eps_k) + 1e-3)) over the branches k
    (every pointer head, suffix, canonical suffix, cache and extended-suffix branch; P_k = that branch's distribution
    over the vocabulary, sum <= 1), with a_k = mix_gate(hn)_k + mix_stats(stats)_k (+ copy_pos_proj) + ll_bias_k
    (bias -2, zero-init weights). P_k(v) is accumulated in [T, T] space on the first in-document occurrence of each
    token (rep), so the only [B, T, V] tensor is the fused logits; log_probs = log_softmax(fused).
    v7: use_long_suffix_16 appends the suf_long branch (after suf_ext): weights 2.5^(min(len, 16) - 5) /
    sqrt(1 + (t - j) / 8) on the j < t whose longest suffix match len >= 5 (exact doubling), + softplus(skip_w) on
    skip-bigram matches with len < 3, times exp(-softplus(recency) (t - j) / max_len), normalised; predicts ids[j + 1];
    2 router stats (log1p of the matched count, max len / 16). use_copy_abstain adds abstain_out(silu(abstain_in(
    [hn, stats, per non-gen branch (modal mass, recency of the modal token, share of the other branches agreeing,
    log p_gen(modal token) / 10), log Z_gen / 10]))) to the router logits (zero-init abstain_out; features detached,
    0 for a branch without mass). use_hybrid_copy_logit (convex fusion): fused = log p_mix + sum_k g_k log1p(P_k(v) /
    eps_k) over the suffix / canonical / cache / extended / long branches (g = hyb_gate(hn) + hyb_bias, zero init;
    eps_k = softplus(hyb_log_eps_k) + 1e-3), log_probs = log_softmax(fused).
    """

    def __init__(self, c: GolfoUltraConfig):
        super().__init__()
        H, dp, S, d = c.pointer_heads, c.pointer_dim, c.num_suffix_branches, c.hidden_size
        self.H, self.dp, self.S, self.max_len = H, dp, S, c.max_position_embeddings
        self.n_ind = c.num_induction_heads                                # the last n_ind pointer heads
        self.canon_suffix, self.doc_cache = c.use_canon_suffix, c.use_doc_cache
        self.n_buckets = c.pointer_dist_buckets
        self.multilayer = c.use_multilayer_pointer
        self.pointer_scale = float(c.pointer_scale)
        if self.multilayer:  # hn: (q, k_before, k_curr) of heads 0..H-3 + q of head H-1; h_mid: head H-2 + keys of H-1
            self.ptr_proj = nn.Linear(d, (3 * (H - 2) + 1) * dp, bias=False)
            self.ptr_proj_mid = nn.Linear(d, 5 * dp, bias=False)
        else:
            self.ptr_proj = nn.Linear(d, 3 * H * dp, bias=False)        # q, k_before, k_curr
        self.ptr_log_tau = nn.Parameter(torch.zeros(H))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(H, c.pointer_dist_buckets))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(H))
        self.ptr_lex_bonus = nn.Parameter(torch.zeros(H, 3))
        self.ptr_null = nn.Parameter(torch.zeros(H))
        self.suf_recency = nn.Parameter(torch.full((S,), math.log(math.expm1(c.suffix_recency_init))))
        self.suf_discount = nn.Parameter(torch.full((S,), float(c.suffix_discount_init)))
        if self.canon_suffix:
            self.csuf_recency = nn.Parameter(torch.full((S,), math.log(math.expm1(c.suffix_recency_init))))
            self.csuf_discount = nn.Parameter(torch.full((S,), float(c.suffix_discount_init)))
        if self.doc_cache:
            self.cache_decay = nn.Parameter(torch.full((1,), math.log(math.expm1(c.doc_cache_decay_init))))
        self.ext_suffix = c.use_extended_suffix
        if self.ext_suffix:  # log weights of the 5-gram, 6-gram and skip-bigram matches
            self.suf_ext_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0]))
        self.mix_gate = nn.Linear(d, c.num_mix_branches, bias=False)
        self.mix_stats = nn.Linear(c.num_mix_stats, c.num_mix_branches, bias=False)
        self.mix_bias_init = tuple(float(v) for v in c.mix_bias_init)
        self.log_linear = c.mixture_fusion == "log_linear"
        self.pos_feats = c.use_copy_pos_feats
        if self.pos_feats:  # v6: zero-init projection of the 2 causal position features (outside the RNG stream)
            with torch.random.fork_rng(devices=[]):
                self.copy_pos_proj = nn.Linear(2, c.num_mix_branches, bias=False)
        if self.log_linear:  # v6: evidence gate bias and evidence floor per branch (no gen entry)
            self.ll_bias = nn.Parameter(torch.full((c.num_mix_branches - 1,), LOG_LINEAR_GATE_BIAS_INIT))
            self.ll_log_eps = nn.Parameter(torch.zeros(c.num_mix_branches - 1))
        # v7 modules: registered last and outside the global RNG stream (every other weight is unchanged)
        self.long16 = c.use_long_suffix_16
        self.abstain = c.use_copy_abstain
        self.hybrid = c.use_hybrid_copy_logit
        with torch.random.fork_rng(devices=[]):
            if self.long16:
                self.long_suf_skip_w = nn.Parameter(torch.zeros(()))
                self.long_suf_recency = nn.Parameter(torch.full((1,), math.log(math.expm1(c.suffix_recency_init))))
            if self.abstain:
                self.abstain_in = nn.Linear(c.num_copy_abstain_inputs, c.copy_abstain_hidden, bias=True)
                self.abstain_out = nn.Linear(c.copy_abstain_hidden, c.num_mix_branches, bias=False)
            if self.hybrid:
                self.hyb_ids = tuple(k - 1 for k in c.hybrid_branch_ids)       # indices into the non-gen branches
                n_hyb = len(self.hyb_ids)
                self.hyb_gate = nn.Linear(d, n_hyb, bias=False)
                self.hyb_bias = nn.Parameter(torch.zeros(n_hyb))
                self.hyb_log_eps = nn.Parameter(torch.full((n_hyb,), self.hybrid_eps_raw(c.hybrid_copy_eps_init)))

    @staticmethod
    def hybrid_eps_raw(eps0: float) -> float:
        """hyb_log_eps value with softplus(raw) + 1e-3 = eps0."""
        return math.log(math.expm1(eps0 - 1e-3))

    def forward(self, hn, ids, doc, gen_logits, canon=None, h_mid=None) -> MixturePieces:
        with torch.autocast(device_type=hn.device.type, enabled=False):
            return self._pieces(hn.float(), ids, doc, gen_logits.float(), canon,
                                h_mid.float() if h_mid is not None else None)

    def _pointer_qkk(self, hn, h_mid):
        """(q, k_before, k_curr), each [B, T, H, dp]."""
        B, T, _ = hn.shape
        H, dp = self.H, self.dp
        if not self.multilayer:
            return self.ptr_proj(hn).view(B, T, 3, H, dp).unbind(2)
        a = self.ptr_proj(hn)
        q0, kb0, kc0 = a[..., :3 * (H - 2) * dp].reshape(B, T, 3, H - 2, dp).unbind(2)
        q_x = a[..., 3 * (H - 2) * dp:].reshape(B, T, 1, dp)
        b = self.ptr_proj_mid(h_mid)
        q_m, kb_m, kc_m = b[..., :3 * dp].reshape(B, T, 3, 1, dp).unbind(2)
        kb_x, kc_x = b[..., 3 * dp:].reshape(B, T, 2, 1, dp).unbind(2)
        return (torch.cat([q0, q_m, q_x], 2), torch.cat([kb0, kb_m, kb_x], 2), torch.cat([kc0, kc_m, kc_x], 2))

    def _extended_suffix(self, m):
        """suf_ext weights [B, T, T] (normalised over j) and has_match [B, T], from the raw match masks m (orders
        1..S+1, extended here to 6): 5-gram, 6-gram and skip-bigram (seq[t] == seq[j], seq[t-2] == seq[j-2])."""
        m = list(m)
        while len(m) < 6:
            m.append(m[-1] & shift_right(shift_right(m[-1], 1, dim=1, value=False), 1, dim=2, value=False))
        skip = m[0] & shift_right(shift_right(m[0], 2, dim=1, value=False), 2, dim=2, value=False)
        lw = self.suf_ext_log_w.exp()
        wk = lw[0] * m[4].float() + lw[1] * m[5].float() + lw[2] * skip.float()
        den = wk.sum(-1, keepdim=True)
        return torch.where(den > 0, wk / den.clamp_min(1e-30), torch.zeros_like(wk)), den.squeeze(-1) > 0

    def _suffix_branches(self, seq, strict, rel, recency, discount):
        """Exact 1..S-gram suffix matches of `seq` ([B, T] ids) for j < t in the same document.

        Returns (eq [B, T, T], m: S + 1 match masks, per-branch normalised weights on j, has_match per branch,
        router stats [B, T, 3S + 1]: log1p counts, matched-order fraction, first-occurrence share, entropy)."""
        S = self.S
        eq = seq[:, :, None] == seq[:, None, :]
        # exact suffix matches: m[k-1][b, t, j] = the k tokens ending at t equal the k tokens ending at j (j < t)
        m = [eq & strict]
        for _ in range(S):
            m.append(m[-1] & shift_right(shift_right(m[-1], 1, dim=1, value=False), 1, dim=2, value=False))
        cnt = [mk.sum(-1) for mk in m]                                           # [B, T] each, k = 1..S+1

        # suffix branches: recency decay, absolute discount on first occurrences, per-branch normalisation
        dist = rel.clamp_min(0).float() / self.max_len
        decay = F.softplus(recency)
        disc = torch.sigmoid(discount)
        suf_weights, has_match, stats = [], [], []
        for k in range(S):
            first = shift_right((cnt[k + 1] == 0).flip(-1), 1, value=False).flip(-1)  # (k+1)-gram at j+1 is new
            wk = m[k].float() * torch.exp(-decay[k] * dist)[None] * (1.0 - disc[k] * first.float())[:, None, :]
            den = wk.sum(-1, keepdim=True)
            has_match.append(den.squeeze(-1) > 0)
            suf_weights.append(torch.where(den > 0, wk / den.clamp_min(1e-30), torch.zeros_like(wk)))
        with torch.no_grad():
            counts = [torch.log1p(cnt[k].float()) for k in range(S)]
            max_order = torch.stack([cnt[k] > 0 for k in range(S)], -1).float().mean(-1)
            div, ent = [], []
            for k in range(S):
                first = shift_right((cnt[k + 1] == 0).flip(-1), 1, value=False).flip(-1)
                ordinal = shift_right((cnt[k + 1] + 1).flip(-1), 1, value=1).flip(-1).float()  # ordinal of j+1
                c_k = cnt[k].float().clamp_min(1.0)
                div.append((m[k] & first[:, None, :]).sum(-1).float() / c_k)
                inc = ordinal * torch.log(ordinal) - (ordinal - 1) * torch.log((ordinal - 1).clamp_min(1.0))
                ent.append((torch.log(c_k) - (m[k].float() * inc[:, None, :]).sum(-1) / c_k).clamp_min(0.0))
            stats = torch.stack(counts + [max_order] + div + ent, dim=-1)       # [B, T, 3S + 1]
        return eq, m, suf_weights, has_match, stats

    def _long_suffix(self, ids, strict, rel, m):
        """v7 suf_long weights [B, T, T] (normalised over j), has_match [B, T] and its 2 router stats [B, T, 2]."""
        with torch.no_grad():
            length = suffix_match_lengths(ids, strict, LONG_SUFFIX_MAX)
            dist = rel.clamp_min(0).float()
            over = (length - LONG_SUFFIX_MIN).clamp(0, LONG_SUFFIX_MAX - LONG_SUFFIX_MIN).float()
            base = torch.where(length >= LONG_SUFFIX_MIN, LONG_SUFFIX_GROWTH ** over /
                               torch.sqrt(1.0 + dist / LONG_SUFFIX_DIST_SCALE)[None], 0.0)
            skip = m[0] & shift_right(shift_right(m[0], 2, dim=1, value=False), 2, dim=2, value=False)
            skip_only = (skip & (length < 3)).float()
            stats = torch.stack([torch.log1p(((length >= LONG_SUFFIX_MIN) | skip).sum(-1).float()),
                                 length.amax(-1).float() / LONG_SUFFIX_MAX], dim=-1)
        wk = base + F.softplus(self.long_suf_skip_w) * skip_only
        wk = wk * torch.exp(-F.softplus(self.long_suf_recency) * dist / self.max_len)[None]
        den = wk.sum(-1, keepdim=True)
        return torch.where(den > 0, wk / den.clamp_min(1e-30), torch.zeros_like(wk)), den.squeeze(-1) > 0, stats

    @staticmethod
    def first_occurrence(ids, eq_allowed):
        """(rep, rep_cont) [B, T]: first in-document occurrence (<= t) of ids[t], and rep of ids[t + 1] (0 at T - 1)."""
        T = ids.shape[1]
        pos = torch.arange(T, device=ids.device)
        rep = torch.where(eq_allowed, pos[None, None, :], T).amin(-1)
        return rep, shift_right(rep.flip(-1), 1, value=0).flip(-1)

    @staticmethod
    def branch_token_mass(wk, nxt, rep, rep_cont):
        """Branch distribution over the vocabulary [B, T, T]: weights on slot j moved to rep(ids[j]) (or rep(ids[j +
        1]) for a next-token branch), so slot r holds the branch's mass on token ids[r]."""
        B, T = rep.shape
        idx = (rep_cont if nxt else rep)[:, None, :].expand(B, T, T)
        return torch.zeros_like(wk).scatter_add(-1, idx, wk)

    @torch.compiler.disable
    def _abstain_extra(self, stats, branches, ids, allowed, eq_allowed, gen_logits):
        """Detached summary features for v7 copy-abstain (eager to avoid Inductor multi-branch reduction CSE bug)."""
        with torch.no_grad():
            B, T = ids.shape
            pos = torch.arange(T, device=ids.device)
            rep, rep_cont = self.first_occurrence(ids, eq_allowed)
            lse = gen_logits.logsumexp(-1)
            conf, cand, has, rec, verify = [], [], [], [], []
            for wk, nxt in branches:
                c_k, slot = self.branch_token_mass(wk, nxt, rep, rep_cont).max(-1)
                h_k = c_k > 0
                tok = ids.gather(1, slot)
                occ = (ids[:, None, :] == tok[:, :, None]) & allowed                    # earlier copies of tok
                last = torch.where(occ, pos[None, None, :], -1).amax(-1)
                r_k = torch.log1p((pos[None] - last).clamp_min(0).float()) / ABSTAIN_REC_NORM
                v_k = (gen_logits.gather(-1, tok.unsqueeze(-1)).squeeze(-1) - lse) / ABSTAIN_LOG_SCALE
                conf.append(c_k)
                cand.append(tok)
                has.append(h_k)
                rec.append(torch.where(h_k, r_k, 0.0))
                verify.append(torch.where(h_k, v_k, 0.0))
            n = len(branches)
            cand_s, has_s = torch.stack(cand, -1), torch.stack(has, -1)                  # [B, T, n]
            agree = ((cand_s[..., :, None] == cand_s[..., None, :]) & has_s[..., None, :]).sum(-1) - 1
            support = torch.where(has_s, agree.float() / max(n - 1, 1), 0.0)
            per = torch.stack([torch.stack(conf, -1), torch.stack(rec, -1), support, torch.stack(verify, -1)], -1)
            return torch.cat([stats, per.reshape(B, T, 4 * n), (lse / ABSTAIN_LOG_SCALE).unsqueeze(-1)], -1)

    def _abstain_features(self, hn, stats, branches, ids, allowed, eq_allowed, gen_logits):
        """v7 copy-abstain MLP input [B, T, num_copy_abstain_inputs] (all but hn detached)."""
        extra = self._abstain_extra(stats, branches, ids, allowed, eq_allowed, gen_logits)
        return torch.cat([hn, extra], -1)

    def _hybrid(self, pc: MixturePieces, hn, branches, ids, eq_allowed) -> MixturePieces:
        """v7 use_hybrid_copy_logit: fused = log p_mix + sum_k g_k log1p(P_k / eps_k) over the hybrid branches."""
        B, T = ids.shape
        rep, rep_cont = self.first_occurrence(ids, eq_allowed)
        g = self.hyb_gate(hn) + self.hyb_bias                                            # [B, T, n_hyb]
        eps = F.softplus(self.hyb_log_eps) + 1e-3
        ev = None
        for i, k in enumerate(self.hyb_ids):
            wk, nxt = branches[k]
            e = g[..., i:i + 1] * torch.log1p(self.branch_token_mass(wk, nxt, rep, rep_cont) / eps[i])
            ev = e if ev is None else ev + e
        fused = self.log_probs(pc, ids).scatter_add(-1, ids[:, None, :].expand(B, T, T), ev)
        pc.fused_logits, pc.log_normalized = fused - fused.logsumexp(-1, keepdim=True), True
        pc.ptr_mass, pc.suf_mass = pc.copy_w.sum(-1).detach(), pc.suf_w.sum(-1).detach()
        return pc

    def _pieces(self, hn, ids, doc, gen_logits, canon=None, h_mid=None) -> MixturePieces:
        B, T, _ = hn.shape
        H, dp, S, dev, n_ind = self.H, self.dp, self.S, hn.device, self.n_ind
        pos = torch.arange(T, device=dev)
        rel = pos[:, None] - pos[None, :]
        allowed = (rel >= 0)[None] & (doc[:, :, None] == doc[:, None, :])      # j <= t, same document
        strict = allowed & (rel > 0)[None]                                       # j < t
        eq, m, suf_weights, has_match, stats = self._suffix_branches(ids, strict, rel, self.suf_recency,
                                                                     self.suf_discount)
        cont = shift_right(ids.flip(-1), 1, value=0).flip(-1)                    # ids[j + 1]
        if self.canon_suffix:  # same matching on canonical ids; the branches still predict the raw ids[j + 1]
            _, _, csuf_weights, c_has_match, c_stats = self._suffix_branches(canon, strict, rel, self.csuf_recency,
                                                                             self.csuf_discount)
            stats = torch.cat([stats, c_stats], dim=-1)
        if self.ext_suffix:
            ext_w, ext_has_match = self._extended_suffix(m)
            with torch.no_grad():  # concentration of each suffix branch over j: max weight, sum of squared weights
                conc = [p.amax(-1) for p in suf_weights] + [p.square().sum(-1) for p in suf_weights]
                stats = torch.cat([stats, torch.stack(conc, dim=-1)], dim=-1)
        if self.long16:  # v7 suf_long branch
            long_w, long_has_match, long_stats = self._long_suffix(ids, strict, rel, m)
            stats = torch.cat([stats, long_stats], dim=-1)

        # neural pointer: heads 0..H-n_ind-1 copy ids[j] (j <= t); the n_ind induction heads predict ids[j + 1]
        # (j < t, so j + 1 <= t is in the same document)
        q, kb, kc = self._pointer_qkk(hn, h_mid)
        key = kc + shift_right(kb, 1) * same_doc_lag(doc, 1)[..., None, None].float()
        tau = torch.exp(self.ptr_log_tau) / math.sqrt(dp)
        if self.pointer_scale != 1.0:  # v8 (#212: 1.65)
            tau = tau * self.pointer_scale
        score = torch.einsum("bthd,bjhd->bhtj", rms_norm(q), rms_norm(key)) * tau[None, :, None, None]
        buckets = log_distance_buckets(T, self.n_buckets, self.max_len, dev)
        score = score + self.ptr_dist_bias[:, buckets][None]
        freq = torch.log1p((eq & allowed).sum(-1).float())                       # count of ids[j] up to j
        score = score + self.ptr_freq_scale[None, :, None, None] * freq[:, None, None, :]
        Hc = H - n_ind
        for n in range(3):  # ids[j - n .. j - 1] == ids[t - n .. t]: bonus for copying ids[j]
            if n < len(m):
                lexm = shift_right(m[n], 1, dim=2, value=False) & allowed
                if n_ind:  # induction heads: ids[j - n .. j] == ids[t - n .. t] (m[n] already has j < t)
                    lexm = torch.cat([lexm[:, None].expand(B, Hc, T, T), m[n][:, None].expand(B, n_ind, T, T)], 1)
                    score = score + self.ptr_lex_bonus[:, n][None, :, None, None] * lexm.float()
                else:
                    score = score + self.ptr_lex_bonus[:, n][None, :, None, None] * lexm[:, None].float()
        if n_ind:
            head_mask = torch.cat([allowed[:, None].expand(B, Hc, T, T), strict[:, None].expand(B, n_ind, T, T)], 1)
            score = score.masked_fill(~head_mask, NEG_INF)
        else:
            score = score.masked_fill(~allowed[:, None], NEG_INF)
        null = self.ptr_null[None, :, None, None].expand(B, H, T, 1)
        p = torch.cat([score, null], dim=-1).softmax(-1)
        copy_h, null_h = p[..., :-1], p[..., -1]                                  # [B, H, T, T], [B, H, T]

        # router over [gen, ptr_1..H, suf_1..S, csuf_1..S, cache, suf_ext, suf_long]
        branches = None
        if self.log_linear or self.abstain or self.hybrid:  # [(weights on slot j, predicts ids[j + 1])], no gen
            branches = [(copy_h[:, h], h >= Hc) for h in range(H)] + [(wk, True) for wk in suf_weights]
            if self.canon_suffix:
                branches += [(wk, True) for wk in csuf_weights]
            if self.doc_cache:
                age = rel.clamp_min(0).float() / self.max_len
                cw = allowed.float() * torch.exp(-F.softplus(self.cache_decay) * age)[None]
                branches.append((cw / cw.sum(-1, keepdim=True), False))
            if self.ext_suffix:
                branches.append((ext_w, True))
            if self.long16:
                branches.append((long_w, True))
        if self.log_linear:
            r = self.mix_gate(hn) + self.mix_stats(stats)
        else:
            r = self.mix_gate(hn) + self.mix_stats(stats) + torch.tensor(self.mix_bias_init, device=dev)
        if self.pos_feats:
            r = r + self.copy_pos_proj(self._pos_features(ids, doc, m))
        if self.abstain:  # v7: zero-init residual MLP on the router logits
            feats = self._abstain_features(hn, stats, branches, ids, allowed, eq & allowed, gen_logits)
            r = r + self.abstain_out(F.silu(self.abstain_in(feats)))
        if self.log_linear:
            return self._log_linear(r, branches, ids, gen_logits, eq & allowed, cont, Hc, n_ind)
        never = torch.zeros_like(has_match[0])
        masks = [never] * (1 + H) + [~h for h in has_match]
        if self.canon_suffix:
            masks += [~h for h in c_has_match]
        if self.doc_cache:  # j = t is always in the cache
            masks += [never]
        if self.ext_suffix:
            masks += [~ext_has_match]
        if self.long16:
            masks += [~long_has_match]
        no_match = torch.stack(masks, dim=-1)
        w = r.masked_fill(no_match, NEG_INF).softmax(-1)
        w_ptr = w[..., 1:1 + H].permute(0, 2, 1)                                  # [B, H, T]
        w_gen = w[..., 0] + (w_ptr * null_h).sum(1)
        if n_ind:
            copy_w = (w_ptr[:, :Hc].unsqueeze(-1) * copy_h[:, :Hc]).sum(1)
        else:
            copy_w = (w_ptr.unsqueeze(-1) * copy_h).sum(1)
        suf_w = sum(w[..., 1 + H + k].unsqueeze(-1) * suf_weights[k] for k in range(S))
        ind_w = cache_w = None
        if n_ind:
            ind_term = (w_ptr[:, Hc:].unsqueeze(-1) * copy_h[:, Hc:]).sum(1)
            suf_w = suf_w + ind_term
            ind_w = ind_term.detach().sum(-1)
        if self.canon_suffix:
            suf_w = suf_w + sum(w[..., 1 + H + S + k].unsqueeze(-1) * csuf_weights[k] for k in range(S))
        i_cache = 1 + H + S * (2 if self.canon_suffix else 1)
        if self.doc_cache:  # sum_{j <= t, same doc} exp(-softplus(c) (t - j) / max_len) on ids[j], normalised
            age = rel.clamp_min(0).float() / self.max_len
            cw = allowed.float() * torch.exp(-F.softplus(self.cache_decay) * age)[None]
            cache_term = w[..., i_cache].unsqueeze(-1) * (cw / cw.sum(-1, keepdim=True))
            copy_w = copy_w + cache_term
            cache_w = cache_term.detach().sum(-1)
        if self.ext_suffix:
            suf_w = suf_w + w[..., i_cache + int(self.doc_cache)].unsqueeze(-1) * ext_w
        if self.long16:
            suf_w = suf_w + w[..., i_cache + int(self.doc_cache) + int(self.ext_suffix)].unsqueeze(-1) * long_w
        pc = MixturePieces(gen_logits, w_gen, copy_w, suf_w, cont, w, ind_w, cache_w)
        if self.hybrid:
            return self._hybrid(pc, hn, branches, ids, eq & allowed)
        return pc

    @staticmethod
    def _pos_features(ids, doc, m) -> torch.Tensor:
        """[B, T, 2] causal features: log1p(t - doc_start(t)) / log 1000 and log1p(longest raw suffix match order in
        1..S+1, 0 without a match) / log 32. Both reset at <eos> (doc_start = the latest <eos> at or before t, the
        match masks m are restricted to j < t of the same document)."""
        with torch.no_grad():
            T = ids.shape[1]
            pos = torch.arange(T, device=ids.device)
            start = torch.where(shift_right(doc, 1, value=-1) != doc, pos[None], 0).cummax(-1).values
            match = torch.stack([mk.any(-1) for mk in m], -1).sum(-1).float()   # nested masks: longest order
            return torch.stack([torch.log1p((pos[None] - start).float()) / COPY_POS_NORM[0],
                                torch.log1p(match) / COPY_POS_NORM[1]], -1)

    def _log_linear(self, r, branches, ids, gen_logits, eq_allowed, cont, Hc, n_ind) -> MixturePieces:
        """Log-linear fusion. branches: [(weights [B, T, T] on slot j, predicts ids[j + 1] (True) or ids[j])] in the
        router order without gen. Each branch's mass on token v sits at rep(v) = its first occurrence in the
        document (j <= t), so P_k [B, T, T] = scatter_add of the weights onto rep(ids[j]) (or rep(ids[j + 1]))."""
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        rep = torch.where(eq_allowed, pos[None, None, :], T).amin(-1)              # [B, T] first occurrence, <= t
        rep_cont = shift_right(rep.flip(-1), 1, value=0).flip(-1)                  # rep(ids[j + 1])
        a = F.softplus(r[..., 1:] + self.ll_bias)                                  # [B, T, n_branches - 1]
        eps = F.softplus(self.ll_log_eps) + 1e-3
        ev = None
        for k, (wk, nxt) in enumerate(branches):
            idx = (rep_cont if nxt else rep)[:, None, :].expand(B, T, T)
            pk = torch.zeros_like(wk).scatter_add(-1, idx, wk)                     # P_k(ids[r]) at slot r = rep
            e = a[..., k:k + 1] * torch.log1p(pk / eps[k])
            ev = e if ev is None else ev + e
        fused = gen_logits.scatter_add(-1, ids[:, None, :].expand(B, T, T), ev)
        g = a.detach()
        H = Hc + n_ind
        n_suf = len(branches) - H - int(self.doc_cache) - int(self.ext_suffix) - int(self.long16)
        cache_w = g[..., H + n_suf] if self.doc_cache else None
        ind_w = g[..., Hc:H].sum(-1) if n_ind else None
        ptr_mass = g[..., :Hc].sum(-1) + (cache_w if cache_w is not None else 0.0)
        suf_mass = g[..., H:H + n_suf].sum(-1) + (ind_w if ind_w is not None else 0.0)
        if self.ext_suffix:
            suf_mass = suf_mass + g[..., H + n_suf + int(self.doc_cache)]
        if self.long16:
            suf_mass = suf_mass + g[..., -1]
        return MixturePieces(gen_logits, torch.ones_like(g[..., 0]), None, None, cont, g, ind_w, cache_w,
                             fused_logits=fused, ptr_mass=ptr_mass, suf_mass=suf_mass)

    @staticmethod
    def log_probs(pc: MixturePieces, ids: torch.Tensor) -> torch.Tensor:
        """log p_mix over the vocabulary [B, T, V] (fp32)."""
        if pc.fused_logits is not None:  # v6 log_linear (v7 hybrid: already normalised)
            return pc.fused_logits if pc.log_normalized else F.log_softmax(pc.fused_logits, dim=-1)
        B, T = ids.shape
        probs = pc.w_gen.unsqueeze(-1) * pc.gen_logits.softmax(-1)
        probs = probs.scatter_add(-1, ids[:, None, :].expand(B, T, T), pc.copy_w)
        probs = probs.scatter_add(-1, pc.cont[:, None, :].expand(B, T, T), pc.suf_w)
        return probs.clamp_min(1e-30).log()

    @staticmethod
    def target_log_probs(pc: MixturePieces, ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """log p_mix(targets) [B, T] without materialising p over the vocabulary (training path)."""
        tgt = targets.clamp_min(0)
        if pc.log_normalized:  # v7 hybrid: the fused log-probabilities at the targets
            return pc.fused_logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if pc.fused_logits is not None:  # v6 log_linear: exact cross-entropy of the fused logits
            V = pc.fused_logits.shape[-1]
            return -F.cross_entropy(pc.fused_logits.reshape(-1, V), tgt.reshape(-1), reduction="none").view_as(tgt)
        log_gen = pc.gen_logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - pc.gen_logits.logsumexp(-1)
        p_other = (pc.copy_w * (ids[:, None, :] == tgt[:, :, None])).sum(-1) + \
            (pc.suf_w * (pc.cont[:, None, :] == tgt[:, :, None])).sum(-1)
        return torch.logaddexp(pc.w_gen.clamp_min(1e-30).log() + log_gen, p_other.clamp_min(1e-30).log())


# ------------------------------------------------------------------------------- v6 mid-depth readout
class MidLexReadout(nn.Module):
    """Context-gated n-gram readout injected into the residual stream before layer mid_lex_layer (use_mid_lex):

        mem = cat_k rms(tables[k](raw hash of lexical table OUTPUT_LEX_TABLE_IDS[k] mod own prime)) * valid_k
        g = sigmoid(rms(key(mem)) . rms(h) / sqrt(d) + gate_bias);   h += proj(mem * g)

    Own tables of the mid_lex_preset sizes (lex_num_hashes > 1: sub-tables, like the output lex), the lexical
    memory's indices (no extra hashing), lex_dropout on mem in training. proj is zero-initialised (the step-0
    model is unchanged)."""

    def __init__(self, c: GolfoUltraConfig, num_hashes: int):
        super().__init__()
        n, e, d = c.mid_lex_tables, c.mid_lex_dim, c.hidden_size
        self.table_ids, self.d, self.dropout = c.mid_lex_ids, d, c.lex_dropout
        self.whole_table_drop = c.lex_whole_table_drop
        self.sizes = [q if num_hashes == 1 else lex_subtable_primes(q, num_hashes) for q in c.mid_lex_primes]
        self.tables = nn.ModuleList(
            nn.Embedding(q, e) if isinstance(q, int) else nn.ModuleList(nn.Embedding(qh, e) for qh in q)
            for q in self.sizes)
        self.key = nn.Linear(n * e, d, bias=False)
        self.proj = nn.Linear(n * e, d, bias=False)
        self.gate_bias = nn.Parameter(torch.full((1,), MID_LEX_GATE_BIAS_INIT))

    def forward(self, h: torch.Tensor, lex_idx: list, drop=None) -> torch.Tensor:
        """v7 drop = (lex rate, whole-table rate) 0-D tensors (dynamic schedule) or None (config rates)."""
        parts = []
        for j, (tbl, k) in enumerate(zip(self.tables, self.table_ids)):
            _, valid, acc = lex_idx[k]
            row = LexicalMemory.lookup(tbl, GolfoUltraForCausalLM.output_lex_own_index(acc, valid, self.sizes[j]))
            parts.append(rms_norm(row) * valid.unsqueeze(-1).to(row.dtype))
        if self.training:  # v7 lex_whole_table_drop
            wt = drop[1] if drop is not None else self.whole_table_drop
            if dropout_active(wt):
                parts = whole_table_dropout(parts, wt)
        mem = torch.cat(parts, dim=-1)
        lex_p = drop[0] if drop is not None else self.dropout
        if self.training and dropout_active(lex_p):
            mem = apply_dropout(mem, lex_p)
        score = (rms_norm(self.key(mem)).float() * rms_norm(h).float()).sum(-1, keepdim=True) / math.sqrt(self.d)
        g = torch.sigmoid(score + self.gate_bias.float())
        return self.proj(mem * g.to(mem.dtype))


# ------------------------------------------------------------------------------- v7 delta readout
class DeltaReadout(nn.Module):
    """Causal readout of earlier prediction errors (use_delta_readout), applied to h_L before the final norm:

        hn = rms(h);  q, k = rms(W_q hn), rms(W_k hn) per head;  err_j = W_v rms(embed(ids[j + 1])) - W_p hn_j
        s_tj = 1.5 / sqrt(hd) * exp(clamp(log_temp, -2, 2)) * q_t . k_j - softplus(decay) log1p(t - j)
               + logsigmoid(W_write hn_j)                          over j < t, same document, ids[j + 1] != <eos>
        h += sigmoid(W_gate hn - 1.5) * W_o (softmax_j over [s_t, 0 (null)] without the null) @ err

    ids[j + 1] with j < t is at most position t of the same document, so the readout is causal and document-local.
    W_o and W_gate start at zero (the step-0 model is unchanged), W_write at weight 0 / bias 2, decay at -1."""

    def __init__(self, c: GolfoUltraConfig):
        super().__init__()
        d, dd, nh = c.hidden_size, c.delta_readout_dim, c.delta_readout_heads
        self.heads, self.hd = nh, dd // nh
        self.q_proj = nn.Linear(d, dd, bias=False)
        self.k_proj = nn.Linear(d, dd, bias=False)
        self.val_proj = nn.Linear(d, dd, bias=False)
        self.pred_proj = nn.Linear(d, dd, bias=False)
        self.o_proj = nn.Linear(dd, d, bias=False)
        self.gate_proj = nn.Linear(d, 1, bias=False)
        self.write_proj = nn.Linear(d, nh, bias=True)
        self.log_temp = nn.Parameter(torch.zeros(nh))
        self.decay_raw = nn.Parameter(torch.full((nh,), DELTA_DECAY_INIT))

    def forward(self, h, ids, doc, next_emb, eos_id: int):
        B, T, _ = h.shape
        nh, hd = self.heads, self.hd
        hn = rms_norm(h)
        q = rms_norm(self.q_proj(hn).view(B, T, nh, hd).transpose(1, 2))
        k = rms_norm(self.k_proj(hn).view(B, T, nh, hd).transpose(1, 2))
        err = (self.val_proj(next_emb) - self.pred_proj(hn)).view(B, T, nh, hd).transpose(1, 2)
        temps = (DELTA_TEMP_SCALE / math.sqrt(hd)) * torch.exp(self.log_temp.float().clamp(-2.0, 2.0))
        scores = torch.matmul(q, k.transpose(-1, -2)).float() * temps[None, :, None, None]
        pos = torch.arange(T, device=h.device)
        log_dist = torch.log1p((pos[:, None] - pos[None, :]).clamp_min(0).float())
        scores = scores - F.softplus(self.decay_raw.float())[None, :, None, None] * log_dist
        scores = scores + F.logsigmoid(self.write_proj(hn).float()).transpose(1, 2).unsqueeze(-2)
        nxt = shift_right(ids.flip(-1), 1, value=eos_id).flip(-1)                       # ids[j + 1]
        valid = (pos[:, None] > pos[None, :])[None] & (doc[:, :, None] == doc[:, None, :]) & \
            (nxt != eos_id)[:, None, :]
        scores = scores.masked_fill(~valid[:, None], NEG_INF)
        null = torch.zeros(B, nh, T, 1, device=h.device, dtype=scores.dtype)
        attn = torch.cat([scores, null], dim=-1).softmax(-1)[..., :-1]
        ret = torch.matmul(attn.to(err.dtype), err).transpose(1, 2).reshape(B, T, nh * hd)
        gate = torch.sigmoid(self.gate_proj(hn) - DELTA_GATE_OFFSET)
        return h + (gate * self.o_proj(ret)).to(h.dtype)


# ------------------------------------------------------------------------------- v7.1 signed Engram
class SignedEngram(nn.Module):
    """One #212 Engram site (use_signed_engram), applied to the residual stream after a layer (or after the stack):

        hash_k = the k-th of 6 n-gram hashes of (raw ids, canonical ids) at lags 0..2 (canon 2-gram x 2, canon 3-gram
                 x 2, canon skip-2-gram, raw 2-gram), with <eos> in place of every position outside the document
        m = cat_k sign_k * rms(table_k(hash_k mod p_k)),  sign_k = +-1 from bit 16 of hash_k * 2654435761 + 17 (k + 1)
        g = sigmoid(rms(k_proj(m)) . rms(h) / sqrt(d) - 1.5);   h += scale * conv4(v_proj(m) * g)

    p_k = the largest primes below 65536 - 131 * site (coprime within and across sites). Every n-gram reads only
    positions t - 2..t of t's document, and the depthwise conv4 resets at <eos>, so the site is causal and
    document-local. Training: lex_whole_table_drop drops whole table rows, lex_dropout drops elements of m (the v7
    dynamic schedule rates when enabled). scale starts at zero (the step-0 model is unchanged)."""

    def __init__(self, c: GolfoUltraConfig, site: int):
        super().__init__()
        n, e, d = c.engram_num_tables, c.engram_dim, c.hidden_size
        self.site, self.d = site, d
        self.mods = _largest_primes_below(ENGRAM_BUCKETS - site * ENGRAM_SALT_STRIDE, n)
        self.tables = nn.ModuleList(nn.Embedding(q, e) for q in self.mods)
        self.k_proj = nn.Linear(n * e, d, bias=False)
        self.v_proj = nn.Linear(n * e, d, bias=False)
        self.conv = CanonConv(d, ENGRAM_CONV_K)
        self.scale = nn.Parameter(torch.zeros(d))
        self.dropout, self.whole_table_drop = c.lex_dropout, c.lex_whole_table_drop

    def hashes(self, ids: torch.Tensor, cid: torch.Tensor, lag_valid: list, eos_id: int) -> list:
        """The #212 EngramModule hashes (int64, >= 0) of the first len(self.tables) n-gram formulas."""
        prev1 = torch.where(lag_valid[1], shift_right(ids, 1), eos_id)
        cprev1 = torch.where(lag_valid[1], shift_right(cid, 1), eos_id)
        cprev2 = torch.where(lag_valid[2], shift_right(cid, 2), eos_id)
        s = self.site + 1
        return [cprev1 * (32771 + 17 * s) + cid,                              # canon 2-gram A
                cid * (40503 + 29 * s) + cprev1 * 131,                        # canon 2-gram B
                cprev2 * (68917 + 31 * s) + cprev1 * 31337 + cid,             # canon 3-gram A
                cprev2 * (92821 + 37 * s) + cprev1 * 17923 + cid * 7,         # canon 3-gram B
                cprev2 * (104729 + 41 * s) + cid,                             # canon skip-2-gram
                prev1 * (52433 + 43 * s) + ids][:len(self.tables)]            # raw 2-gram

    def forward(self, h, ids, cid, lag_valid, eos_id: int, drop=None):
        """v7 drop = (lex rate, whole-table rate) 0-D tensors (dynamic schedule) or None (config rates)."""
        parts = []
        for k, (tbl, hv, q) in enumerate(zip(self.tables, self.hashes(ids, cid, lag_valid, eos_id), self.mods)):
            row = rms_norm(tbl(hv % q))
            sign = 1.0 - 2.0 * (((hv * ENGRAM_SIGN_MULT + 17 * (k + 1)) >> 16) & 1).to(row.dtype)
            parts.append(row * sign.unsqueeze(-1))
        if self.training:  # v7 lex_whole_table_drop
            wt = drop[1] if drop is not None else self.whole_table_drop
            if dropout_active(wt):
                parts = whole_table_dropout(parts, wt)
        mem = torch.cat(parts, dim=-1)
        lex_p = drop[0] if drop is not None else self.dropout
        if self.training and dropout_active(lex_p):
            mem = apply_dropout(mem, lex_p)
        score = (rms_norm(self.k_proj(mem)).float() * rms_norm(h).float()).sum(-1, keepdim=True) / math.sqrt(self.d)
        val = self.v_proj(mem)
        out = self.conv(val * torch.sigmoid(score - ENGRAM_GATE_OFFSET).to(val.dtype), lag_valid)
        return h + (self.scale.to(out.dtype) * out).to(h.dtype)


# --------------------------------------------------------------------------------------------- model
@dataclass
class GolfoUltraOutput(CausalLMOutputWithPast):
    aux_loss: torch.Tensor | None = None
    mix_weights: torch.Tensor | None = None   # mean [w_gen, w_ptr, w_suf] over positions (return_aux=True)


class GolfoUltraPreTrainedModel(PreTrainedModel):
    config_class = GolfoUltraConfig
    base_model_prefix = "golfo_ultra"
    _no_split_modules = ["GolfoUltraBlock"]

    def _init_weights(self, module):
        """No-op: weights come from the checkpoint; fresh models call `init_golfo_weights()`."""


class GolfoUltraForCausalLM(GolfoUltraPreTrainedModel):
    def __init__(self, config: GolfoUltraConfig):
        super().__init__(config)
        c = config
        d = c.hidden_size
        self.embed_tokens = nn.Embedding(c.vocab_size, d)
        self.lex = LexicalMemory(c) if c.use_lexical_memory else None
        if c.use_morph_embed:
            self.morph_table = nn.Embedding(c.morph_vocab_size, c.morph_dim, padding_idx=0)
            self.morph_proj = nn.Linear(c.morph_dim, d, bias=False)
            self.morph_scale = nn.Parameter(torch.full((1,), 0.1))
            self.register_buffer("morph_ngram_ids", torch.zeros(c.vocab_size, c.morph_max_ngrams, dtype=torch.int32))
            self.register_buffer("morph_ngram_count", torch.zeros(c.vocab_size, dtype=torch.int32))
        L = c.num_hidden_layers
        if c.ple_active:
            self.ple_gate = nn.ModuleList(nn.Linear(d, c.ple_dim, bias=False) for _ in range(L - 1))
            self.ple_up = nn.ModuleList(nn.Linear(c.ple_dim, d, bias=False) for _ in range(L - 1))
        if c.use_unet_skips:
            self.unet_skip = nn.Parameter(torch.zeros(L // 2, d))
            self.x0_mix = nn.Parameter(torch.zeros(L, d))
        self.layers = nn.ModuleList(GolfoUltraBlock(c, i) for i in range(L))
        self.norm = RMSNorm(d, c.rms_norm_eps)
        r = c.lm_head_bottleneck_dim
        if r:
            self.lm_head_down = nn.Linear(d, r, bias=False)
            self.lm_head_norm = RMSNorm(r, c.rms_norm_eps)
        if c.lm_head_freq_split:  # v6: full-rank head on ids < split, rank lm_head_tail_dim on the rest
            sp, td = c.lm_head_freq_split, c.lm_head_tail_dim
            self.lm_head_top = nn.Linear(d, sp, bias=False)
            self.lm_head_tail_down = nn.Linear(d, td, bias=False)
            self.lm_head_tail_norm = RMSNorm(td, c.rms_norm_eps)
            self.lm_head_tail_up = nn.Linear(td, c.vocab_size - sp, bias=False)
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(r or d, c.vocab_size, bias=False)
        self.lm_head_moe = HeadMoE(c) if c.lm_head_moe_experts else None
        self.mixture = OutputMixture(c) if c.use_output_mixture else None
        if c.use_rosa:  # zero init: the injection starts at exactly 0
            self.rosa0_gate = nn.Linear(d, 1, bias=False)
            self.rosa0_scale = nn.Parameter(torch.zeros(d))
        if c.use_rosa_mid:
            self.rosa_mid_gate = nn.Linear(d, 1, bias=False)
            self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
        if c.use_output_lex:  # own tables with the sizes of the lexical tables whose indices they reuse
            n, oe = c.output_lex_tables, c.output_lex_dim
            if c.output_lex_preset:  # v5: the preset's primes (indexed with the raw hashes modulo these sizes)
                sizes = [q if self.lex.num_hashes == 1 else lex_subtable_primes(q, self.lex.num_hashes)
                         for q in c.output_lex_primes]
            else:
                sizes = [self.lex.primes[k] if self.lex.num_hashes == 1 else self.lex.sub_primes[k]
                         for k in c.output_lex_ids]
            self.out_lex_sizes = sizes
            self.out_lex_tables = nn.ModuleList(
                nn.Embedding(q, oe) if isinstance(q, int) else nn.ModuleList(nn.Embedding(qh, oe) for qh in q)
                for q in sizes)
            self.out_lex_gate = nn.Linear(d, n, bias=True)
            self.out_lex_proj = nn.Linear(n * oe, r or d, bias=False)
        if c.use_token_lag:
            self.tok_lag1 = nn.Parameter(torch.zeros(d))
            self.tok_lag2 = nn.Parameter(torch.zeros(d))
        if c.use_logit_calib and c.logit_calib_mode == "linear":
            self.logit_scale = nn.Parameter(torch.ones(1))
        # v5 modules draw nothing from the global RNG, so every other weight gets the same init as without them
        with torch.random.fork_rng(devices=[]):
            if c.use_bigram_logits:
                self.bigram_logits = nn.Embedding(c.vocab_size, c.vocab_size, _weight=torch.zeros(c.vocab_size,
                                                                                                  c.vocab_size))
                self.bigram_gate = nn.Linear(d, 1, bias=True)
        if c.use_attn_res:  # zero-init pseudo-queries: uniform depth averages at step 0
            self.attn_res_q = nn.Parameter(torch.zeros(L, d))
            self.attn_res_q_out = nn.Parameter(torch.zeros(d))
        # v6 mid-depth readout: built last and outside the global RNG stream, so every other weight gets the same
        # construction and init_golfo_weights draws as without it (zero-init proj: identical step-0 model)
        with torch.random.fork_rng(devices=[]):
            self.mid_lex = MidLexReadout(c, self.lex.num_hashes) if c.use_mid_lex else None
        # v7: final skips and delta readout, built last and outside the global RNG stream (zero-init outputs)
        with torch.random.fork_rng(devices=[]):
            if c.use_final_skips:
                self.final_skip_scales = nn.Parameter(torch.zeros(len(c.final_skip_layer_ids)))
                if c.final_backout_layer_id is not None:
                    self.final_backout_scale = nn.Parameter(torch.zeros(1))
            self.delta = DeltaReadout(c) if c.use_delta_readout else None
        # v7.1: doc trigger, signed Engram sites and symmetric value tables, built last and outside the global RNG
        # stream (zero-init outputs / gates: the step-0 model is unchanged)
        with torch.random.fork_rng(devices=[]):
            if c.use_doc_trigger:
                self.doc_trig_u = nn.Embedding(c.vocab_size, c.doc_trigger_rank)
                self.doc_trig_src_scale = nn.Parameter(torch.ones(c.vocab_size))
                self.doc_trig_out = nn.Linear(c.doc_trigger_rank, c.doc_trigger_out_dim, bias=False)
            self.engram_site_of = {l: i for i, l in enumerate(c.engram_layer_ids)}
            self.engrams = nn.ModuleList(SignedEngram(c, i) for i in range(c.num_engram_sites)) \
                if c.use_signed_engram else None
            self.sym_value_tables = nn.ModuleList(nn.Embedding(c.vocab_size, c.kv_dim)
                                                  for _ in range(c.sym_value_pairs)) \
                if c.use_sym_value_tables else None
        # v8: mid-depth lexical reinjection, morph-to-head, MoS head, logsigmoid calibration, own doc-routing bag and
        # doc-trigger gate, built last and outside the global RNG stream (zero-init outputs: the step-0 model is
        # unchanged except for the MoS mixture and the logsigmoid shift, which leave the log-probabilities at init
        # unchanged only for the calibration)
        with torch.random.fork_rng(devices=[]):
            if c.use_lex_mid_inject:
                self.lex_mid_gate = nn.Linear(d, c.lex_num_tables, bias=False)
                self.lex_mid_proj = nn.Linear(c.lex_num_tables * c.lex_embed_dim, d, bias=False)
            if c.use_morph_to_head:
                self.morph_to_head = nn.Linear(c.morph_dim, r or d, bias=False)
            if c.use_mos_morph:
                self.mos_a = nn.Linear(d, c.mos_rank, bias=False)
                self.mos_b = nn.Linear(c.mos_rank, c.vocab_size, bias=False)
                self.mos_gate = nn.Linear(d, 2, bias=True)
            if c.use_logit_calib and c.logit_calib_mode == "logsigmoid":
                self.calib_a = nn.Parameter(torch.zeros(1))
                self.calib_b = nn.Parameter(torch.zeros(1))
            if c.doc_routing_own_state:
                self.doc_route_emb = nn.Embedding(c.vocab_size, c.doc_routing_rank)
            if c.use_doc_trig_gate:
                self.doc_trig_gate = nn.Parameter(torch.full((1,), float(c.doc_trig_gate_init)))
        self.gen_anchor_on = False  # v6 train-config gen_anchor_coef > 0: enable_gen_anchor()
        self.dyn_dropout_on = False  # v7 train-config dropout_schedule: enable_dynamic_dropout()
        self.router_weighted = False  # v7 train-config router_weight_*: enable_router_weights()
        self.z_loss_scaled = False  # v7 train-config z_loss_cooldown_half: enable_z_loss_scale()
        self.post_init()

    # ------------------------------------------------------------------ HF plumbing
    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head  # None with lm_head_freq_split (two head matrices, nothing to tie)

    def enable_gen_anchor(self):
        """v6 generator anchoring (train config gen_anchor_coef > 0): training_terms blends the mixture NLL with the
        generator NLL using the gen_anchor_lam buffer, which the trainer fills every step (a tensor, so a changing
        value does not recompile torch.compile graphs)."""
        if not self.gen_anchor_on:
            self.register_buffer("gen_anchor_lam", torch.zeros((), device=self.embed_tokens.weight.device),
                                 persistent=False)
            self.gen_anchor_on = True

    def enable_dynamic_dropout(self):
        """v7 dropout schedule: the lexical, whole-table, residual and routed dropout rates come from the
        dropout_rates buffer [4] (non-persistent fp32), updated in place by set_dropout_rates (no recompile)."""
        if not self.dyn_dropout_on:
            self.register_buffer("dropout_rates", torch.zeros(4, device=self.embed_tokens.weight.device),
                                 persistent=False)
            self.dyn_dropout_on = True

    @torch.no_grad()
    def set_dropout_rates(self, lex: float, whole_table: float, resid: float, routed: float):
        assert self.dyn_dropout_on, "set_dropout_rates needs enable_dynamic_dropout()"
        rates = (lex, whole_table, resid, routed)
        assert all(0.0 <= float(r) < 1.0 for r in rates), rates
        self.dropout_rates.copy_(torch.tensor(rates, dtype=torch.float32))

    def drop_rates(self):
        """(lex, whole_table, resid, routed) 0-D tensors while training with enable_dynamic_dropout, else None."""
        return self.dropout_rates.unbind(0) if self.dyn_dropout_on and self.training else None

    def enable_router_weights(self):
        """v7 weighted router balancing: every MoE layer gets an expert_load_unw buffer (unweighted counts for the
        health stats) next to expert_load (weighted selections for the bias update)."""
        if not self.router_weighted:
            for m in self.moe_layers():
                m.register_buffer("expert_load_unw", torch.zeros_like(m.expert_load), persistent=False)
            self.router_weighted = True

    def enable_z_loss_scale(self):
        """v7 z_loss_cooldown_half: the z-loss is multiplied by the z_loss_scale buffer (non-persistent, 1 at init)."""
        if not self.z_loss_scaled:
            self.register_buffer("z_loss_scale", torch.ones((), device=self.embed_tokens.weight.device),
                                 persistent=False)
            self.z_loss_scaled = True

    def moe_layers(self):
        return [b.moe for b in self.layers]

    def routed_modules(self):
        """Every module with routed experts (the MoE layers, then the routed head if any)."""
        return self.moe_layers() + ([self.lm_head_moe] if self.lm_head_moe is not None else [])

    @torch.no_grad()
    def init_golfo_weights(self):
        """Fresh-model init (executor choice): matrices N(0, initializer_range); residual-out projections
        (o_proj, w_down, shared_down) N(0, initializer_range / sqrt(2L)); router N(0, router_init_std); token
        embedding N(0, embed_init_std); lexical rows N(0, lex_table_init_std = 1) (rms-normalised after the gather;
        lex_proj_zero_init zeroes lex.proj, a float lex_gate_bias_init fills lex.gate.bias); zero for the PLE up
        projections, head gates, the shared-expert gate, the lexical gate weight and the mixture router; RMSNorm
        weights 1 (q_norm: qk_gain_init). Canon (identity), value residual, U-Net/x0 mixes (0), lexical gate bias,
        pointer and suffix scalars keep their construction-time values.
        v2: lowrank router_down N(0, 1/sqrt(d)) and router_up N(0, router_init_std * sqrt(d / r)), product-key
        routers N(0, router_init_std / sqrt(2)) (both keep the linear router's logit scale at init); head router
        N(0, router_init_std), w_head_in N(0, initializer_range), w_head_out 0; morph rows
        N(0, lex_table_init_std) (row 0 = pad stays 0), morph_proj 0 (so x_tok is unchanged at init), morph_scale
        and cache_decay keep theirs.
        v3: ROSA gates and scales 0, ptr_proj_mid N(0, initializer_range), spline_coeff and suf_ext_log_w keep their
        construction values (0 and [2, 4, 0]), router_threshold DYNAMIC_K_THRESHOLD_INIT.
        v4: out_lex_tables rows N(0, lex_table_init_std) (like the lexical sub-tables), out_lex_proj and
        out_lex_gate.weight 0, out_lex_gate.bias OUTPUT_LEX_GATE_BIAS_INIT, tok_lag1/2 0, logit_scale 1.
        v5: bigram_logits and bigram_gate.weight 0, bigram_gate.bias bigram_gate_bias_init, attn_res_q(_out) 0.
        v6: latent_down N(0, 1/sqrt(d)), latent_up N(0, 1/sqrt(2 L d_lat)), lowrank / token_hybrid routers read
        moe_in_dim (d_lat with moe_latent_dim) in place of d, tok_router N(0, TOK_ROUTER_INIT_STD),
        copy_pos_proj 0, ll_bias / ll_log_eps keep their construction values (-2, 0), mid_lex tables
        N(0, lex_table_init_std), mid_lex.key N(0, initializer_range), mid_lex.proj 0, mid_lex.gate_bias -1.5,
        lm_head_top / lm_head_tail_down / lm_head_tail_up N(0, initializer_range).
        v7 (drawn after every other weight): delta q/k/val/pred N(0, initializer_range), delta o_proj, gate_proj and
        write_proj.weight 0, write_proj.bias 2, log_temp 0, decay_raw -1; final skip / backout scales 0; copy-abstain
        abstain_in N(0, initializer_range) (bias 0), abstain_out 0; hybrid gate and bias 0, hyb_log_eps from
        hybrid_copy_eps_init; long-suffix skip weight 0 and recency keep their construction values.
        v7.1 (drawn after every v7 weight): doc_trig_u N(0, DOC_TRIGGER_INIT_STD), doc_trig_src_scale 1, doc_trig_out
        0; Engram tables N(0, lex_table_init_std), k_proj N(0, initializer_range), v_proj N(0, initializer_range /
        sqrt(2L)), scale 0, conv identity; symmetric value tables N(0, SYM_VALUE_INIT_STD), their gates 0."""
        c = self.config
        std, out_std = c.initializer_range, c.initializer_range / math.sqrt(2 * c.num_hidden_layers)
        zero = (".head_gate.", ".shared_gate.", "lex.gate.weight", "mixture.mix_gate.", "mixture.mix_stats.",
                "mixture.copy_pos_proj.")
        out = ("o_proj.weight", "shared_down.weight", ".w_down")
        d, di = c.hidden_size, c.moe_in_dim
        late = []  # v7 parameters inside earlier modules: drawn after the loop
        v71 = []  # v7.1 parameters: drawn after the v7 ones
        v8 = []  # v8 parameters: drawn after the v7.1 ones
        for name, p in self.named_parameters():
            if name.startswith(V8_PARAM_PREFIXES) or name.endswith(V8_PARAM_SUFFIXES):
                v8.append((name, p))
            elif name.startswith(("doc_trig_", "engrams.", "sym_value_tables.")) or name.endswith(".attn.sym_v_gate"):
                v71.append((name, p))
            elif name.startswith(("mixture.abstain_", "mixture.hyb_", "mixture.long_suf_")):
                late.append((name, p))
            elif name.startswith("delta."):  # registered last: its draws follow every other weight's
                if name.endswith(("q_proj.weight", "k_proj.weight", "val_proj.weight", "pred_proj.weight")):
                    p.normal_(0.0, std)
                elif name.endswith(("o_proj.weight", "gate_proj.weight", "write_proj.weight", "log_temp")):
                    p.zero_()
                elif name == "delta.write_proj.bias":
                    p.fill_(DELTA_WRITE_BIAS_INIT)
                elif name == "delta.decay_raw":
                    p.fill_(DELTA_DECAY_INIT)
            elif name in ("final_skip_scales", "final_backout_scale"):
                p.zero_()
            elif name.startswith("mid_lex."):
                if name.startswith("mid_lex.tables."):
                    p.normal_(0.0, c.lex_table_init_std)
                elif name == "mid_lex.key.weight":
                    p.normal_(0.0, std)
                elif name == "mid_lex.proj.weight":
                    p.zero_()
                elif name == "mid_lex.gate_bias":
                    p.fill_(MID_LEX_GATE_BIAS_INIT)
            elif name.endswith(".latent_down.weight"):
                p.normal_(0.0, 1.0 / math.sqrt(d))
            elif name.endswith(".latent_up.weight"):
                p.normal_(0.0, 1.0 / math.sqrt(2 * c.num_hidden_layers * c.moe_latent_dim))
            elif name.endswith(".tok_router.weight"):
                p.normal_(0.0, TOK_ROUTER_INIT_STD)
            elif name.startswith(("rosa0_", "rosa_mid_")):
                p.zero_()
            elif name in ("bigram_logits.weight", "bigram_gate.weight", "attn_res_q", "attn_res_q_out"):
                p.zero_()
            elif name == "bigram_gate.bias":
                p.fill_(c.bigram_gate_bias_init)
            elif name in ("out_lex_proj.weight", "out_lex_gate.weight", "tok_lag1", "tok_lag2"):
                p.zero_()
            elif name == "out_lex_gate.bias":
                p.fill_(OUTPUT_LEX_GATE_BIAS_INIT)
            elif name.startswith("out_lex_tables."):
                p.normal_(0.0, c.lex_table_init_std)
            elif name == "logit_scale":
                p.fill_(1.0)
            elif name == "mixture.ptr_proj_mid.weight":
                p.normal_(0.0, std)
            elif name.endswith(".router_down.weight"):
                p.normal_(0.0, 1.0 / math.sqrt(di))
            elif name.endswith(".router_up.weight"):
                p.normal_(0.0, c.router_init_std * math.sqrt(di / c.router_rank))
            elif name.endswith((".router_k1.weight", ".router_k2.weight")):
                p.normal_(0.0, c.router_init_std / math.sqrt(2.0))
            elif name == "lm_head_moe.head_router.weight":
                p.normal_(0.0, c.router_init_std)
            elif name == "lm_head_moe.w_head_in":
                p.normal_(0.0, std)
            elif name in ("lm_head_moe.w_head_out", "morph_proj.weight"):
                p.zero_()
            elif name == "morph_table.weight":
                p.normal_(0.0, c.lex_table_init_std)
                p[0].zero_()
            elif name == "lex.proj.weight" and c.lex_proj_zero_init:
                p.zero_()
            elif name == "lex.gate.bias" and c.lex_gate_bias_init is not None:
                p.fill_(c.lex_gate_bias_init)
            elif name == "embed_tokens.weight":
                p.normal_(0.0, c.embed_init_std)
            elif name.startswith("lex.tables."):
                p.normal_(0.0, c.lex_table_init_std)
            elif name.startswith("ple_up.") or any(z in name for z in zero):
                p.zero_()
            elif name.endswith(".router.weight"):
                p.normal_(0.0, c.router_init_std)
            elif name.endswith(out):
                p.normal_(0.0, out_std)
            elif name.endswith("q_norm.weight"):
                p.fill_(c.qk_gain_init)
            elif name.endswith("norm.weight"):
                p.fill_(1.0)
            elif name == "lm_head.weight" and c.lm_head_init_std is not None:  # v8 (same draw count)
                p.normal_(0.0, c.lm_head_init_std)
            elif name.endswith(".w_up") or (p.ndim == 2 and name.endswith("proj.weight")) or \
                    name.startswith("ple_gate.") or name in ("lm_head.weight", "lm_head_down.weight", "lm_head_top.weight",
                                                             "lm_head_tail_down.weight", "lm_head_tail_up.weight") or \
                    name.endswith(("shared_up.weight", "lex.proj.weight", "lex.ple_down.weight")):
                p.normal_(0.0, std)
        for name, p in late:
            if name == "mixture.abstain_in.weight":
                p.normal_(0.0, std)
            elif name == "mixture.hyb_log_eps":
                p.fill_(OutputMixture.hybrid_eps_raw(c.hybrid_copy_eps_init))
            elif name in ("mixture.abstain_in.bias", "mixture.abstain_out.weight", "mixture.hyb_gate.weight",
                          "mixture.hyb_bias", "mixture.long_suf_skip_w"):
                p.zero_()
        for name, p in v71:
            if name == "doc_trig_u.weight":
                p.normal_(0.0, DOC_TRIGGER_INIT_STD)
            elif name == "doc_trig_src_scale":
                p.fill_(1.0)
            elif name.startswith("engrams.") and ".tables." in name:
                p.normal_(0.0, c.lex_table_init_std)
            elif name.endswith(".k_proj.weight"):
                p.normal_(0.0, std)
            elif name.endswith(".v_proj.weight"):
                p.normal_(0.0, out_std)
            elif name.endswith(".conv.weight"):
                p.zero_()
                p[0].fill_(1.0)
            elif name.startswith("sym_value_tables."):
                p.normal_(0.0, SYM_VALUE_INIT_STD)
            else:  # doc_trig_out.weight, engrams.*.scale, layers.*.attn.sym_v_gate
                p.zero_()
        for name, p in v8:
            if name == "mos_a.weight":
                p.normal_(0.0, std)
            elif name == "mos_b.weight":
                p.normal_(0.0, MOS_B_INIT_STD)
            elif name == "doc_route_emb.weight":
                p.normal_(0.0, DOC_ROUTE_INIT_STD)
            elif name == "mos_gate.bias":
                p.copy_(torch.tensor(MOS_GATE_BIAS_INIT, dtype=p.dtype))
            elif name == "doc_trig_gate":
                p.fill_(c.doc_trig_gate_init)
            elif name.endswith(".attn.xsa_alpha"):
                p.fill_(1.0)
            elif name.endswith(("moe.spline_kan", "moe.shared_spline_kan")):
                p.zero_()
                p[1].fill_(1.0)
            else:  # lex_mid_gate / lex_mid_proj / morph_to_head / mos_gate.weight / doc_route_proj, calib_a / calib_b
                p.zero_()
        for moe in self.moe_layers():
            moe.expert_bias.zero_()
            moe.expert_load.zero_()
            if self.router_weighted:
                moe.expert_load_unw.zero_()
            if moe.dynamic_k:
                moe.router_threshold.fill_(DYNAMIC_K_THRESHOLD_INIT)
                moe.actual_k_sum.zero_()
                moe.actual_k_tokens.zero_()
        if self.lm_head_moe is not None:
            self.lm_head_moe.head_expert_bias.zero_()
            self.lm_head_moe.head_expert_load.zero_()

    def set_lexical_maps(self, canon_id, suf3_id, pref3_id, suf4_id=None):
        """Copy the tokenizer maps into the lexical buffers; suf4_id (build_suffix4_map) is needed by 262k_10."""
        if self.lex is None:
            return
        pairs = [(self.lex.canon_id, canon_id), (self.lex.suf3_id, suf3_id), (self.lex.pref3_id, pref3_id)]
        if self.lex.uses_suf4:
            assert suf4_id is not None, "lex_table_preset 262k_10 needs suf4_id (build_suffix4_map)"
            pairs.append((self.lex.suf4_id, suf4_id))
        for buf, src in pairs:
            assert src.shape == buf.shape, (src.shape, buf.shape)
            buf.copy_(src.to(buf.device))

    def set_morph_maps(self, ngram_ids, ngram_count):
        if not self.config.use_morph_embed:
            return
        for buf, src in ((self.morph_ngram_ids, ngram_ids), (self.morph_ngram_count, ngram_count)):
            assert src.shape == buf.shape, (src.shape, buf.shape)
            buf.copy_(src.to(device=buf.device, dtype=buf.dtype))

    def morph_pooled(self) -> torch.Tensor:
        """[V, morph_dim] mean of each token's char n-gram embeddings (gathers and sums only)."""
        emb = self.morph_table(self.morph_ngram_ids.long())                    # [V, G, m]; pad rows are 0
        return emb.sum(1) / self.morph_ngram_count.clamp_min(1).unsqueeze(-1).to(emb.dtype)

    def morph_token_table(self) -> torch.Tensor:
        """[V, d] = morph_proj(mean of the token's char n-gram embeddings), for the whole vocabulary at once
        (static shape; 6 * V * morph_dim * d FLOPs per forward + backward)."""
        return self.morph_proj(self.morph_pooled())

    # ------------------------------------------------------------------ masks
    def attention_masks(self, ids: torch.Tensor, doc: torch.Tensor | None = None, impl: str | None = None) -> dict:
        """{window: mask} for the windows used by the layers: flex BlockMasks or dense bool masks."""
        c = self.config
        doc = doc_ids_from_input(ids, c.eos_token_id) if doc is None else doc
        impl = impl or self.resolve_attn_impl(ids.device)
        windows = {b.attn.window for b in self.layers}
        if impl == "flex":
            if c.swa_tile_aligned:
                return {w: flex_block_mask(doc, w, c.block_size, tile_aligned=True) for w in windows}
            return {w: flex_block_mask(doc, w, c.block_size) for w in windows}
        if c.swa_tile_aligned:
            return {w: dense_attention_mask(doc, w, c.block_size) for w in windows}
        return {w: dense_attention_mask(doc, w) for w in windows}

    def resolve_attn_impl(self, device) -> str:
        impl = self.config.attn_impl
        if impl == "auto":
            impl = "flex" if (device.type == "cuda" and flex_attention is not None and self.training) else "sdpa"
        assert impl == "sdpa" or flex_attention is not None, "flex_attention is not available"
        return impl

    # ------------------------------------------------------------------ forward
    def hidden_and_aux(self, ids: torch.Tensor, attn_masks: dict | None = None, return_mid: bool = False,
                       return_lex_idx: bool = False, router_w: torch.Tensor | None = None,
                       doc_state: torch.Tensor | None = None):
        """(norm(h_L), doc, aux); with return_mid also h_mid = rms_norm(h after layer L // 2 - 1) (None unless
        use_multilayer_pointer); with return_lex_idx also the lexical indices (lex.indices; None without lex)
        as the last element. v7 router_w [B, T]: per-token MoE balance weights (training, enable_router_weights).
        v8 doc_state: doc_state_raw(ids) if already computed (use_doc_routing; computed here otherwise)."""
        c = self.config
        B, T = ids.shape
        assert T <= c.max_position_embeddings, f"sequence length {T} > max_position_embeddings"
        doc = doc_ids_from_input(ids, c.eos_token_id)
        lag_valid = [same_doc_lag(doc, o) for o in range(max(c.canon_kernel_size, 4, c.lex_max_lag + 1))]
        if attn_masks is None:
            attn_masks = self.attention_masks(ids, doc)
        rot = int(c.head_dim * c.partial_rotary_factor) // 2 * 2
        cos, sin = rope_tables(T, rot, c.rope_theta, ids.device)

        x_tok = self.embed_tokens(ids)
        if c.norm_embed:
            x_tok = rms_norm(x_tok, c.rms_norm_eps)
        if c.use_token_lag:  # x_tok[t - 1], x_tok[t - 2] of the same document (0 otherwise)
            x1 = shift_right(x_tok, 1) * lag_valid[1].unsqueeze(-1).to(x_tok.dtype)
            x2 = shift_right(x_tok, 2) * lag_valid[2].unsqueeze(-1).to(x_tok.dtype)
            x_tok = x_tok + self.tok_lag1.to(x_tok.dtype) * x1 + self.tok_lag2.to(x_tok.dtype) * x2
        if c.use_morph_embed:
            x_tok = x_tok + (self.morph_scale * self.morph_token_table()[ids]).to(x_tok.dtype)
        h, u, lex_idx = x_tok, None, None
        drop = self.drop_rates()  # v7 dynamic dropout (None: the config rates)
        if self.lex is not None:
            if return_lex_idx or c.use_mid_lex:
                # v5 output_lex_preset and v6 use_mid_lex also need the raw hashes (the v4 call is kept otherwise)
                lex_idx = self.lex.indices(ids, lag_valid, True) \
                    if c.output_lex_primes is not None or c.use_mid_lex else self.lex.indices(ids, lag_valid)
            lex_out = self.lex(ids, x_tok, lag_valid, lex_idx, drop[:2] if drop is not None else None,
                               return_parts=c.use_lex_mid_inject)
            inject, u = lex_out[:2]
            lex_parts = lex_out[2] if c.use_lex_mid_inject else None  # v8: the input rows, reused at mid depth
            h = h + inject.to(h.dtype)
        if c.use_rosa:  # h0 += s0 * sigmoid(gate(rms(h0))) * rms(embed(ids[j* + 1])), zero where nothing matched
            src, has = rosa_retrieve(ids, doc, c.rosa_max_order)
            v = torch.where(has.unsqueeze(-1), rms_norm(self.embed_tokens(ids.gather(1, src))), 0.0)
            g = torch.sigmoid(self.rosa0_gate(rms_norm(h)))
            h = h + self.rosa0_scale.to(h.dtype) * g.to(h.dtype) * v.to(h.dtype)
        if c.use_rosa_mid:
            seq = self.lex.canon_id[ids] if self.lex is not None else ids
            mid_src, mid_has = rosa_retrieve(seq, doc, ROSA_MID_ORDER)
        x0, L = h, c.num_hidden_layers
        enc, shared_kv, v0, aux, h_mid = [], None, None, None, None
        ve_rows = [t(ids) for t in self.sym_value_tables] if self.sym_value_tables is not None else None  # v7.1
        if self.engrams is not None:  # v7.1 Engram n-grams read the canonical ids (raw ids without lex)
            cid = self.lex.canon_id[ids] if self.lex is not None else ids
            eng_drop = drop[:2] if drop is not None else None
        route_state = None
        if c.use_doc_routing:  # v8: rms-normalised causal document state for every MoE router
            route_state = rms_norm(self.doc_state_raw(ids) if doc_state is None else doc_state)
        res_blocks = [h] if c.use_attn_res else None   # v5: [h0, delta_0, ..., delta_{l-1}]
        skip_ids, backout = c.final_skip_layer_ids, c.final_backout_layer_id  # v7 final skips
        keep_ids, kept = set(skip_ids) | ({backout} if backout is not None else set()), {}
        for l, block in enumerate(self.layers):
            if res_blocks is not None and l >= 1:
                h = attn_res_mix(res_blocks, self.attn_res_q[l], c.rms_norm_eps)
            h_in = h
            if l >= 1 and u is not None:
                g = torch.sigmoid(self.ple_gate[l - 1](rms_norm(h)) - 2.0)
                h = h + self.ple_up[l - 1](u.to(g.dtype) * g)
            if c.use_lex_mid_inject and l == c.lex_mid_layer_idx:  # v8 (#212 order: after the PLE injection)
                h = h + self.lex_mid_injection(h, lex_parts, drop).to(h.dtype)
            if c.use_unet_skips:
                if l >= L - L // 2:
                    h = h + self.unet_skip[L - 1 - l].to(h.dtype) * enc[L - 1 - l]
                h = h + self.x0_mix[l].to(h.dtype) * x0
            if c.use_rosa_mid and l == L // 2:  # hidden state at j* + 1 <= t (same document)
                v = rms_norm(h.gather(1, mid_src.unsqueeze(-1).expand(-1, -1, h.shape[-1])))
                v = torch.where(mid_has.unsqueeze(-1), v, 0.0)
                g = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)))
                h = h + self.rosa_mid_scale.to(h.dtype) * g.to(h.dtype) * v
            if self.mid_lex is not None and l == c.mid_lex_layer_idx:  # v6 context-gated n-gram readout
                h = h + self.mid_lex(h, lex_idx, drop[:2] if drop is not None else None).to(h.dtype)
            ve = ve_rows[block.attn.sym_v_table] if block.attn.sym_v_gate is not None else None
            h, shared_kv, v0, a = block(h, cos, sin, shared_kv, v0, attn_masks[block.attn.window], lag_valid, ids,
                                        router_w, drop[2:] if drop is not None else None, ve, route_state)
            if self.engrams is not None and l in self.engram_site_of:  # v7.1 Engram after layer l
                h = self.engrams[self.engram_site_of[l]](h, ids, cid, lag_valid, c.eos_token_id, eng_drop)
            if l in keep_ids:
                kept[l] = h
            if res_blocks is not None:
                res_blocks.append(h - h_in)
            if a is not None:
                aux = a if aux is None else aux + a
            if c.use_unet_skips and l < L // 2:
                enc.append(h)
            if c.use_multilayer_pointer and l == L // 2 - 1:
                h_mid = rms_norm(h)
        if c.router_aux_mean and aux is not None:  # v8: mean over the MoE layers (#212 balance / L)
            aux = aux / L
        if res_blocks is not None:
            h = attn_res_mix(res_blocks, self.attn_res_q_out, c.rms_norm_eps)
        if self.engrams is not None and c.engram_post:  # v7.1 post-stack Engram site (#212 order: before the skips)
            h = self.engrams[-1](h, ids, cid, lag_valid, c.eos_token_id, eng_drop)
        if c.use_final_skips:  # v7: h += sum_i a_i rms(h_{l_i}) - b h_{backout}
            for i, l in enumerate(skip_ids):
                h = h + self.final_skip_scales[i].to(h.dtype) * rms_norm(kept[l])
            if backout is not None:
                h = h - self.final_backout_scale.to(h.dtype) * kept[backout]
        if self.delta is not None:  # v7 causal delta readout
            nxt = shift_right(ids.flip(-1), 1, value=c.eos_token_id).flip(-1)
            h = self.delta(h, ids, doc, rms_norm(self.embed_tokens(nxt)), c.eos_token_id)
        out = (self.norm(h), doc, aux) + ((h_mid,) if return_mid else ())
        return out + (lex_idx,) if return_lex_idx else out

    def lex_mid_injection(self, h: torch.Tensor, parts: list, drop) -> torch.Tensor:
        """v8 use_lex_mid_inject: lex_mid_proj(cat_k sigmoid(lex_mid_gate(rms h) - 2)_k * part_k) with the input
        lexical rows (no extra tables); lex_dropout (or the dynamic lexical rate) on the gated rows in training."""
        g = torch.sigmoid(self.lex_mid_gate(rms_norm(h)) - LEX_MID_GATE_OFFSET)
        gated = torch.cat([p * g[..., k:k + 1].to(p.dtype) for k, p in enumerate(parts)], dim=-1)
        lex_p = drop[0] if drop is not None else self.config.lex_dropout
        if self.training and dropout_active(lex_p):
            gated = apply_dropout(gated, lex_p)
        return self.lex_mid_proj(gated)

    def output_lex_residual(self, hn: torch.Tensor, lex_idx: list) -> torch.Tensor:
        """use_output_lex: out_lex_proj(cat_k sigmoid(out_lex_gate(hn))_k * rms(out_lex_tables[k](idx_k)) * valid_k)
        [B, T, r or d], from the lexical indices of the tables config.output_lex_ids (no extra hashing)."""
        parts = []
        for j, (tbl, k) in enumerate(zip(self.out_lex_tables, self.config.output_lex_ids)):
            idx, valid = lex_idx[k][:2]
            if self.config.output_lex_preset:  # v5: own sizes, the raw hashes (lex_idx[k][2]) modulo them
                idx = self.output_lex_own_index(lex_idx[k][2], valid, self.out_lex_sizes[j])
            row = LexicalMemory.lookup(tbl, idx)
            parts.append(rms_norm(row) * valid.unsqueeze(-1).to(row.dtype))
        drop = self.drop_rates()
        if self.training:  # v7 lex_whole_table_drop
            wt = drop[1] if drop is not None else self.config.lex_whole_table_drop
            if dropout_active(wt):
                parts = whole_table_dropout(parts, wt)
        g = torch.sigmoid(self.out_lex_gate(hn))
        gated = torch.cat([p * g[..., j:j + 1].to(p.dtype) for j, p in enumerate(parts)], dim=-1)
        lex_p = drop[0] if drop is not None else self.config.lex_dropout
        if self.training and dropout_active(lex_p):  # v5.5 lex_dropout
            gated = apply_dropout(gated, lex_p)
        return self.out_lex_proj(gated)

    @staticmethod
    def output_lex_own_index(acc: torch.Tensor, valid: torch.Tensor, size) -> torch.Tensor:
        """Index into one output-lex table of `size` rows (int) or H sub-tables (list): acc % size, 0 if invalid."""
        if isinstance(size, int):
            return torch.where(valid, acc % size, torch.zeros_like(acc))
        return torch.stack([torch.where(valid, acc[..., h] % q, torch.zeros_like(acc[..., h]))
                            for h, q in enumerate(size)], -1)

    def doc_trigger_state(self, ids: torch.Tensor, raw: torch.Tensor | None = None) -> torch.Tensor:
        """v7.1 doc trigger state [B, T, r]: sum over j < t of t's document whose token ids[j] does not occur earlier
        in the document of s[ids[j]] * U[ids[j]], divided by sqrt(1 + the number of such j). One bmm with the exact
        0 / 1 strict same-document mask, so other documents and positions >= t contribute exact zeros; lex_dropout
        (or the dynamic lexical rate) on the state in training. v8 raw: doc_trigger_raw(ids) if already computed."""
        state = self.doc_trigger_raw(ids) if raw is None else raw
        drop = self.drop_rates()
        lex_p = drop[0] if drop is not None else self.config.lex_dropout
        if self.training and dropout_active(lex_p):
            state = apply_dropout(state, lex_p)
        return state

    def doc_trigger_raw(self, ids: torch.Tensor) -> torch.Tensor:
        """The doc trigger state before dropout (see doc_trigger_state)."""
        c = self.config
        T = ids.shape[1]
        doc = doc_ids_from_input(ids, c.eos_token_id)
        pos = torch.arange(T, device=ids.device)
        strict = (pos[:, None] > pos[None, :])[None] & (doc[:, :, None] == doc[:, None, :])
        first = ~((ids[:, :, None] == ids[:, None, :]) & strict).any(-1)
        n_uniq = (strict & first[:, None, :]).sum(-1).float()
        u = self.doc_trig_u(ids)
        em = u * (first.to(u.dtype) * self.doc_trig_src_scale[ids].to(u.dtype)).unsqueeze(-1)
        return torch.bmm(strict.to(em.dtype), em) / (1.0 + n_uniq).sqrt().unsqueeze(-1).to(em.dtype)

    def doc_state_raw(self, ids: torch.Tensor) -> torch.Tensor:
        """v8 use_doc_routing document state [B, T, r] before the rms_norm: the doc trigger's (use_doc_trigger), else
        sum over j < t of t's document of doc_route_emb[ids[j]] (one bmm with the exact 0 / 1 strict same-document
        mask: a shift-right cumulative sum reset at <eos>)."""
        c = self.config
        if c.use_doc_trigger:
            return self.doc_trigger_raw(ids)
        T = ids.shape[1]
        doc = doc_ids_from_input(ids, c.eos_token_id)
        pos = torch.arange(T, device=ids.device)
        strict = (pos[:, None] > pos[None, :])[None] & (doc[:, :, None] == doc[:, None, :])
        e = self.doc_route_emb(ids)
        return torch.bmm(strict.to(e.dtype), e)

    def generator_logits_and_aux(self, hn: torch.Tensor, lex_idx: list | None = None, ids: torch.Tensor | None = None,
                                 doc_state: torch.Tensor | None = None, return_zsrc: bool = False):
        """(fp32 generator logits, head aux or None). use_output_lex needs lex_idx (hidden_and_aux(...,
        return_lex_idx=True)); use_bigram_logits and use_doc_trigger need the input ids.
        v8: doc_state = doc_trigger_raw(ids) if already computed; use_mos_morph returns the normalised log-probs of
        the 2-component mixture pi_1 softmax(l1) + pi_2 softmax(l2) (l1 = the base generator logits after the
        calibration); return_zsrc adds a third element, the logits the z-loss reads (l1 with MoS, else None)."""
        c = self.config
        x = self.lm_head_norm(self.lm_head_down(hn)) if c.lm_head_bottleneck_dim else hn
        if c.use_output_lex:
            assert lex_idx is not None, "use_output_lex: pass lex_idx from hidden_and_aux(..., return_lex_idx=True)"
            x = x + self.output_lex_residual(hn, lex_idx).to(x.dtype)
        trig = None
        if c.use_doc_trigger:  # v7.1: zero-init projection of the document trigger state
            assert ids is not None, "use_doc_trigger: pass the input ids"
            trig = self.doc_trig_out(self.doc_trigger_state(ids, doc_state))
            if c.use_doc_trig_gate:  # v8 learnable scalar gate (2 sigmoid(0) = 1 at init)
                trig = trig * (2.0 * torch.sigmoid(self.doc_trig_gate)).to(trig.dtype)
            if c.doc_trigger_mode == "bottleneck":
                x = x + trig.to(x.dtype)
        if self.lm_head is None:  # v6 lm_head_freq_split: exact softmax over cat(top ids, low-rank tail ids)
            tail = self.lm_head_tail_up(self.lm_head_tail_norm(self.lm_head_tail_down(x)))
            logits = torch.cat([self.lm_head_top(x), tail], dim=-1).float()
        elif c.use_morph_to_head:  # v8: lm_head weight + morph_to_head(morph mean rows) [V, r or d]
            logits = F.linear(x, self.lm_head.weight + self.morph_to_head(self.morph_pooled())).float()
        else:
            logits = self.lm_head(x).float()
        if trig is not None and c.doc_trigger_mode == "direct_vocab":
            logits = logits + trig.float()
        if c.use_bigram_logits:  # row ids[t] of the V x V table: position-local, so causal
            assert ids is not None, "use_bigram_logits: pass the input ids"
            g_bi = 2.0 * torch.sigmoid(self.bigram_gate(hn).float())
            logits = logits + g_bi * self.bigram_logits(ids).float()
        aux = None
        if self.lm_head_moe is not None:
            delta, aux = self.lm_head_moe(hn)
            logits = logits + delta
        if c.use_logit_calib:
            if c.logit_calib_mode == "logsigmoid":  # v8 (#212): l + logsigmoid(a l + b)
                logits = logits + F.logsigmoid(self.calib_a.float() * logits + self.calib_b.float())
            else:
                logits = logits * self.logit_scale.float()
        zsrc = None
        if c.use_mos_morph:  # v8 MoS-Morph head (#212)
            zsrc = logits
            w2 = self.mos_b.weight + self.morph_pooled() if c.use_morph_embed else self.mos_b.weight
            l2 = F.linear(self.mos_a(hn), w2).float()
            lpi = F.log_softmax(self.mos_gate(hn).float(), dim=-1)
            logits = torch.logaddexp(lpi[..., :1] + F.log_softmax(logits, dim=-1),
                                     lpi[..., 1:] + F.log_softmax(l2, dim=-1))
        return (logits, aux, zsrc) if return_zsrc else (logits, aux)

    def generator_logits(self, hn: torch.Tensor, lex_idx: list | None = None,
                         ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.generator_logits_and_aux(hn, lex_idx, ids)[0]

    def mixture_pieces(self, ids, attn_masks=None, router_w=None, return_zsrc: bool = False):
        """(pieces or None, generator logits, aux); v8 return_zsrc adds the z-loss logits (None without MoS)."""
        c = self.config
        # v8: the doc trigger state is computed once when doc routing reuses it
        doc_state = self.doc_trigger_raw(ids) if c.use_doc_routing and c.use_doc_trigger else None
        res = self.hidden_and_aux(ids, attn_masks, return_mid=True, return_lex_idx=c.use_output_lex,
                                  router_w=router_w, doc_state=doc_state)
        hn, doc, aux, h_mid = res[:4]
        gen, head_aux, zsrc = self.generator_logits_and_aux(hn, res[4] if c.use_output_lex else None, ids,
                                                            doc_state, return_zsrc=True)
        if head_aux is not None:
            aux = head_aux if aux is None else aux + head_aux
        extra = (zsrc,) if return_zsrc else ()
        if self.mixture is None:
            return (None, gen, aux) + extra
        canon = self.lex.canon_id[ids] if self.mixture.canon_suffix else None
        return (self.mixture(hn, ids, doc, gen, canon, h_mid), gen, aux) + extra

    def forward(self, input_ids: torch.Tensor, attention_mask=None, labels: torch.Tensor | None = None,
                return_aux: bool = False, attn_masks: dict | None = None, **kwargs):
        """HF causal-LM forward. `labels` follow the HF convention (shifted inside, -100 ignored).
        attention_mask is accepted for API compatibility only: the model is strictly causal, so right padding
        cannot change earlier positions, and documents are separated by `<eos>`."""
        pieces, gen, aux = self.mixture_pieces(input_ids, attn_masks)
        logits = gen if pieces is None else OutputMixture.log_probs(pieces, input_ids)
        loss = None
        if labels is not None:
            flat, tgt = logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            loss = F.nll_loss(flat, tgt) if pieces is not None else F.cross_entropy(flat, tgt)
        out = GolfoUltraOutput(loss=loss, logits=logits)
        if return_aux:
            out.aux_loss = aux
            out.mix_weights = self.mix_summary(pieces) if pieces is not None else None
        return out

    @staticmethod
    def mix_masses(pieces: MixturePieces) -> tuple:
        """Per-position (w_gen, w_ptr, w_suf) [B, T]: convex mixture weights (w_gen incl. the pointer null mass, copy
        mass, suffix mass), or for v6 log_linear (1, sum of copy-head + cache gates, sum of suffix + induction
        gates): the generator always enters the fused logits with weight 1."""
        if pieces.fused_logits is not None:
            return pieces.w_gen, pieces.ptr_mass, pieces.suf_mass
        return pieces.w_gen, pieces.copy_w.sum(-1), pieces.suf_w.sum(-1)

    @staticmethod
    def mix_summary(pieces: MixturePieces) -> torch.Tensor:
        """Mean over positions of [w_gen (incl. null mass), w_ptr (copy mass), w_suf] (mix_masses)."""
        w_gen, w_ptr, w_suf = GolfoUltraForCausalLM.mix_masses(pieces)
        return torch.stack([w_gen.mean(), w_ptr.mean(), w_suf.mean()]).detach()

    def training_terms(self, input_ids, targets, token_weights=None, attn_masks=None, router_weights=None) -> dict:
        """Summed NLL of `targets` (aligned with input_ids, -100 ignored) for the trainer.

        With the mixture the NLL uses OutputMixture.target_log_probs (same math as log_probs, without the
        [B, T, V] scatter); without it, cross-entropy on the generator logits.
        Returns nll_sum (weighted if token_weights), nll_raw (unweighted, detached), count, aux, mix_sum, and (v5.5,
        only with induction heads or the document cache) mix_sum_ext = [induction mass, cache mass] summed over valid
        targets (parts of the mix_sum suffix and copy masses).
        v4 z_loss_coef > 0 (training only): aux += coef * mean over valid targets of logsumexp(gen logits)^2.
        v6 enable_gen_anchor (training only, with the mixture): nll_sum uses (1 - lam) * NLL_mix + lam * NLL_gen per
        target (lam = the gen_anchor_lam buffer); nll_raw stays the mixture NLL and "anchored" is set.
        v7: router_weights [B, T] MoE balance weights (enable_router_weights); enable_z_loss_scale multiplies the
        z-loss by the z_loss_scale buffer.
        """
        pieces, gen, aux, zsrc = self.mixture_pieces(input_ids, attn_masks, router_weights, return_zsrc=True)
        valid = targets != -100
        anchored = False
        if pieces is None:
            nll = F.cross_entropy(gen.reshape(-1, gen.shape[-1]), targets.reshape(-1), ignore_index=-100,
                                  reduction="none").view_as(targets)
            mix_sum = None
        else:
            nll = -OutputMixture.target_log_probs(pieces, input_ids, targets)
            vf = valid.float()
            if pieces.fused_logits is None:
                mix_sum = torch.stack([(pieces.w_gen * vf).sum(), (pieces.copy_w.sum(-1) * vf).sum(),
                                       (pieces.suf_w.sum(-1) * vf).sum()]).detach()
            else:
                mix_sum = torch.stack([(w * vf).sum() for w in self.mix_masses(pieces)]).detach()
            anchored = self.gen_anchor_on and self.training
            if pieces.ind_w is not None or pieces.cache_w is not None:
                zero = vf.new_zeros(())
                mix_ext = torch.stack([(pieces.ind_w * vf).sum() if pieces.ind_w is not None else zero,
                                       (pieces.cache_w * vf).sum() if pieces.cache_w is not None else zero])
        if self.config.z_loss_coef > 0 and self.training:
            vf = valid.float()
            lse = (gen if zsrc is None else zsrc).logsumexp(-1)  # v8 MoS: the base logits l1 (#212)
            z = self.config.z_loss_coef * (lse.square() * vf).sum() / vf.sum().clamp_min(1.0)
            if self.z_loss_scaled:  # v7 z_loss_cooldown_half
                z = z * self.z_loss_scale
            aux = z if aux is None else aux + z
        nll = nll * valid
        raw = nll.sum()
        if anchored:  # v6: gradient of the blended NLL, the logged NLL stays the mixture's
            nll_gen = F.cross_entropy(gen.reshape(-1, gen.shape[-1]), targets.reshape(-1), ignore_index=-100,
                                      reduction="none").view_as(targets)
            nll = (1.0 - self.gen_anchor_lam) * nll + self.gen_anchor_lam * nll_gen * valid
            weighted = nll.sum() if token_weights is None else (nll * token_weights).sum()
        else:
            weighted = raw if token_weights is None else (nll * token_weights).sum()
        out = {"nll_sum": weighted, "nll_raw": raw.detach(), "count": valid.sum(), "aux": aux, "mix_sum": mix_sum}
        if anchored:
            out["anchored"] = True
        if pieces is not None and (pieces.ind_w is not None or pieces.cache_w is not None):
            out["mix_sum_ext"] = mix_ext.detach()
        return out

    # ------------------------------------------------------------------ expert balancing
    @torch.no_grad()
    def update_expert_biases(self, speed: float | None = None) -> dict:
        """Aux-loss-free balancing: expert_bias += speed * sign(mean_load - load), from the loads accumulated by
        training forwards since the last call (all-reduced across ranks). Returns routing health measured before
        the update. speed=0 only measures (frozen bias)."""
        moes = self.moe_layers()
        speed = self.config.bias_update_speed if speed is None else speed
        loads = self.all_reduced_loads(moes)
        means = [ld.sum() / ld.numel() for ld in loads]  # v6: per layer (the layers may have different E)
        floor = self.config.router_starved_floor
        if speed and floor > 0:  # v8: lift only starved experts, decay positive biases of busy ones (never below 0)
            for m, ld, mean in zip(moes, loads, means):
                ratio = ld / mean.clamp_min(1e-9)
                b = m.expert_bias
                busy = (b > 0) & (ratio > 1.0)
                b.copy_(torch.where(busy, (b - STARVED_DECAY * speed).clamp_min(0.0), b))
                b.add_(speed * (ratio < floor).to(b.dtype))
        elif speed:
            for m, ld, mean in zip(moes, loads, means):
                m.expert_bias.add_(speed * torch.sign(mean - ld))
                if self.config.center_router_bias:
                    m.expert_bias.sub_(m.expert_bias.mean())
        for m in moes:
            m.expert_load.zero_()
        w_mom = None
        if self.router_weighted:  # v7: the bias followed the weighted loads; health stats from the counts
            w_mom = max((ld.max() / mean.clamp_min(1e-9)).item() for ld, mean in zip(loads, means))
            loads = self.all_reduced_loads(moes, "expert_load_unw")
            means = [ld.sum() / ld.numel() for ld in loads]
            for m in moes:
                m.expert_load_unw.zero_()
        mom = torch.stack([ld.max() / mean.clamp_min(1e-9) for ld, mean in zip(loads, means)])
        stats = {
            "moe/max_over_mean": mom.max().item(),
            "moe/max_over_mean_avg": mom.mean().item(),
            "moe/min_over_mean": min((ld.min() / mean.clamp_min(1e-9)).item() for ld, mean in zip(loads, means)),
            "moe/dead_experts": int(sum((ld == 0).sum().item() for ld in loads)),
            "moe/bias_absmax": max(m.expert_bias.abs().max().item() for m in moes),
            "moe/bias_spread": max((m.expert_bias.max() - m.expert_bias.min()).item() for m in moes),
            "moe/router_w_norm_max": max(m.router_row_norms().max().item() for m in moes),
            "moe/max_over_mean_per_layer": [round(v, 4) for v in mom.tolist()],
        }
        if w_mom is not None:
            stats["moe/w_max_over_mean"] = w_mom
        dyn = [m for m in moes if m.dynamic_k]
        if dyn:
            stats.update(self._update_router_thresholds(dyn, speed))
        if self.lm_head_moe is not None:
            stats.update(self._update_head_bias(speed))
        return stats

    @staticmethod
    def all_reduced_loads(moes, attr: str = "expert_load") -> list:
        """Per-layer expert_load copies [E_l] (v7: or another per-expert buffer, e.g. expert_load_unw), all-reduced
        over ranks (one collective over their concatenation)."""
        loads = torch.cat([getattr(m, attr) for m in moes])
        if torch.distributed.is_available() and torch.distributed.is_initialized() and \
                torch.distributed.get_world_size() > 1:
            torch.distributed.all_reduce(loads)
        return list(loads.split([m.n_experts for m in moes]))

    def _update_router_thresholds(self, moes, speed: float) -> dict:
        """use_dynamic_k: router_threshold += pid_speed * (mean k - target k) per layer (only while speed > 0),
        clamped to DYNAMIC_K_THRESHOLD_RANGE, from the kept slots counted since the last call (all-reduced)."""
        acc = torch.stack([torch.stack([m.actual_k_sum, m.actual_k_tokens]) for m in moes])
        if torch.distributed.is_available() and torch.distributed.is_initialized() and \
                torch.distributed.get_world_size() > 1:
            torch.distributed.all_reduce(acc)
        mean_k = acc[:, 0] / acc[:, 1].clamp_min(1.0)
        if speed:
            for m, mk, n in zip(moes, mean_k, acc[:, 1]):
                if n > 0:
                    m.router_threshold.add_(m.pid_speed * (mk - m.top_k)).clamp_(*DYNAMIC_K_THRESHOLD_RANGE)
        for m in moes:
            m.actual_k_sum.zero_()
            m.actual_k_tokens.zero_()
        tokens = acc[:, 1].sum().clamp_min(1.0)
        return {
            "moe/actual_k_mean": (acc[:, 0].sum() / tokens).item(),
            "moe/actual_k_per_layer": [round(v, 3) for v in mean_k.tolist()],
            "moe/router_threshold_mean": torch.stack([m.router_threshold for m in moes]).mean().item(),
        }

    def _update_head_bias(self, speed: float) -> dict:
        """The same aux-loss-free update for the routed head's head_expert_bias; returns its health stats."""
        hm = self.lm_head_moe
        load = hm.head_expert_load.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized() and \
                torch.distributed.get_world_size() > 1:
            torch.distributed.all_reduce(load)
        mean = load.sum() / load.numel()
        if speed:
            hm.head_expert_bias.add_(speed * torch.sign(mean - load))
            if self.config.center_router_bias:
                hm.head_expert_bias.sub_(hm.head_expert_bias.mean())
        hm.head_expert_load.zero_()
        return {
            "moe/head_max_over_mean": (load.max() / mean.clamp_min(1e-9)).item(),
            "moe/head_min_over_mean": (load.min() / mean.clamp_min(1e-9)).item(),
            "moe/head_dead_experts": int((load == 0).sum().item()),
            "moe/head_bias_absmax": hm.head_expert_bias.abs().max().item(),
            "moe/head_router_w_norm_max": hm.head_router.weight.float().norm(dim=1).max().item(),
        }

    def set_aux_enabled(self, enabled: bool):
        """Switch the training-only aux losses (Switch + router-logit L2) on or off (bias-freeze phase)."""
        for m in self.routed_modules():
            m.aux_loss_coef = self.config.aux_loss_coef if enabled else 0.0
            m.router_logit_l2_coef = self.config.router_logit_l2_coef if enabled else 0.0


GolfoUltraConfig.register_for_auto_class()
GolfoUltraForCausalLM.register_for_auto_class("AutoModelForCausalLM")
