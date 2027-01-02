"""Self-contained Hugging Face causal LM for the Generacion del 27 Minigolfo contenders.

Wave 1 presets:
- lorca    : 16L x d=640 dense, GQA 10/5, 1-knot Spline-KAN, 6-branch adaptive output
             (1.0235 BPB pure / 1.0203 BPB smooth-ramp -> #1 at max_length=1000).
- cernuda  : Dense 16L x d=640 (f=2624) for Grouped SOAP.
- salinas  : Hybrid dense/MoE-4 for Grouped SOAP.

Wave 2 presets (combining Lorca + PR #97 fine-grained MoE + PR #100 2-head copy, multi-knot KAN, ROSA):
- alberti    : 500M tokens strict. 16L x d=640, GQA 10/5, 8 dense (f=2432) + 8 MoE layers
               (shared=1280 + 8x640 top-2, aux-loss-free), 5-knot C1 quadratic Spline-KAN,
               Layer-0 causal trigram ROSA reader, 2-head neural pointer (learned per-head
               temp + 32 distance buckets + causal freq + null-key) + 7-branch adaptive output,
               NorMuon V4 (NS=5 dense, NS=3 experts). ~136M tot / ~96.5M act.
- aleixandre : Chinchilla MoE (~880-900M tokens, shards 0+1 strict prefix, Issue #17).
               14L x d=512, GQA 8/2, 14 MoE layers (shared=512 + 32x512 top-2, aux-loss-free),
               full Wave-2 arsenal (5-knot Spline-KAN, ROSA, Canon-A/C, ValRes, U-Net, XSA,
               dual coprime bigrams, 2-head pointer + 7-branch adaptive output), NorMuon V4
               (B=64, NS=3 experts). ~269M tot / ~52.7M act, strict FLOPs+NS <= 2.95e17.

Strictly causal, zero persistent cross-call state, self-contained for lm-eval 0.4.13
(prefix_token_id=1, max_position_embeddings=1000, trust_remote_code=True).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class Gen27Config(PretrainedConfig):
    model_type = "gen27_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 16,
        intermediate_size: int = 2560,
        moe_intermediate_size: int = 0,  # if >0, used as total active FFN width on MoE layers
        attn_dim: int = 0,               # if >0, decoupled internal attention Q dim (e.g. 256 when d=320)
        head_dim: int = 64,
        num_kv_heads: int = 5,
        head_bottleneck_dim: int = 0,    # if >0, asymmetric LM head d -> r -> V (saves 6ND AND ext FLOPs!)
        # Attention & residual connections
        xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_skips: bool = True,
        unet_per_channel: bool = False,
        intra_doc_mask: bool = True,
        canon_conv: bool = True,
        canon_kernel: int = 4,
        # FFN activation: "splinekan" (1-knot) | "splinekan5" (5-knot) | "splinekan7" (7-knot) | "xielu" | "relu2"
        ffn_act: str = "splinekan",
        # Lexical input memory
        lag2: bool = True,
        dual_bigrams: bool = True,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        pair_dim: int = 64,
        lex_v4_tables: int = 0,       # 0 = off; 6 = Wave 4; 8 = Wave 5; 10 = Wave 6 (+canon-5g + suf4-2g)
        lex_v4_buckets: int = 131072,
        lex_v4_dim: int = 96,
        lex_v4_mid_inject: bool = False,  # Re-gate fetched lex_v4 vectors at layer L//2 (0 extra lookups)
        resid_drop: float = 0.0,      # dropout residual en entrenamiento (0 = off)
        lex_drop: float = 0.0,        # dropout por tabla léxica en entrenamiento (0 = off)
        lex_double_hash: bool = False,  # 2a consulta por tabla léxica (módulo primo coprimo), filas sumadas
        lex_ple_rank: int = 0,        # if >0, low-rank PLE injected in ALL layers 1..L-1 (Engram-style)
        rosa_layer0: bool = False,    # Causal ROSA reader at layer 0 (0 matmul FLOPs)
        rosa_max_order: int = 3,
        rosa_mid_canon: bool = False, # 2nd-depth canonical+raw ROSA at L//2 injecting contextual h_{j+1}
        # Output pointer & suffix branches
        pointer: int = 64,
        pointer_heads: int = 1,       # 1, 2, or 4 heads (total dim = pointer)
        pointer_multilayer: bool = False,  # 2 final + 1 mid-layer + 1 cross final-Q x mid-K (same T^2 cost!)
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_dist_buckets: int = 32,
        pointer_freq_bias: bool = True,
        adaptive_suffix_branches: bool = True,
        adaptive_output_v4: bool = False,  # Per-head 1..3g ptr lex bonus + 5th 5-6g+1skip branch + match stats
        suffix_discount_v5: bool = False,  # Exact learned-discount + continuation diversity U_k/C_k & entropy H_k
        suffix_recency_decay: float = 0.0,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Fine-grained MoE
        moe_layers: tuple[int, ...] = (),
        moe_experts: int = 4,
        moe_topk: int = 1,
        moe_shared: bool = True,
        moe_shared_gate: bool = False,  # Learned 2*sigmoid gate on shared expert
        moe_shared_dim: int = 0,    # explicit shared FFN width (0 -> auto)
        moe_expert_dim: int = 0,    # explicit per-expert FFN width (0 -> auto)
        moe_shared_spline: bool = False,  # share 1 spline coeff table across experts per layer (enables fused grouped_mm!)
        moe_bias_balance: bool = True,
        moe_aux_with_bias: bool = False,
        moe_aux_weight: float = 0.001,
        # Engram (PR #124 port): per-depth hashed n-gram memory with context gating + causal conv
        engram_layers: tuple[int, ...] = (),
        engram_dim: int = 24,
        engram_buckets_2g: int = 65521,
        engram_buckets_3g: int = 131071,
        engram_buckets_4g: int = 131063,
        engram_buckets_skip: int = 65519,
        engram_raw_2g: int = 65521,
        engram_raw_3g: int = 131059,
        engram_conv_kernel: int = 4,
        moe_weighted_balance: bool = False,  # Wave 6: weight MoE router load balancing by metric lang weights from step 0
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
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        self.head_bottleneck_dim = head_bottleneck_dim
        eff_attn_d = attn_dim if attn_dim > 0 else hidden_size
        self.num_attention_heads = eff_attn_d // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.xsa = xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_skips = unet_skips
        self.unet_per_channel = unet_per_channel
        self.intra_doc_mask = intra_doc_mask
        self.canon_conv = canon_conv
        self.canon_kernel = canon_kernel
        self.ffn_act = ffn_act
        self.lag2 = lag2
        self.dual_bigrams = dual_bigrams
        self.dual_pair_p1 = dual_pair_p1
        self.dual_pair_p2 = dual_pair_p2
        self.pair_dim = pair_dim
        self.lex_v4_tables = lex_v4_tables
        self.engram_layers = tuple(engram_layers)
        self.engram_dim = engram_dim
        self.engram_buckets_2g = engram_buckets_2g
        self.engram_buckets_3g = engram_buckets_3g
        self.engram_buckets_4g = engram_buckets_4g
        self.engram_buckets_skip = engram_buckets_skip
        self.engram_raw_2g = engram_raw_2g
        self.engram_raw_3g = engram_raw_3g
        self.engram_conv_kernel = engram_conv_kernel
        self.lex_v4_buckets = lex_v4_buckets
        self.lex_v4_dim = lex_v4_dim
        self.lex_v4_mid_inject = lex_v4_mid_inject
        self.lex_ple_rank = lex_ple_rank
        self.lex_drop = lex_drop
        self.lex_double_hash = lex_double_hash
        self.resid_drop = resid_drop
        self.rosa_layer0 = rosa_layer0
        self.rosa_max_order = rosa_max_order
        self.rosa_mid_canon = rosa_mid_canon
        self.pointer = pointer
        self.pointer_heads = pointer_heads
        self.pointer_multilayer = pointer_multilayer
        self.pointer_scale = pointer_scale
        self.pointer_null_key = pointer_null_key
        self.pointer_dist_buckets = pointer_dist_buckets
        self.pointer_freq_bias = pointer_freq_bias
        self.adaptive_suffix_branches = adaptive_suffix_branches
        self.adaptive_output_v4 = adaptive_output_v4
        self.suffix_discount_v5 = suffix_discount_v5
        self.suffix_recency_decay = suffix_recency_decay
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.moe_layers = tuple(int(x) for x in moe_layers)
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_shared = moe_shared
        self.moe_shared_gate = moe_shared_gate
        self.moe_shared_dim = moe_shared_dim
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_spline = moe_shared_spline
        self.moe_bias_balance = moe_bias_balance
        self.moe_aux_with_bias = moe_aux_with_bias
        self.moe_aux_weight = moe_aux_weight
        self.moe_weighted_balance = moe_weighted_balance
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def causal_doc_dwconv(x: torch.Tensor, weight: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D conv strictly within a document (<eos> reset). From PR #124."""
    seq_len = x.size(1)
    w = weight.to(x.dtype)
    out = x * w[0]
    for s in range(1, min(weight.shape[0], seq_len)):
        x_shift = F.pad(x[:, :-s, :], (0, 0, s, 0))
        same = F.pad((doc_id[:, s:] == doc_id[:, :-s]), (s, 0), value=False).unsqueeze(-1)
        out = out + x_shift * same.to(x.dtype) * w[s]
    return out


class EngramG27(nn.Module):
    """Engram from PR #124 (EngramV8Module): canonical 2g/3g/4g/skip-2g (2 hashes each) + raw 2g/3g,
    key-vs-state scalar gate, causal intra-doc conv. Tables are sparse lookups (1 row/token)."""

    def __init__(self, c) -> None:
        super().__init__()
        self.d = c.hidden_size
        self.eos_id = c.eos_token_id
        e = c.engram_dim
        self.b2, self.b3, self.b4, self.bs = c.engram_buckets_2g, c.engram_buckets_3g, c.engram_buckets_4g, c.engram_buckets_skip
        self.br2, self.br3 = c.engram_raw_2g, c.engram_raw_3g
        self.t2_a = nn.Embedding(self.b2, e)
        self.t2_b = nn.Embedding(self.b2, e)
        self.t3_a = nn.Embedding(self.b3, e)
        self.t3_b = nn.Embedding(self.b3, e)
        self.ts_a = nn.Embedding(self.bs, e)
        self.ts_b = nn.Embedding(self.bs, e)
        self.t4_a = nn.Embedding(self.b4, e)
        self.t4_b = nn.Embedding(self.b4, e)
        self.tr2 = nn.Embedding(self.br2, e)
        self.tr3 = nn.Embedding(self.br3, e)
        cat_dim = 10 * e
        self.w_k = nn.Linear(cat_dim, self.d, bias=False)
        self.w_v = nn.Linear(cat_dim, self.d, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(-1.5))
        self.dw_weight = nn.Parameter(torch.zeros(c.engram_conv_kernel, self.d))

    def tables(self):
        return [self.t2_a, self.t2_b, self.t3_a, self.t3_b, self.ts_a, self.ts_b, self.t4_a, self.t4_b, self.tr2, self.tr3]

    def forward(self, h, canon_ids, raw_ids, doc_id):
        eos = self.eos_id
        not_eos = raw_ids.ne(eos)
        same1 = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False)
        same2 = F.pad(doc_id[:, 2:] == doc_id[:, :-2], (2, 0), value=False)
        same3 = F.pad(doc_id[:, 3:] == doc_id[:, :-3], (3, 0), value=False)
        c0 = canon_ids.to(torch.int64)
        c1 = F.pad(c0[:, :-1], (1, 0), value=eos)
        c2 = F.pad(c0[:, :-2], (2, 0), value=eos)
        c3 = F.pad(c0[:, :-3], (3, 0), value=eos)
        v1 = not_eos & same1 & F.pad(not_eos[:, :-1], (1, 0), value=False)
        v2 = v1 & same2 & F.pad(not_eos[:, :-2], (2, 0), value=False)
        v3 = v2 & same3 & F.pad(not_eos[:, :-3], (3, 0), value=False)
        h2a = ((c1 * 1_000_003) ^ (c0 * 92_821 + 17)) % self.b2
        h2b = ((c1 * 2_654_435_761) ^ (c0 * 64_513 + 31337)) % self.b2
        h3a = ((c2 * 1_000_033) ^ (c1 * 193_496_63) ^ (c0 * 83_492_791)) % self.b3
        h3b = ((c2 * 3_245_284_3) ^ (c1 * 499_796_87) ^ (c0 * 15_485_863)) % self.b3
        hsa = ((c2 * 738_560_93) ^ (c0 * 19_349_663 + 997)) % self.bs
        hsb = ((c2 * 83_492_791) ^ (c0 * 1_299_709 + 4219)) % self.bs
        h4a = ((c3 * 49_979_687) ^ (c2 * 15_485_863) ^ (c1 * 1_299_709) ^ (c0 * 92_821 + 53)) % self.b4
        h4b = ((c3 * 83_492_791) ^ (c2 * 32_452_843) ^ (c1 * 64_513) ^ (c0 * 1_000_003 + 7919)) % self.b4
        r0 = raw_ids.to(torch.int64)
        r1 = F.pad(r0[:, :-1], (1, 0), value=eos)
        r2 = F.pad(r0[:, :-2], (2, 0), value=eos)
        hr2 = ((r1 * 2_654_435_761) ^ (r0 * 1_000_003 + 131)) % self.br2
        hr3 = ((r2 * 73_856_093) ^ (r1 * 19_349_663) ^ (r0 * 83_492_791 + 97)) % self.br3
        dt = h.dtype
        m1 = v1.unsqueeze(-1).to(dt)
        m2 = v2.unsqueeze(-1).to(dt)
        m3 = v3.unsqueeze(-1).to(dt)
        feats = [
            self.t2_a(h2a).to(dt) * m1, self.t2_b(h2b).to(dt) * m1,
            self.t3_a(h3a).to(dt) * m2, self.t3_b(h3b).to(dt) * m2,
            self.ts_a(hsa).to(dt) * m2, self.ts_b(hsb).to(dt) * m2,
            self.t4_a(h4a).to(dt) * m3, self.t4_b(h4b).to(dt) * m3,
            self.tr2(hr2).to(dt) * m1, self.tr3(hr3).to(dt) * m2,
        ]
        e_cat = rms_norm(torch.cat(feats, dim=-1))
        k_t = self.w_k(e_cat)
        v_t = self.w_v(e_cat)
        dot = (rms_norm(h).float() * rms_norm(k_t).float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        alpha = torch.sigmoid(dot + self.gate_bias.float()).to(dt)
        gv = alpha * v_t
        gv = gv + F.silu(causal_doc_dwconv(gv, self.dw_weight, doc_id))
        return h + gv * m1


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_spline_kan(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """C1 quadratic spline per channel:
    - 3 coeffs (1-knot at 0): z * (a + b*relu(z) + c*relu(-z))
    - 7 coeffs (5-knot at 0, +-1.0, +-2.5)
    - 9 coeffs (7-knot at 0, +-0.75, +-1.75, +-3.0)
    Exact ReLU^2 at init ([0, 1, 0, ...]), exact C1 continuity everywhere.
    """
    z = x.float()
    n_c = coeff.size(0)
    if n_c == 3:
        a, b, c = coeff.float().unbind(dim=0)
        return (z * (a + b * z.relu() + c * (-z).relu())).to(x.dtype)
    if n_c == 7:
        a, b, c, d1, d2, e1, e2 = coeff.float().unbind(dim=0)
        zp = z.relu()
        zn = (-z).relu()
        out = a * z + b * zp.square() - c * zn.square()
        out = out + d1 * (z - 1.0).relu().square() + d2 * (z - 2.5).relu().square()
        out = out - e1 * (-z - 1.0).relu().square() - e2 * (-z - 2.5).relu().square()
        return out.to(x.dtype)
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


def _init_spline_param(h: int, act: str) -> nn.Parameter:
    n_c = 9 if act == "splinekan7" else (7 if act == "splinekan5" else 3)
    init = torch.zeros((n_c, h), dtype=torch.float32)
    init[1] = 1.0  # Exact ReLU^2 at step 0
    return nn.Parameter(init)


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=4, identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 4):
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


class XIELU(nn.Module):
    def __init__(self, alpha_p_init: float = 0.8, alpha_n_init: float = 0.8, beta: float = 0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p_init))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n_init))))
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.alpha_p).to(x.dtype)
        an = F.softplus(self.alpha_n).to(x.dtype)
        pos = ap * x * x + self.beta * x
        neg = an * torch.expm1(x.clamp(min=-10.0, max=0.0)) - an * x + self.beta * x
        return torch.where(x > 0, pos, neg)


class DenseFFN(nn.Module):
    def __init__(self, d: int, h: int, act: str = "splinekan"):
        super().__init__()
        self.act_name = act
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        if act in ("splinekan", "splinekan5", "splinekan7"):
            self.spline_coeff = _init_spline_param(h, act)
            self.xielu = None
        elif act == "xielu":
            self.spline_coeff = None
            self.xielu = XIELU()
        else:
            self.spline_coeff = None
            self.xielu = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.up(z)
        if self.spline_coeff is not None:
            h = apply_spline_kan(h, self.spline_coeff)
        elif self.xielu is not None:
            h = self.xielu(h)
        else:
            h = F.relu(h).square()
        return self.down(h)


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
    expand: nn.ModuleList,
    reduce: nn.ModuleList,
    expert_splines: nn.ParameterList | None,
    shared_spline: nn.Parameter | None = None,
) -> torch.Tensor:
    chunks = sorted_x.split(load.tolist())
    outs = []
    for ei, (t_c, up_m, dn_m) in enumerate(zip(chunks, expand, reduce)):
        if t_c.numel() == 0:
            outs.append(t_c.new_empty((0, d)))
        else:
            h_mid = up_m(t_c)
            if expert_splines is not None:
                h_mid = apply_spline_kan(h_mid, expert_splines[ei])
            elif shared_spline is not None:
                h_mid = apply_spline_kan(h_mid, shared_spline)
            else:
                h_mid = F.relu(h_mid).square()
            outs.append(dn_m(h_mid))
    return torch.cat(outs, dim=0)


# Only the CPU/FP32 dynamic Python-split fallback disables compile; CUDA grouped_mm compiles end-to-end!
if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _moe_dispatch_fallback = torch.compiler.disable(_moe_dispatch_fallback)


class Gen27Block(nn.Module):
    def __init__(self, c: Gen27Config, layer_idx: int):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.d = d
        self.attn_dim = c.attn_dim if c.attn_dim > 0 else d
        self.head_dim = c.head_dim
        self.heads = self.attn_dim // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0

        self.xsa = c.xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self._resid_drop = float(getattr(c, "resid_drop", 0.0))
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
        self.moe_topk = c.moe_topk
        self.moe_experts = c.moe_experts
        self.moe_shared = c.moe_shared
        self.moe_bias_balance = c.moe_bias_balance
        self.moe_aux_with_bias = c.moe_aux_with_bias
        self.moe_weighted_balance = c.moe_weighted_balance
        self.ffn_act = c.ffn_act

        if self.is_moe:
            if c.moe_expert_dim > 0:
                exp_h = c.moe_expert_dim
                sh_h = c.moe_shared_dim if c.moe_shared_dim > 0 else exp_h
            else:
                h_eff = c.moe_intermediate_size if c.moe_intermediate_size > 0 else h
                live = c.moe_topk + (1 if c.moe_shared else 0)
                assert h_eff % live == 0, f"moe width {h_eff} must be divisible by live={live}"
                exp_h = h_eff // live
                sh_h = exp_h
            self.router = nn.Linear(d, c.moe_experts, bias=False)
            if c.moe_bias_balance:
                self.register_buffer("router_bias", torch.zeros(c.moe_experts))
            self.expand = nn.ModuleList(nn.Linear(d, exp_h, bias=False) for _ in range(c.moe_experts))
            self.reduce = nn.ModuleList(nn.Linear(exp_h, d, bias=False) for _ in range(c.moe_experts))
            if c.ffn_act in ("splinekan", "splinekan5", "splinekan7"):
                if c.moe_shared_spline:
                    self.expert_splines = None
                    self.moe_spline_coeff = _init_spline_param(exp_h, c.ffn_act)
                else:
                    self.expert_splines = nn.ParameterList(
                        _init_spline_param(exp_h, c.ffn_act) for _ in range(c.moe_experts)
                    )
                    self.moe_spline_coeff = None
            else:
                self.expert_splines = None
                self.moe_spline_coeff = None
            self.shared_ffn = DenseFFN(d, sh_h, c.ffn_act) if c.moe_shared else None
            self.shared_gate = nn.Linear(d, 1, bias=False) if (c.moe_shared and c.moe_shared_gate) else None
            self.ffn = None
            self._last_load = None
        else:
            self.router = None
            self.shared_ffn = None
            self.shared_gate = None
            self.expert_splines = None
            self.moe_spline_coeff = None
            self.ffn = DenseFFN(d, h, c.ffn_act)
            self._last_load = None

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ):
        b, t, d = z.shape
        qkv = self.qkv(z)
        q, k, v = qkv.split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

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

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.xsa:
            u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _route_moe(self, z: torch.Tensor, tok_bal_w: torch.Tensor | None = None):
        x = z.flatten(0, 1)
        n_tok = x.size(0)
        scores = self.router(x).float()
        sel_scores = scores + self.router_bias if self.moe_bias_balance else scores
        k = self.moe_topk

        if k == 1:
            _, idx = sel_scores.max(-1)
            raw_val = scores.gather(-1, idx[:, None]).squeeze(-1)
            flat_idx = idx
            flat_x = x
            flat_w = (2.0 * raw_val.sigmoid()).to(x.dtype)
        else:
            _, top_idx = sel_scores.topk(k, dim=-1)
            raw_top = scores.gather(-1, top_idx)
            # Sigmoid normalized top-k gating (DeepSeek-V3 / GLM-4-MoE style)
            raw_sig = raw_top.sigmoid()
            top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            flat_x = x.repeat_interleave(k, dim=0)
            flat_w = top_w.reshape(-1)

        load = torch.bincount(flat_idx, minlength=self.moe_experts)
        order = flat_idx.argsort()
        sorted_x = flat_x[order]

        gmm = _grouped_mm_fn()
        use_grouped = (
            gmm is not None
            and sorted_x.is_cuda
            and self.expert_splines is None
            and (sorted_x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
        )
        if use_grouped:
            # Single fused BF16 CUDA grouped GEMM compiled end-to-end (zero Python loop, zero graph breaks!)
            offs = load.cumsum(0, dtype=torch.int32)
            sx = sorted_x.bfloat16()
            w_up = torch.stack([m.weight for m in self.expand], dim=0).bfloat16()  # [E, H, D]
            w_dn = torch.stack([m.weight for m in self.reduce], dim=0).bfloat16()  # [E, D, H]
            h_mid = gmm(sx, w_up.transpose(-1, -2), offs=offs)
            if self.moe_spline_coeff is not None:
                h_mid = apply_spline_kan(h_mid, self.moe_spline_coeff).bfloat16()
            else:
                h_mid = F.relu(h_mid).square().bfloat16()
            sorted_y = gmm(h_mid, w_dn.transpose(-1, -2), offs=offs).to(x.dtype)
        else:
            sorted_y = _moe_dispatch_fallback(
                sorted_x,
                load,
                self.d,
                self.expand,
                self.reduce,
                self.expert_splines,
                self.moe_spline_coeff,
            )

        unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
        weighted = unsorted * flat_w[:, None]
        out = weighted.view(n_tok, k, self.d).sum(dim=1) if k > 1 else weighted

        use_wbal = self.moe_weighted_balance and self.training and tok_bal_w is not None
        if use_wbal:
            w_tok = tok_bal_w.float()
            w_flat = w_tok.repeat_interleave(k) if k > 1 else w_tok
            bal_load = torch.bincount(flat_idx, weights=w_flat, minlength=self.moe_experts).float()
        else:
            bal_load = load.float()

        if self.moe_bias_balance and self.training:
            ld = bal_load.detach()
            self._last_load = ld if self._last_load is None else (self._last_load + ld)
        if (not self.moe_bias_balance) or self.moe_aux_with_bias:
            if use_wbal:
                w_probs = (scores.softmax(-1) * w_tok[:, None]).sum(0) / w_tok.sum().clamp_min(1e-6)
                balance = (w_probs * (self.moe_experts * bal_load / bal_load.sum().clamp_min(1e-6))).sum()
            else:
                balance = (
                    scores.softmax(-1).mean(0)
                    * (self.moe_experts * bal_load / max(1, flat_idx.numel()))
                ).sum()
        else:
            balance = x.new_zeros((), dtype=torch.float32)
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
        tok_bal_w: torch.Tensor | None = None,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)
        _rd = getattr(self, "_resid_drop", 0.0)
        if _rd > 0.0 and self.training:
            a_out = self._drop(a_out, _rd)
        x = x + a_out

        zn = rms_norm(x)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        if self.router is None:
            _f = self.ffn(zn)
            if _rd > 0.0 and self.training:
                _f = self._drop(_f, _rd)
            return x + _f, v0_out, x.new_zeros((), dtype=torch.float32)
        if self.shared_ffn is not None:
            out = self.shared_ffn(zn)
            if self.shared_gate is not None:
                out = out * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        else:
            out = 0.0
        extra, bal = self._route_moe(zn, tok_bal_w=tok_bal_w)
        if _rd > 0.0 and self.training:
            return x + self._drop(out + extra, _rd), v0_out, bal
        return x + out + extra, v0_out, bal

    def _drop(self, t: torch.Tensor, rd: float) -> torch.Tensor:
        p = getattr(self, "_anneal_p", None)  # tensor set by the trainer while --reg-end-frac anneals
        if p is None:
            return F.dropout(t, rd, True)
        # probability as a tensor so torch.compile does not recompile every step; float32 draw (bf16 is too coarse)
        keep = torch.rand(t.shape, device=t.device) >= p
        return t * (keep.to(t.dtype) / (1.0 - p).to(t.dtype))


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


class Gen27ForCausalLM(PreTrainedModel):
    config_class = Gen27Config
    _supports_sdpa = True

    def __init__(self, config: Gen27Config):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None
        self.layers = nn.ModuleList(Gen27Block(c, i) for i in range(c.num_hidden_layers))
        if c.head_bottleneck_dim > 0:
            self.head_down = nn.Linear(d, c.head_bottleneck_dim, bias=False)
            self.head = nn.Linear(c.head_bottleneck_dim, c.vocab_size, bias=False)
        else:
            self.head_down = None
            self.head = nn.Linear(d, c.vocab_size, bias=False)

        assert c.pointer % c.pointer_heads == 0
        self.ptr_heads = c.pointer_heads
        self.ptr_head_dim = c.pointer // c.pointer_heads
        self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
        if c.pointer_multilayer:
            assert self.ptr_heads == 4, "pointer_multilayer expects pointer_heads=4"
            self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_head_dim), bias=False)
        else:
            self.pointer_mid = None
        if self.ptr_heads > 1:
            self.ptr_log_temp = nn.Parameter(torch.zeros(self.ptr_heads))
        else:
            self.ptr_log_temp = None

        # Output branch router:
        # - adaptive_output_v4: [gen, ptr_0..ptr_{H-1}, 1g, 2g, 3g, 4g, 5-6g+1skip] (1+H+5 branches)
        # - suffix_discount_v5 adds 8 exact diversity/entropy stats (14 total) + learned absolute discounts D_1..D_4
        n_suf = 5 if c.adaptive_output_v4 else (4 if c.adaptive_suffix_branches else 1)
        n_branches = 1 + self.ptr_heads + n_suf
        self.gate = nn.Linear(d, n_branches, bias=False)
        if c.adaptive_output_v4:
            n_stats = 14 if c.suffix_discount_v5 else 6
            self.suf_v4_gate = nn.Linear(n_stats, n_branches, bias=False)
            self.ptr_lex_bias_h = nn.Parameter(torch.zeros(self.ptr_heads, 3, dtype=torch.float32))
            self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
            if c.suffix_discount_v5:
                self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0, dtype=torch.float32))
            else:
                self.suf_discount_raw = None
        else:
            self.suf_v4_gate = None
            self.ptr_lex_bias_h = None
            self.suf56_log_w = None
            self.suf_discount_raw = None

        if c.unet_skips:
            if c.unet_per_channel:
                self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
            else:
                self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))

        if c.lex_v4_tables > 0:
            self.lex_v4_mods = _top_primes_below(c.lex_v4_buckets, c.lex_v4_tables)
            # second hash: distinct primes (the next ones down), same tables; no new state_dict entries
            self.lex_v4_mods2 = _top_primes_below(c.lex_v4_buckets, 2 * c.lex_v4_tables)[c.lex_v4_tables :]
            self.lex_v4_embs = nn.ModuleList(nn.Embedding(m, c.lex_v4_dim) for m in self.lex_v4_mods)
            self.lex_v4_proj = nn.Linear(c.lex_v4_tables * c.lex_v4_dim, d, bias=False)
            self.lex_v4_gates = nn.Linear(d, c.lex_v4_tables, bias=False)
            if c.lex_v4_mid_inject and c.lex_ple_rank == 0:
                self.lex_v4_mid_proj = nn.Linear(c.lex_v4_tables * c.lex_v4_dim, d, bias=False)
                self.lex_v4_mid_gates = nn.Linear(d, c.lex_v4_tables, bias=False)
            else:
                self.lex_v4_mid_proj = None
                self.lex_v4_mid_gates = None
            if c.lex_ple_rank > 0:
                self.lex_ple_down = nn.Linear(c.lex_v4_tables * c.lex_v4_dim, c.lex_ple_rank, bias=False)
                self.lex_ple_gates = nn.ModuleList(
                    nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1)
                )
                self.lex_ple_ups = nn.ModuleList(
                    nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1)
                )
            else:
                self.lex_ple_down = None
                self.lex_ple_gates = None
                self.lex_ple_ups = None
            # Deterministic persistent lookup tables populated from tokenizer.json before training
            self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            if c.lex_v4_tables >= 8:
                self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            if c.lex_v4_tables >= 10:
                self.register_buffer("suffix4_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        else:
            self.lex_v4_mods = []
            self.lex_v4_embs = None
            self.lex_v4_proj = None
            self.lex_v4_gates = None
            self.lex_v4_mid_proj = None
            self.lex_v4_mid_gates = None
            self.lex_ple_down = None
            self.lex_ple_gates = None
            self.lex_ple_ups = None

        self.engrams = (
            nn.ModuleDict({str(l): EngramG27(c) for l in c.engram_layers})
            if len(getattr(c, "engram_layers", ())) > 0 else None
        )
        if self.engrams is not None:
            assert c.lex_v4_tables > 0, "Engram port needs canon_table (lex_v4)"
        if c.dual_bigrams and c.lex_v4_tables == 0:
            half_pd = c.pair_dim // 2
            self.pairs_a = nn.Embedding(c.dual_pair_p1, half_pd)
            self.pairs_b = nn.Embedding(c.dual_pair_p2, c.pair_dim - half_pd)
            self.lexproj = nn.Linear(c.pair_dim, d, bias=False)
            self.lexgate_a = nn.Linear(d, 1, bias=False)
            self.lexgate_b = nn.Linear(d, 1, bias=False)

        if c.rosa_layer0:
            # Zero-matmul Layer-0 causal ROSA reader (up to 3g, 4g, or 6g) injected into residual
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_scale = None
            self.rosa_gate = None

        if c.rosa_mid_canon:
            # 2nd-depth canonical+raw ROSA at layer L//2 injecting contextual h_{j+1}
            self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
            self.rosa_mid_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_mid_scale = None
            self.rosa_mid_gate = None

        if c.pointer_dist_buckets > 0:
            shape = (self.ptr_heads, c.pointer_dist_buckets) if self.ptr_heads > 1 else (c.pointer_dist_buckets,)
            self.ptr_dist_bias = nn.Parameter(torch.zeros(shape))
        else:
            self.ptr_dist_bias = None

        if c.pointer_freq_bias:
            shape = (self.ptr_heads,) if self.ptr_heads > 1 else ()
            self.ptr_freq_scale = nn.Parameter(torch.zeros(shape))
        else:
            self.ptr_freq_scale = None

        if (c.adaptive_output_v4 or c.adaptive_suffix_branches) and c.suffix_recency_decay > 0.0:
            init_dec = math.log(math.expm1(c.suffix_recency_decay))
            self.suf_recency = nn.Parameter(torch.full((n_suf,), init_dec))
        else:
            self.suf_recency = None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Non-persistent buffers so safetensors contains only learned parameters (plus tiny persistent tables/biases)
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        if c.pointer_dist_buckets > 0:
            self.register_buffer(
                "dist_buckets",
                _build_log_dist_buckets(max_len, c.pointer_dist_buckets),
                persistent=False,
            )

        init_b = [0.0] + [-2.0] * self.ptr_heads
        if c.adaptive_output_v4:
            init_b += [-3.2, -2.6, -2.2, -1.8, -1.6]
        elif c.adaptive_suffix_branches:
            init_b += [-3.2, -2.6, -2.2, -1.8]
        else:
            init_b += [-2.0]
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
        if getattr(self, 'engrams', None) is not None:
            for eg in self.engrams.values():
                for tbl in eg.tables():
                    nn.init.normal_(tbl.weight, 0.0, 0.01)
                nn.init.normal_(eg.w_v.weight, 0.0, res_std)
                with torch.no_grad():
                    eg.gate_bias.fill_(-1.5)
                nn.init.zeros_(eg.dw_weight)
        nn.init.zeros_(self.gate.weight)
        if self.suf_v4_gate is not None:
            nn.init.zeros_(self.suf_v4_gate.weight)
        if self.ptr_lex_bias_h is not None:
            nn.init.zeros_(self.ptr_lex_bias_h)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if self.lex_v4_embs is not None:
            for tbl in self.lex_v4_embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.zeros_(self.lex_v4_gates.weight)
            if self.lex_v4_mid_gates is not None:
                nn.init.zeros_(self.lex_v4_mid_gates.weight)
                nn.init.normal_(self.lex_v4_mid_proj.weight, 0.0, res_std)
            if self.lex_ple_gates is not None:
                for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
                    nn.init.zeros_(gm.weight)
                    nn.init.normal_(um.weight, 0.0, res_std)
        elif c.dual_bigrams:
            nn.init.zeros_(self.lexgate_a.weight)
            nn.init.zeros_(self.lexgate_b.weight)
        if self.rosa_scale is not None:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        if self.rosa_mid_scale is not None:
            nn.init.zeros_(self.rosa_mid_scale)
            nn.init.zeros_(self.rosa_mid_gate.weight)
        if self.ptr_dist_bias is not None:
            nn.init.zeros_(self.ptr_dist_bias)
        if self.ptr_freq_scale is not None:
            nn.init.zeros_(self.ptr_freq_scale)
        if self.ptr_log_temp is not None:
            nn.init.zeros_(self.ptr_log_temp)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            if layer.ffn is not None:
                nn.init.normal_(layer.ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn is not None:
                nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.shared_gate is not None:
                nn.init.zeros_(layer.shared_gate.weight)
            if layer.is_moe:
                for m in layer.reduce:
                    nn.init.normal_(m.weight, 0.0, res_std)

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.001):
        for layer in self.layers:
            if layer.is_moe and layer.moe_bias_balance:
                if gamma > 0.0 and layer._last_load is not None:
                    load = layer._last_load.float()
                    expected = load.mean()
                    layer.router_bias.add_(gamma * torch.sign(expected - load))
                layer._last_load = None

    def _causal_suffix_masks(self, ids: torch.Tensor, allowed: torch.Tensor, extended: bool = False):
        t = ids.size(1)
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        m1 = (ids[:, :, None] == ids[:, None, :]) & strict_prev

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(m1) & same_prev_doc
        m3 = m2 & shift_diag(m2) & same_prev_doc
        m4 = m3 & shift_diag(m3) & same_prev_doc
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        if not extended:
            return m1, m2, m3, m4, None, None, None, cont_toks
        m5 = m4 & shift_diag(m4) & same_prev_doc
        m6 = m5 & shift_diag(m5) & same_prev_doc
        # 1-skip 2-gram match: ids[t]==ids[j] AND ids[t-2]==ids[j-2] within same document
        same_prev2_doc = same_prev_doc & shift_diag(same_prev_doc)
        m_skip = m1 & shift_diag(shift_diag(m1)) & same_prev2_doc
        return m1, m2, m3, m4, m5, m6, m_skip, cont_toks

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        m4: torch.Tensor | None,
        m5: torch.Tensor | None,
        m6: torch.Tensor | None,
        cont_toks: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-matmul Layer-0 causal ROSA reader (up to 6-gram -> 4-gram -> 3-gram -> 2-gram).

        Selects the MOST RECENT earlier same-doc position j < t matching the longest
        suffix ending at t, and injects the embedding of ids[j+1] (<= t!).
        """
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        stride = t + 2
        if self.config.rosa_max_order >= 6 and m6 is not None and m5 is not None and m4 is not None:
            prio = (
                m6.long() * (4 * stride + pos_idx)
                + m5.long() * (3 * stride + pos_idx)
                + m4.long() * (2 * stride + pos_idx)
                + m3.long() * (stride + pos_idx)
                + m2.long() * pos_idx
            )
        elif self.config.rosa_max_order >= 4 and m4 is not None:
            prio = m4.long() * (2 * stride + pos_idx) + m3.long() * (stride + pos_idx) + m2.long() * pos_idx
        else:
            prio = m3.long() * (stride + pos_idx) + m2.long() * pos_idx
        best_val, best_j = prio.max(dim=-1)  # [B, T]
        has_rosa = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
        pred_tok = cont_toks.gather(-1, best_j)
        rosa_emb = rms_norm(self.tokens(pred_tok))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _rosa_mid_canon_inject(
        self,
        h: torch.Tensor,
        cid: torch.Tensor,
        allowed: torch.Tensor,
        m3: torch.Tensor,
        m4: torch.Tensor,
    ) -> torch.Tensor:
        """2nd-depth causal canonical+raw ROSA at layer L//2 injecting contextual state h_{j+1}.

        Strictly causal: since j < t in the same doc, j + 1 <= t and h[:, j + 1] is already known.
        """
        t = cid.size(1)
        with torch.no_grad():
            strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
            cm1 = (cid[:, :, None] == cid[:, None, :]) & strict_prev

            def shift_d(m: torch.Tensor) -> torch.Tensor:
                out = torch.zeros_like(m)
                if t > 1:
                    out[:, 1:, 1:] = m[:, :-1, :-1]
                return out

            same_prev_doc = strict_prev & shift_d(allowed)
            cm2 = cm1 & shift_d(cm1) & same_prev_doc
            cm3 = cm2 & shift_d(cm2) & same_prev_doc
            cm4 = cm3 & shift_d(cm3) & same_prev_doc
            pos_idx = torch.arange(1, t + 1, device=cid.device, dtype=torch.long)[None, None, :]
            stride = t + 2
            # Prefer exact raw 4g/3g on ties, otherwise canonical 4g > 3g > 2g, breaking ties by most recent j
            prio = (
                m4.long() * (4 * stride + pos_idx)
                + cm4.long() * (3 * stride + pos_idx)
                + m3.long() * (2 * stride + pos_idx)
                + cm3.long() * (stride + pos_idx)
                + cm2.long() * pos_idx
            )
            best_val, best_j = prio.max(dim=-1)  # [B, T]
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)

        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))  # h_cont[:, j] = h[:, j+1]
        idx_exp = best_j.unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _suffix_continuations_per_order(
        self,
        m1: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        m4: torch.Tensor,
        m5: torch.Tensor | None,
        m6: torch.Tensor | None,
        m_skip: torch.Tensor | None,
        t: int,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor | None]:
        if self.suf_recency is not None:
            pos = torch.arange(t, device=device, dtype=torch.float32)
            denom_d = float(self.config.max_position_embeddings) if self.config.adaptive_output_v4 else float(max(1, t))
            dist = (pos[:, None] - pos[None, :]).clamp_min(0.0) / denom_d
            decays = F.softplus(self.suf_recency.float())

        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        if self.config.suffix_discount_v5 and self.suf_discount_raw is not None:
            discounts = torch.sigmoid(self.suf_discount_raw.float())
            raw_masks = []
            for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
                with torch.no_grad():
                    ordinal = 1 + mk1.sum(dim=-1)  # [B, T]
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
                # Differentiable learned absolute discount: each distinct continuation discounted by D_k on 1st occurrence
                raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))
        else:
            raw_masks = [m1.float(), m2.float(), m3.float(), m4.float()]

        if self.config.adaptive_output_v4:
            ow = F.softplus(self.suf56_log_w.float())
            m56 = ow[0] * (m5 & ~m6).float() + ow[1] * m6.float() + ow[2] * (m_skip & ~m3).float()
            raw_masks.append(m56)

        weights_list: list[torch.Tensor] = []
        has_match_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            if self.suf_recency is not None:
                wk = wk * torch.exp(-decays[idx_k] * dist)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            weights_list.append(wk)
            has_match_list.append(has_k)

        v4_feats = None
        if self.config.adaptive_output_v4:
            with torch.no_grad():
                c1 = torch.log1p(m1.float().sum(dim=-1))
                c2 = torch.log1p(m2.float().sum(dim=-1))
                c3 = torch.log1p(m3.float().sum(dim=-1))
                c4 = torch.log1p(m4.float().sum(dim=-1))
                c56 = torch.log1p((m5 | m6 | m_skip).float().sum(dim=-1))
                max_ord = (
                    m1.any(-1).float()
                    + m2.any(-1).float()
                    + m3.any(-1).float()
                    + m4.any(-1).float()
                    + m5.any(-1).float()
                    + m6.any(-1).float()
                ) / 6.0
                feats_seq = [c1, c2, c3, c4, c56, max_ord]
                if self.config.suffix_discount_v5:
                    feats_seq.extend(div_list)
                    feats_seq.extend(ent_list)
                v4_feats = torch.stack(feats_seq, dim=-1)  # [B, T, 6 or 14]
        return weights_list, has_match_list, v4_feats

    def distributions(self, ids: torch.Tensor, aux: bool = False, router_row_weights: torch.Tensor | None = None):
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
        m1, m2, m3, m4, m5, m6, m_skip, cont_toks = self._causal_suffix_masks(
            ids, allowed, extended=c.adaptive_output_v4
        )

        x = rms_norm(self.tokens(ids))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        lex_raw_parts: list[torch.Tensor] | None = None
        u_ple: torch.Tensor | None = None
        cid_for_rosa: torch.Tensor | None = None
        if self.lex_v4_embs is not None:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            cid = self.canon_table[ids]
            cid_for_rosa = cid
            cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
                (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
            )
            suf_id = self.suffix_table[ids]
            mods = self.lex_v4_mods
            all_keys = [
                (prev1 * 40503 + ids),                                              # 0: raw bigram
                (cid * 32771 + cprev1),                                             # 1: canon bigram
                (cprev2 * 68917 + cprev1 * 31337 + cid),        # 2: canon trigram
                (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid),  # 3: canon 4-gram
                (cprev2 * 92821 + cid),                         # 4: canon skip-bigram (t-2, t)
                (cprev1 * 65599 + suf_id),                      # 5: morph suffix bigram
            ]
            if c.lex_v4_tables >= 7:
                all_keys.append((prev2 * 104729 + prev1 * 40503 + ids))  # 6: raw trigram
            if c.lex_v4_tables >= 8:
                pref_id = self.prefix_table[ids]
                all_keys.append((cprev1 * 92821 + pref_id * 31337 + suf_id))  # 7: morph pref+suf
            if c.lex_v4_tables >= 9:
                prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(
                    (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
                )
                cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
                    (ids == eos) | (prev1 == eos) | (prev2 == eos) | (prev3 == eos), eos
                )
                all_keys.append(
                    (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid)
                )  # 8: canon 5-gram
            if c.lex_v4_tables >= 10:
                suf4_id = self.suffix4_table[ids]
                suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
                all_keys.append((suf4_prev1 * 65599 + suf4_id))  # 9: morph 4-char suffix bigram
            tbls_keys = list(zip(self.lex_v4_embs, all_keys[: c.lex_v4_tables]))
            if getattr(c, "lex_double_hash", False):
                # sum, not mean: rms_norm makes both equivalent
                lex_raw_parts = [
                    rms_norm(tbl(key % m) + tbl(key % m2))
                    for (tbl, key), m, m2 in zip(tbls_keys, mods, self.lex_v4_mods2)
                ]
            else:
                lex_raw_parts = [rms_norm(tbl(key % m)) for (tbl, key), m in zip(tbls_keys, mods)]
            if self.training and getattr(c, "lex_drop", 0.0) > 0.0:
                lp = getattr(self, "_lex_anneal_p", None)
                keep = 1.0 - (c.lex_drop if lp is None else lp)
                m_lex = (torch.rand(ids.shape[0], ids.shape[1], c.lex_v4_tables, device=ids.device) < keep)
                m_lex = m_lex.to(lex_raw_parts[0].dtype) / keep
                lex_raw_parts = [p_k * m_lex[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
            g_lex = torch.sigmoid(self.lex_v4_gates(x) - 1.5)  # [B, T, K]
            gated = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
            x = x + self.lex_v4_proj(torch.cat(gated, dim=-1))
            if self.lex_ple_down is not None:
                u_ple = rms_norm(self.lex_ple_down(torch.cat(lex_raw_parts, dim=-1)))
        elif c.dual_bigrams:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            u_idx = (65599 * ids + prev1) % c.dual_pair_p1
            v_idx = (32771 * prev1 + ids) % c.dual_pair_p2
            ea = rms_norm(self.pairs_a(u_idx)) * torch.sigmoid(self.lexgate_a(x) - 1.5)
            eb = rms_norm(self.pairs_b(v_idx)) * torch.sigmoid(self.lexgate_b(x) - 1.5)
            x = x + self.lexproj(torch.cat((ea, eb), dim=-1))

        if self.rosa_scale is not None:
            x = self._rosa_layer0_inject(ids, x, m2, m3, m4, m5, m6, cont_toks)

        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        x_mid: torch.Tensor | None = None

        cid_engram = self.canon_table[ids] if self.engrams is not None else None
        for idx_l, layer in enumerate(self.layers):
            if self.engrams is not None and str(idx_l) in self.engrams:
                h = self.engrams[str(idx_l)](h, cid_engram, ids, doc)
            if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None:
                g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
            if self.lex_v4_mid_proj is not None and lex_raw_parts is not None and idx_l == half_l:
                g_mid = torch.sigmoid(self.lex_v4_mid_gates(rms_norm(h)) - 2.0)
                mid_gated = [p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
                h = h + self.lex_v4_mid_proj(torch.cat(mid_gated, dim=-1))
            if idx_l == half_l:
                if self.rosa_mid_scale is not None and cid_for_rosa is not None:
                    h = self._rosa_mid_canon_inject(h, cid_for_rosa, allowed, m3, m4)
                if self.pointer_mid is not None:
                    x_mid = rms_norm(h)
            if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]
            h, v0, bl = layer(h, start, cos, sin, v0, attn_mask, doc, tok_bal_w=tok_bal_w)
            if c.unet_skips and idx_l < half_l:
                enc_skips.append(h)
            if layer.is_moe:
                balance = balance + bl
                n_moe += 1

        x = rms_norm(h)

        # Neural copy pointer (1, 2, or 4 heads — optionally multi-layer, strictly causal, reset across <eos>)
        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos

        tok_freq = None
        if self.ptr_freq_scale is not None:
            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())  # [B, T]

        copy_list: list[torch.Tensor] = []
        null_list: list[torch.Tensor | None] = []
        if self.ptr_heads == 1:
            score = (rms_norm(pq) @ rms_norm(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.pointer))
            if self.ptr_dist_bias is not None:
                score = score + self.ptr_dist_bias[self.dist_buckets[:t, :t]].float().unsqueeze(0)
            if tok_freq is not None:
                score = score + self.ptr_freq_scale.float() * tok_freq.unsqueeze(1)
            score = score.masked_fill(~allowed, float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
                full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
                copy_list.append(full_copy[..., :-1])
                null_list.append(full_copy[..., -1])
            else:
                copy_list.append(score.softmax(-1))
                null_list.append(None)
        else:
            pq_h = pq.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)      # [B, H, T, Dh]
            pk_h = pkey.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)    # [B, H, T, Dh]
            if self.pointer_mid is not None and x_mid is not None:
                # Head 0,1: final Q x final K | Head 2: mid Q x mid K | Head 3: final Q x mid K
                pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
                pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
                pq_mh = pq_m.view(b, t, 2, self.ptr_head_dim).transpose(1, 2)
                pk_mh = pk_m.view(b, t, 2, self.ptr_head_dim).transpose(1, 2)
                pq_h = torch.cat((pq_h[:, 0:2], pq_mh[:, 0:1], pq_h[:, 3:4]), dim=1)
                pk_h = torch.cat((pk_h[:, 0:2], pk_mh[:, 0:1], pk_mh[:, 1:2]), dim=1)
            temps = (c.pointer_scale / math.sqrt(self.ptr_head_dim)) * torch.exp(
                self.ptr_log_temp.float().clamp(-2.0, 2.0)
            )
            scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
            if self.ptr_dist_bias is not None:
                scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
            if tok_freq is not None:
                scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]
            if self.ptr_lex_bias_h is not None:
                # Per-head 1..3-gram causal continuation bonus directly on pointer logits (strictly causal j <= t!)
                m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
                m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
                m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
                lb = self.ptr_lex_bias_h.float()
                scores_h = (
                    scores_h
                    + lb[:, 0][None, :, None, None] * m1_s[:, None].float()
                    + lb[:, 1][None, :, None, None] * m2_s[:, None].float()
                    + lb[:, 2][None, :, None, None] * m3_s[:, None].float()
                )
            scores_h = scores_h.masked_fill(~allowed.unsqueeze(1), float("-inf"))
            for hi in range(self.ptr_heads):
                sc = scores_h[:, hi]
                if c.pointer_null_key:
                    null_col = torch.zeros((b, t, 1), device=sc.device, dtype=torch.float32)
                    fc = torch.cat([sc, null_col], dim=-1).softmax(-1)
                    copy_list.append(fc[..., :-1])
                    null_list.append(fc[..., -1])
                else:
                    copy_list.append(sc.softmax(-1))
                    null_list.append(None)

        logits = self.head(rms_norm(self.head_down(x))).float() if self.head_down is not None else self.head(x).float()
        if c.logit_calib:
            logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        r_logits = self.gate(x).float() + self.router_bias_init
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)

        if c.adaptive_output_v4 or c.adaptive_suffix_branches:
            w_list, has_list, v4_feats = self._suffix_continuations_per_order(
                m1, m2, m3, m4, m5, m6, m_skip, t, ids.device
            )
            if v4_feats is not None and self.suf_v4_gate is not None:
                r_logits = r_logits + self.suf_v4_gate(v4_feats.to(self.suf_v4_gate.weight.dtype)).float()
            branch_mask = torch.stack([no_mask] * (1 + self.ptr_heads) + [~hk for hk in has_list], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)
            suffix_pkg = (w_list, cont_toks)
        else:
            w = m1.float() + 7.0 * m2.float() + 56.0 * m3.float() + 448.0 * m4.float()
            denom = w.sum(dim=-1, keepdim=True)
            has_match = denom.squeeze(-1) > 0.0
            cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1e-12), torch.zeros_like(w))
            branch_mask = torch.stack([no_mask] * (1 + self.ptr_heads) + [~has_match], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)
            suffix_pkg = ([cont_w], cont_toks)

        if aux:
            return logits, copy_list, mix_probs, null_list, suffix_pkg, balance / max(1, n_moe)
        return logits, copy_list, mix_probs, null_list, suffix_pkg

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = False,
        z_loss_scale: float | torch.Tensor = 1.0,
        router_row_weights: torch.Tensor | None = None,
    ):
        logits, copy_list, mix_probs, null_list, suffix_pkg, balance = self.distributions(
            ids, aux=True, router_row_weights=router_row_weights
        )
        w_list, cont_toks = suffix_pkg
        log_z = logits.logsumexp(-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm
            p_non_gen = p_non_gen + w_h * (cpy * id_eq).sum(-1)

        suf_off = 1 + self.ptr_heads
        for idx_k, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., suf_off + idx_k] * (wk * cont_eq).sum(-1)

        log_p_gen = w_gen.clamp_min(1e-30).log() - ce
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (tok_nll.mean(dim=-1) * rw).mean()
            else:
                main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if (
            self.config.moe_layers
            and (self.config.moe_aux_with_bias or not self.config.moe_bias_balance)
            and self.config.moe_aux_weight > 0.0
        ):
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * log_z.square().mean()
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        logits, copy_list, mix_probs, null_list, suffix_pkg = self.distributions(input_ids, aux=False)
        w_list, cont_toks = suffix_pkg
        t = input_ids.size(1)

        w_gen = mix_probs[..., 0:1]
        cpy_w_total = None
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm.unsqueeze(-1)
            term = w_h * cpy
            cpy_w_total = term if cpy_w_total is None else (cpy_w_total + term)

        probs = w_gen * logits.softmax(-1)
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_w_total)

        suf_off = 1 + self.ptr_heads
        suf_w_total = mix_probs[..., suf_off : suf_off + 1] * w_list[0]
        for idx_k in range(1, len(w_list)):
            suf_w_total = suf_w_total + mix_probs[..., suf_off + idx_k : suf_off + idx_k + 1] * w_list[idx_k]
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), suf_w_total)

        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


Gen27Config.register_for_auto_class()
Gen27ForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def make_preset_config(name: str) -> Gen27Config:
    """Presets for Generacion del 27 Minigolfo contenders (Wave 1 & Wave 2)."""
    name = name.lower()
    if name == "lorca":
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2560,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_heads=1,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(),
        )
    if name == "cernuda":
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2624,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_heads=1,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(),
        )
    if name == "salinas":
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2560,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan",
            adaptive_suffix_branches=True,
            pointer_heads=1,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            suffix_recency_decay=0.5,
            moe_layers=(1, 3, 5, 7, 9, 11, 13, 15),
            moe_experts=4,
            moe_topk=1,
            moe_shared=True,
            moe_bias_balance=True,
        )
    if name == "alberti":
        # Wave 2 · 500M tokens strict (0 rule risk):
        # 16L x d=640, 8 dense (f=2432) + 8 MoE (shared=1280 + 8x640 top-2, aux-loss-free),
        # 5-knot C1 Spline-KAN, Layer-0 ROSA trigram reader, 2-head pointer + 7-branch output.
        # ~136.4M total / ~96.9M active -> strictly <= 2.95e17 FLOPs (incl. NorMuon NS-3 experts!)
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2432,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan5",
            rosa_layer0=True,
            pointer=64,
            pointer_heads=2,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            suffix_recency_decay=0.5,
            moe_layers=(1, 3, 5, 7, 9, 11, 13, 15),
            moe_experts=8,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=1280,
            moe_expert_dim=640,
            moe_bias_balance=True,
        )
    if name == "alberti_v2":
        # Wave 3 · 500M tokens strict (upgraded alberti + PR #108 findings):
        # 16L x d=640, GQA 10/5, ALL 16 layers MoE (shared=1152 + 16x576 top-2),
        # dual router balancing (bias gamma=0.01 freeze 90% + aux_loss=0.01),
        # 5-knot C1 Spline-KAN (shared across experts -> fused CUDA grouped_mm),
        # Layer-0 ROSA trigram reader, 4-head neural pointer (4x32=128) + 9-branch adaptive output.
        # ~257.9M total / ~92.7M active -> strictly <= 2.97e17 FLOPs at B=40 (12,500 steps)!
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2304,
            head_dim=64,
            num_kv_heads=5,
            ffn_act="splinekan5",
            rosa_layer0=True,
            pointer=128,
            pointer_heads=4,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(16)),
            moe_experts=16,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=1152,
            moe_expert_dim=576,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.01,
        )
    if name == "aleixandre":
        # Wave 2 · Chinchilla MoE (~928M tokens, shards 0+1 strict prefix, max_length=1000):
        # 14L x d=512, GQA 8/2, ALL 14 layers MoE (shared=512 + 32x512 top-2, aux-loss-free),
        # moe_shared_spline=True enables fused CUDA grouped_mm (~6x faster on H200!).
        # ~273M total / ~52.7M active -> strict FLOPs+NS <= 2.97e17!
        return Gen27Config(
            hidden_size=512,
            num_hidden_layers=14,
            intermediate_size=1536,
            head_dim=64,
            num_kv_heads=2,
            ffn_act="splinekan5",
            rosa_layer0=True,
            pointer=64,
            pointer_heads=2,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(14)),
            moe_experts=32,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=512,
            moe_expert_dim=512,
            moe_shared_spline=True,
            moe_bias_balance=True,
        )
    if name == "guillen":
        # Wave 4A · 1.000M tokens IsoFLOP (shards 0+1 strict prefix):
        # 12L x d=512, GQA 8/4, ALL 12L MoE-24 top-2 (shared=576 + 24x512 top-2),
        # dual router balance (gamma=0.005 freeze 90% + aux=0.005), 7-knot C1 Spline-KAN (grouped_mm),
        # lex_v4 (6 coprime tables 131k x 96: raw 2g + canon 2g/3g/4g + skip-2g + morph suffix + mid-layer L/2 inject),
        # ROSA 4-gram at layer 0, per-channel U-Net skips, 4-head pointer (4x32=128) w/ 1..3g lex bonus + 10-branch output.
        # ~260.9M total / ~47.0M active -> strict conservative FLOPs <= 2.94e17!
        return Gen27Config(
            hidden_size=512,
            num_hidden_layers=12,
            intermediate_size=1600,
            head_dim=64,
            num_kv_heads=4,
            unet_per_channel=True,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=6,
            lex_v4_buckets=131072,
            lex_v4_dim=96,
            lex_v4_mid_inject=True,
            rosa_layer0=True,
            rosa_max_order=4,
            pointer=128,
            pointer_heads=4,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(12)),
            moe_experts=24,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=576,
            moe_expert_dim=512,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
        )
    if name == "diego":
        # Wave 4B · 1.500M tokens Extreme Chinchilla IsoFLOP (shards 0+1+2 strict prefix):
        # 12L x d=384, GQA 6/3, ALL 12L MoE-32 top-2 (shared=512 + 32x448 top-2),
        # full Wave 4 arsenal (lex_v4 6 tables + mid-layer L/2 inject, Spline-KAN 7-knot, ROSA 4g,
        # per-channel U-Net, 4-head pointer w/ 1..3g lex bonus + 10-branch adaptive output).
        # ~231.1M total / ~31.8M active -> strict conservative FLOPs <= 2.94e17 at 1.500M tokens!
        return Gen27Config(
            hidden_size=384,
            num_hidden_layers=12,
            intermediate_size=1408,
            head_dim=64,
            num_kv_heads=3,
            unet_per_channel=True,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=6,
            lex_v4_buckets=131072,
            lex_v4_dim=96,
            lex_v4_mid_inject=True,
            rosa_layer0=True,
            rosa_max_order=4,
            pointer=128,
            pointer_heads=4,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(12)),
            moe_experts=32,
            moe_topk=2,
            moe_shared=True,
            moe_shared_dim=512,
            moe_expert_dim=448,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
        )
    if name == "machado":
        # Wave 5A Flagship · 1.888M tokens (shards 0+1+2+3, leaves last 112k rows untouched for val proxy):
        # Fuses Neon High + Astra High: 14L x d=320, decoupled attn Q=256/KV=128 (GQA 4/2, hd=64),
        # 48x256 top-3 + gated shared=448, FULL head 320->16384, lex_v5 (8x262k x 96 ByteLevel UTF-8 + PLE rank-32),
        # 2-depth ROSA (L0 raw 6g + L7 canonical h_{j+1}), multi-layer 4h pointer, exact learned-discount & diversity/entropy.
        # ~330.4M total / ~25.8M active -> strict conservative FLOPs <= 2.93e17 at B=128 (14,750 steps)!
        return Gen27Config(
            hidden_size=320,
            num_hidden_layers=14,
            intermediate_size=1216,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            head_bottleneck_dim=0,
            unet_per_channel=True,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=8,
            lex_v4_buckets=262144,
            lex_v4_dim=96,
            lex_v4_mid_inject=False,
            lex_ple_rank=32,
            rosa_layer0=True,
            rosa_max_order=6,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            pointer_multilayer=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_discount_v5=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(14)),
            moe_experts=48,
            moe_topk=3,
            moe_shared=True,
            moe_shared_gate=True,
            moe_shared_dim=448,
            moe_expert_dim=256,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
        )
    if name == "alberti_v3":
        # Wave 6 · 500M tokens STRICT (shard 0 pure prefix, 500,000 rows, max_length=1000):
        # Fuses ALL Wave 4 + Wave 5 + Wave 6 breakthroughs into the 500M-token flagship:
        # - 18L x d=640 with decoupled attn Q=512 / KV=256 (GQA 8/4, hd=64) + full LM head 640->16384
        # - 18/18 MoE-32 top-3 + gated shared (shared=1024 + 32x384 top-3; ~91.6M act / ~604M tot),
        #   7-knot C1 Spline-KAN (F.grouped_mm BF16), dual balance + Wave 6 metric-weighted router balance (40/20/20/20)
        # - Wave 6 Canon-A/C (k=8) + lex_v6 (10 coprime tables 262k x 96 ByteLevel UTF-8: +canon-5g +suf4-2g) + PLE rank-48
        # - 2-depth ROSA (L0 raw 6g + L9 canonical h_{j+1}), multi-layer 4h pointer, exact discount + diversity/entropy (14 stats)
        # - Per-channel U-Net skips, ValueRes v0, XSA, GatedAttn
        # - Trained with NorMuon V4 (NS5/NS3) + AdEMAMix (dense non-Muon) + AdamW (wd=0 sparse tables), B=50 (10,000 steps)
        return Gen27Config(
            hidden_size=640,
            num_hidden_layers=18,
            intermediate_size=2176,
            attn_dim=512,
            head_dim=64,
            num_kv_heads=4,
            head_bottleneck_dim=0,
            unet_per_channel=True,
            canon_kernel=8,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=10,
            lex_v4_buckets=262144,
            lex_v4_dim=96,
            lex_v4_mid_inject=False,
            lex_ple_rank=48,
            rosa_layer0=True,
            rosa_max_order=6,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            pointer_multilayer=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_discount_v5=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(18)),
            moe_experts=32,
            moe_topk=3,
            moe_shared=True,
            moe_shared_gate=True,
            moe_shared_dim=1024,
            moe_expert_dim=384,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
            moe_weighted_balance=True,
        )
    if name == "machado_eco":
        # Wave 6 Multi-Epoch Flagship (NEW RULE COMPLIANT: max 500k distinct rows, strict sequential wrap-around!):
        # 3.00 exact epochs over rows[0..499_999] (1.500M tokens = 500k unique + 1.000M repeated, 15,000 steps x B=100):
        # - 14L x d=384, decoupled attn Q=256 / KV=128 (GQA 4/2, hd=64), FULL LM head 384->16384
        # - 14/14 MoE-48 top-3 + shared=448 gated (48x256 top-3; ~31.9M act / ~322M tot)
        # - Wave 6 metric-weighted MoE router balance (40/20/20/20 * byte-density^0.35) from step 0
        # - Wave 6 Canon-A/C (k=8) + compact lex_v6 (10 x 131k x 96 ByteLevel UTF-8, anti-overfit for 3 epochs) + PLE rank-40
        # - 2-depth ROSA (L0 raw 6g + L7 canonical h_{j+1}), multi-layer 4h pointer, exact discount + diversity/entropy (14 stats)
        # - NorMuon V4 (wd=0.03) + AdEMAMix (dense non-Muon, wd_tok=0.005) + AdamW (wd_pairs=0.005 anti-overfit), 2-phase Domain Annealing
        return Gen27Config(
            hidden_size=384,
            num_hidden_layers=14,
            intermediate_size=1216,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            head_bottleneck_dim=0,
            unet_per_channel=True,
            canon_kernel=8,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=10,
            lex_v4_buckets=131072,
            lex_v4_dim=96,
            lex_v4_mid_inject=False,
            lex_ple_rank=40,
            rosa_layer0=True,
            rosa_max_order=6,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            pointer_multilayer=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_discount_v5=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(14)),
            moe_experts=48,
            moe_topk=3,
            moe_shared=True,
            moe_shared_gate=True,
            moe_shared_dim=448,
            moe_expert_dim=256,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
            moe_weighted_balance=True,
        )
    if name == "machado_v2":
        # Wave 6 Unrestricted Flagship · 1.9968M fresh tokens (99.84% of 2M dataset, strict sequential prefix, 0 epochs):
        # Fuses machado (0.9393 #1) + ALL Wave 6 upgrades:
        # - 14L x d=320, decoupled attn Q=256 / KV=128 (GQA 4/2, hd=64), FULL LM head 320->16384
        # - 14/14 MoE-64 top-3 + gated shared=256 (64x256 top-3; ~475M tot / ~24.4M act)
        # - Wave 6 metric-weighted MoE router balance (40/20/20/20 * byte-density^0.35) from step 0 (~13 experts/co-official!)
        # - Wave 6 Canon-A/C (k=8) + lex_v6 (10 coprime tables 262k x 96 ByteLevel UTF-8: +canon-5g +suf4-2g) + PLE rank-40
        # - 2-depth ROSA (L0 raw 6g + L7 canonical h_{j+1}), multi-layer 4h pointer, exact discount + diversity/entropy (14 stats)
        # - NorMuon V4 (NS5/NS3) + AdEMAMix (dense non-Muon) + AdamW (wd=0 sparse tables), B=128 (15,600 steps), 2-phase Domain Annealing
        # Strictly <= 2.94e17 FLOPs on BOTH 6ND and extended causal count!
        return Gen27Config(
            hidden_size=320,
            num_hidden_layers=14,
            intermediate_size=1024,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            head_bottleneck_dim=0,
            unet_per_channel=True,
            canon_kernel=8,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=10,
            lex_v4_buckets=262144,
            lex_v4_dim=96,
            lex_v4_mid_inject=False,
            lex_ple_rank=40,
            rosa_layer0=True,
            rosa_max_order=6,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            pointer_multilayer=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_discount_v5=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(14)),
            moe_experts=64,
            moe_topk=3,
            moe_shared=True,
            moe_shared_gate=True,
            moe_shared_dim=256,
            moe_expert_dim=256,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
            moe_weighted_balance=True,
        )
    if name == "prados":
        # Wave 5B · 1.888M tokens Iso-FLOP twin vs machado:
        # Tests asymmetric bottleneck LM head (320 -> 256 -> 16384) reinvesting saved FLOPs into
        # 64 experts x 256 top-3 + wider gated shared=544 (~368M tot / ~25.8M act, exact same 2.93e17 FLOPs!).
        return Gen27Config(
            hidden_size=320,
            num_hidden_layers=14,
            intermediate_size=1312,
            attn_dim=256,
            head_dim=64,
            num_kv_heads=2,
            head_bottleneck_dim=256,
            unet_per_channel=True,
            ffn_act="splinekan7",
            dual_bigrams=False,
            lex_v4_tables=8,
            lex_v4_buckets=262144,
            lex_v4_dim=96,
            lex_v4_mid_inject=False,
            lex_ple_rank=32,
            rosa_layer0=True,
            rosa_max_order=6,
            rosa_mid_canon=True,
            pointer=128,
            pointer_heads=4,
            pointer_multilayer=True,
            pointer_dist_buckets=32,
            pointer_freq_bias=True,
            adaptive_suffix_branches=True,
            adaptive_output_v4=True,
            suffix_discount_v5=True,
            suffix_recency_decay=0.5,
            moe_layers=tuple(range(14)),
            moe_experts=64,
            moe_topk=3,
            moe_shared=True,
            moe_shared_gate=True,
            moe_shared_dim=544,
            moe_expert_dim=256,
            moe_shared_spline=True,
            moe_bias_balance=True,
            moe_aux_with_bias=True,
            moe_aux_weight=0.005,
        )
    raise ValueError(f"Unknown Gen-27 preset: {name!r}.")
