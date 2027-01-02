"""Configuration for DPC-KAN-Picaro (fusion of KAN v3, DPCNet 5:1 v3, and Picaro/Tramontana)."""
from __future__ import annotations

from transformers import PretrainedConfig


class DPCKanPicaroConfig(PretrainedConfig):
    model_type = "dpc_kan_picaro"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 16,
        intermediate_size: int = 2304,
        head_dim: int = 64,
        num_kv_heads: int = 5,
        # DPCNet v3 hybrid layers + ROSA trigram reader (PR #88)
        dpc_layers: tuple[int, ...] = (0, 4, 8, 12),
        dpc_heads: int | None = None,
        dpc_axis_width: int | None = None,
        pkm_capacity: int = 816,
        pkm_sketch_dim: int = 32,
        diag_rank: int = 24,
        diag_slow_frac: int = 8,
        decay_half_max: float = 98.0,
        decay_half_min: float = 2.0,
        fast_tc: bool = True,
        trigram_layers: tuple[int, ...] = (0,),
        trigram_window: int = 1000,
        trigram_cap: float = 0.5,
        trigram_intra_doc: bool = True,
        # FFN activation: "spline7" (KAN v3 PR #89), "xielu" (Picaro PR #82), "relu2"
        ffn_act: str = "spline7",
        # Picaro / Tramontana backbone & lexical features (PR #81 & #82)
        canon_conv: bool = True,
        canon_kernel: int = 4,
        unet_skips: bool = True,
        xsa: bool = True,
        gated: bool = True,
        intra_doc_mask: bool = True,
        value_residual: bool = True,
        lag2: bool = True,
        dual_bigrams: bool = True,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        pair_dim: int = 64,
        trigrams: int = 0,
        trigram_dim: int = 64,
        # 3-way output head (generation + copy pointer + 1..4-gram suffix continuation)
        pointer: int = 64,
        pointer_heads: int = 1,
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_suffix_feats: bool = True,
        suffix_branch: bool = True,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Sequence / special tokens
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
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
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.intermediate_size = int(intermediate_size)
        self.head_dim = int(head_dim)
        self.num_attention_heads = self.hidden_size // self.head_dim
        self.num_key_value_heads = int(num_kv_heads)
        self.num_kv_heads = int(num_kv_heads)

        # Resolve DPCNet branch split: h_a * head_dim + axis_width == hidden_size, axis_width % 16 == 0
        if dpc_heads is None or dpc_axis_width is None:
            if self.hidden_size == 640 and self.head_dim == 64:
                dpc_heads, dpc_axis_width = 8, 128
            elif (self.num_attention_heads % 4) == 0 and (self.hidden_size // 4) % 16 == 0:
                dpc_heads = 3 * self.num_attention_heads // 4
                dpc_axis_width = self.hidden_size // 4
            else:
                dpc_heads = max(1, (3 * self.num_attention_heads) // 4)
                dpc_axis_width = self.hidden_size - dpc_heads * self.head_dim
        assert dpc_heads * self.head_dim + dpc_axis_width == self.hidden_size, (
            f"DPC split mismatch: {dpc_heads}*{self.head_dim} + {dpc_axis_width} != {self.hidden_size}"
        )
        assert dpc_axis_width > 0 and (dpc_axis_width % 16) == 0, (
            f"dpc_axis_width must be positive multiple of 16, got {dpc_axis_width}"
        )
        self.dpc_layers = list(dpc_layers)
        self.dpc_heads = int(dpc_heads)
        self.dpc_axis_width = int(dpc_axis_width)
        self.pkm_capacity = int(pkm_capacity)
        self.pkm_sketch_dim = int(pkm_sketch_dim)
        self.diag_rank = int(diag_rank)
        self.diag_slow_frac = int(diag_slow_frac)
        self.decay_half_max = float(decay_half_max)
        self.decay_half_min = float(decay_half_min)
        self.fast_tc = bool(fast_tc)
        self.trigram_layers = list(trigram_layers)
        self.trigram_window = int(trigram_window)
        self.trigram_cap = float(trigram_cap)
        self.trigram_intra_doc = bool(trigram_intra_doc)

        self.ffn_act = str(ffn_act)
        self.canon_conv = bool(canon_conv)
        self.canon_kernel = int(canon_kernel)
        self.unet_skips = bool(unet_skips)
        self.xsa = bool(xsa)
        self.gated = bool(gated)
        self.intra_doc_mask = bool(intra_doc_mask)
        self.value_residual = bool(value_residual)
        self.lag2 = bool(lag2)
        self.dual_bigrams = bool(dual_bigrams)
        self.dual_pair_p1 = int(dual_pair_p1)
        self.dual_pair_p2 = int(dual_pair_p2)
        self.pair_dim = int(pair_dim)
        self.trigrams = int(trigrams)
        self.trigram_dim = int(trigram_dim)

        self.pointer = int(pointer)
        self.pointer_heads = int(pointer_heads)
        self.pointer_scale = float(pointer_scale)
        self.pointer_null_key = bool(pointer_null_key)
        self.pointer_suffix_feats = bool(pointer_suffix_feats)
        self.suffix_branch = bool(suffix_branch)
        self.z_loss_weight = float(z_loss_weight)
        self.logit_calib = bool(logit_calib)

        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.auto_map = {
            "AutoConfig": "configuration_dpc_kan_picaro.DPCKanPicaroConfig",
            "AutoModelForCausalLM": "modeling_dpc_kan_picaro.DPCKanPicaroForCausalLM",
        }
