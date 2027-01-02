from transformers import PretrainedConfig


class DPCNetHybridConfig(PretrainedConfig):
    model_type = "dpcnet_hybrid"

    def __init__(
        self,
        vocab_size=16384,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=1536,
        attn_layers=(5, 10),
        pkm_capacity=816,
        pkm_sketch_dim=32,
        max_position_embeddings=1000,
        rope_theta=10000.0,
        rms_norm_eps=None,
        mixer_norm_eps=1e-6,
        fast_tc=True,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=1,
        **kwargs,
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.attn_layers = list(attn_layers)
        self.pkm_capacity = pkm_capacity
        self.pkm_sketch_dim = pkm_sketch_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.mixer_norm_eps = mixer_norm_eps
        self.fast_tc = fast_tc
        self.auto_map = {
            "AutoConfig": "configuration_dpcnet.DPCNetHybridConfig",
            "AutoModelForCausalLM": "modeling_dpcnet.DPCNetHybridForCausalLM",
        }
