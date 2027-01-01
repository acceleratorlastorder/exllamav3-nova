"""Mistral 5 text checkpoints in Mistral's native sublayer layout."""

from ..model.config import Config, no_default
from .nemochonk import NemoChonkModel, parse_hybrid_layer_pattern


class MistralLarge5Config(Config):
    arch_string = "MistralLarge5ForCausalLM"
    native_layout = True

    def __init__(self, directory: str, **kwargs):
        # The separate MXFP4 MTP file uses a different layout from the HF drafter.
        super().__init__(directory, {"text": MistralLarge5Model}, **kwargs)
        read = self.read_cfg
        self.hidden_size = read(int, "hidden_size", no_default)
        self.intermediate_size = read(int, "intermediate_size", no_default)
        self.num_q_heads = read(int, "num_attention_heads", no_default)
        self.num_kv_heads = read(int, "num_key_value_heads", 1)
        self.head_dim = read(int, "head_dim", 256)
        self.rms_norm_eps = read(float, "rms_norm_eps", 1e-5)
        self.tie_word_embeddings = read(bool, "tie_word_embeddings", False)
        self.hybrid_layer_pattern = read(str, "hybrid_layer_pattern", no_default)
        self.layer_specs = parse_hybrid_layer_pattern(self.hybrid_layer_pattern)
        self.num_hidden_layers = len(self.layer_specs)
        self.squared_relu_tanh_clamp_scale = read(float, "activation_tanh_clamp_scale", 16.0)
        self.wide_residual_num_streams = read(int, "num_residual_streams", 3)
        self.wide_residual_max_forget = read(float, "wide_residual_max_forget", 0.1)

        self.gdp_n_qk_heads = read(int, "linear_num_key_heads", no_default)
        self.gdp_n_v_heads = read(int, "linear_num_value_heads", no_default)
        if self.gdp_n_qk_heads != self.gdp_n_v_heads:
            raise ValueError("Mistral 5 requires equal GDP key and value head counts")
        self.gdp_qk_head_dim = read(int, "linear_key_head_dim", 128)
        self.gdp_v_head_dim = read(int, "linear_value_head_dim", 64)
        self.gdp_conv_kernel_size = read(int, "linear_conv_kernel_dim", 4)
        self.gdp_num_householder = read(int, "linear_num_householder", 3)
        self.gdp_decay_lower_bound = read(float, "linear_decay_lower_bound", None)
        self.dsa_topk = read(int, "index_topk", 2048)
        self.dsa_n_heads = read(int, "index_n_heads", no_default)
        self.dsa_head_dim = read(int, "index_head_dim", 128)
        self.dsa_norm_eps = read(float, "indexer_norm_eps", 1e-6)

        self.moe_num_experts = read(int, "n_routed_experts", no_default)
        self.moe_num_experts_per_tok = read(int, "num_experts_per_tok", no_default)
        self.moe_routed_scale = read(float, "routed_scaling_factor", 1.0)
        self.moe_expert_hidden_dim = read(int, "moe_intermediate_size", no_default)
        self.moe_num_shared_experts = read(int, "n_shared_experts", 1)
        self.moe_expert_latent_dim = read(int, "moe_latent_size", no_default)
        self.moe_expert_latent_rms_norm = True
        self.moe_router_bias_space = read(str, "router_bias_space", "logit")
        if self.moe_router_bias_space not in ("logit", "score"):
            raise ValueError(f"Unknown Mistral 5 router bias space: {self.moe_router_bias_space}")
        if not read(bool, "shortcut_moe_pos1", True):
            raise ValueError("Only Mistral 5 shortcut MoE at position 1 is supported")
        self.mtp_num_hidden_layers = 0
        self.vision = self.vision_pp = None


class MistralLarge5Model(NemoChonkModel):
    config_class = MistralLarge5Config
