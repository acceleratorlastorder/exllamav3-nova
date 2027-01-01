"""Mistral 5 native layout, router semantics, and heterogeneous expert placement."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from exllamav3 import Config, Model
from exllamav3.modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU, _uniform_resident_order
from exllamav3.modules.block_sparse_mlp_routing import routing_sigmoid_logit

pytestmark = pytest.mark.nogpu


def _config(tmp_path, **overrides):
    cfg = dict(
        architectures = ["MistralLarge5ForCausalLM"], hidden_size = 256,
        intermediate_size = 512, vocab_size = 256, num_attention_heads = 4,
        num_key_value_heads = 1, head_dim = 64, hybrid_layer_pattern = "M-M*E",
        linear_num_key_heads = 4, linear_num_value_heads = 4, linear_num_householder = 3,
        linear_decay_lower_bound = -20.0, index_n_heads = 8, index_head_dim = 64,
        n_routed_experts = 8, num_experts_per_tok = 2, moe_intermediate_size = 256,
        moe_latent_size = 128, router_bias_space = "logit", routed_scaling_factor = 3.16,
        num_nextn_predict_layers = 1,
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg | overrides))
    save_file({"norm.weight": torch.ones(256)}, tmp_path / "model.safetensors")
    return Config.from_directory(str(tmp_path))


def test_native_sublayer_keys(tmp_path):
    config = _config(tmp_path)
    assert set(config.model_classes) == {"text"}
    model = Model.from_config(config)
    assert model.modules[0].key == "tok_embeddings"
    assert model.modules[-1].key == "output"
    dense, single, sparse = model.modules[model.first_block_idx:model.last_kv_module_idx + 1]
    assert dense.attn.q_proj.key == "layers.0.attention.wq"
    assert dense.attn.key_a_log == "layers.0.attention.decay.A_log"
    assert dense.mlp.ups[0].key == "layers.1.ffn.ffn.w1"
    assert dense.mlp_hc.key_retention == "layers.1.ffn_connection.writer.discount.retention_logit"
    assert single.key == "layers.2" and single.mlp is None
    assert sparse.attn.qsa_indexer.wq_b.key == "layers.3.attention.indexer.wq_b"
    assert sparse.mlp.ups[0].key == "layers.3.experts.0.w1"
    assert sparse.mlp.shared_experts.ups[0].key == "layers.3.shared_experts.w1"
    assert sparse.mlp.routing_fn is routing_sigmoid_logit


def test_placement_mask_uses_mixer_sublayer_keys(tmp_path):
    from nova.checks.check_flash import matches_placement
    config = _config(tmp_path)
    bits = [1, 0] * 4
    assert matches_placement({"layers.3": bits}, config, 4)
    assert not matches_placement({"layers.2": bits}, config, 4)
    assert not matches_placement({"layers.3": bits}, config, 5)
    assert not matches_placement({"layers.3": [2, 0] * 4}, config, 4)


def test_invalid_router_mode(tmp_path):
    with pytest.raises(ValueError, match = "router bias space"):
        _config(tmp_path, router_bias_space = "unknown")


@pytest.mark.parametrize("rows", [1, 5])
def test_logit_bias_selects_without_changing_weights(rows):
    cfg = SimpleNamespace(
        gate_tensor = torch.eye(4, dtype = torch.half), gate_tensor_f32 = None,
        num_experts = 4, num_experts_per_tok = 2, routed_scaling_factor = 3.16,
        e_score_correction_bias = torch.tensor([0.0, 0.0, 1.0, 6.0]),
    )
    # Logit-space picks [3,0], while score-space would pick [3,2].
    logits = torch.tensor([[3., 1., 0., -2.]]).repeat(rows, 1)
    ids, weights = routing_sigmoid_logit(rows, cfg, logits.half(), {})
    assert ids.tolist() == [[3, 0]] * rows
    ref = logits[:, [3, 0]].sigmoid()
    ref = ref / ref.sum(-1, keepdim = True) * 3.16
    torch.testing.assert_close(weights, ref.half())


def test_static_split_preserves_rate_pairs():
    # Equal expert byte totals do not guarantee interchangeable projections.
    layouts = [(4, 4), (5, 3), (3, 5), (5, 3), (3, 5), (5, 3)]
    assert _uniform_resident_order(layouts, 3) == [1, 3, 5, 0, 2, 4]
    assert _uniform_resident_order(layouts, 4) is None


@pytest.mark.parametrize("mixed, enabled, flash, deterministic, streamed", [
    (False, False, False, False, True),
    (True, False, True, False, False),
    (True, True, False, False, False),
    (True, True, True, True, False),
    (True, True, True, False, True),
])
def test_expert_streaming(monkeypatch, mixed, enabled, flash, deterministic, streamed):
    monkeypatch.setenv("EXL3_NOVA_FLASH_STREAM", str(int(enabled)))
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    layer = BlockSparseMLP_CPU()
    layer.activation_fn = "clamped_relu2"
    layer.ups = [SimpleNamespace(key = f"up{i}") for i in range(2)]
    layer.downs = [SimpleNamespace(key = f"down{i}") for i in range(2)]
    layer.gated, layer.gates, layer.device = False, [], "cpu"

    def meta(key, optional):
        width = 24 if mixed and key.startswith("down1.") else 32
        return {key: {"n_bytes": 2 * 8 * 8 * width, "shape": [8, 8, width]}}

    def fetch(key, *args, **kwargs):
        assert streamed
        return None if key.endswith(".bias") else torch.ones(1)

    layer.config = SimpleNamespace(stc = SimpleNamespace(get_tensor_meta = meta, get_tensor = fetch))
    if flash:
        layer.config.architecture = "MistralLarge5ForCausalLM"
    layouts = layer._mixed_expert_layouts()
    assert (layouts is not None) == mixed
    hi, ho, dims, aux = layer._cpu_projection_config(0, layouts is not None)
    assert hi == ho == 128
    if not streamed:
        assert dims is None and aux is None
    else:
        assert dims["u"] == (128, 128, 2)
        assert len(aux["svh_d"]) == 2 and aux["bias_u"] is None
        if mixed:
            assert dims["mixed"] == [((128, 128, 2), (128, 128, k)) for k in (2, 1.5)]
        else:
            assert "mixed" not in dims
