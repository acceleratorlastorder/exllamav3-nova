"""Compare the opt-in CUDA path to token-by-token DS3 routing."""
import pytest
import torch
import exllamav3.modules.block_sparse_mlp_routing as routing


def test_nova_router(device, monkeypatch):
    if torch.version.hip is not None or torch.cuda.get_device_capability(device) != (8, 6):
        pytest.skip("SM86 only")
    monkeypatch.setattr(routing, "_nova_router", True)
    torch.manual_seed(3090)
    def half(*shape):
        return torch.randn(shape, dtype=torch.half, device=device)
    cfg = routing.RoutingCFG(
        gate_tensor=half(3072, 512), gate_tensor_t=None, num_experts=512, num_experts_per_tok=10,
        router_logits_bsz1=half(1, 512), routing_weights_bsz1=half(1, 10),
        selected_experts_bsz1=torch.empty((1, 10), dtype=torch.long, device=device),
        e_score_correction_bias=half(512), e_score_bias_h=None,
        routed_scaling_factor=3.16, n_group=1, topk_group=1, per_expert_scale=None,
    )
    inputs = half(17, 3072)
    answers = []
    for row in inputs:
        ids, weights = routing.routing_ds3(1, cfg, row[None], {})
        answers.append((ids.clone(), weights.clone()))
    for size in range(2, 17):
        selected = routing.routing_ds3(size, cfg, inputs[:size], {})
        assert cfg.gate_tensor_f32 is None
        for j, actual in enumerate(selected):
            assert torch.equal(actual, torch.cat([a[j] for a in answers[:size]]))
    for size, params in [(17, {}), (3, {"prefill": True}), (3, {"use_lora": True}), (3, {"backend": None})]:
        cfg.gate_tensor_f32 = None
        routing.routing_ds3(size, cfg, inputs[:size], params)
        assert cfg.gate_tensor_f32 is not None
    monkeypatch.setattr(routing, "_nova_router", False)
    cfg.gate_tensor_f32 = None
    routing.routing_ds3(2, cfg, inputs[:2], {})
    assert cfg.gate_tensor_f32 is not None
