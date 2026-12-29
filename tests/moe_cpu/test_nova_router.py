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


def test_nova_prefill_gate(device, monkeypatch):
    if torch.version.hip is not None or torch.cuda.get_device_capability(device) != (8, 6):
        pytest.skip("SM86 only")
    # With dyadic inputs all intermediate sums are exact in FP32, independent
    # of the reduction order. Check the actual kernel's expert IDs and weights.
    rng = torch.Generator(device=device).manual_seed(3090)
    def grid(*shape):
        return torch.randint(-2, 3, shape, device=device, generator=rng, dtype=torch.int32).half() / 16
    cfg = routing.RoutingCFG(
        gate_tensor=grid(3072, 512), gate_tensor_t=None, num_experts=512, num_experts_per_tok=10,
        router_logits_bsz1=grid(1, 512), routing_weights_bsz1=grid(1, 10),
        selected_experts_bsz1=torch.empty((1, 10), dtype=torch.long, device=device),
        e_score_correction_bias=grid(512), e_score_bias_h=None,
        routed_scaling_factor=3.16, n_group=1, topk_group=1, per_expert_scale=None,
    )
    y = grid(4096, 3072)
    monkeypatch.setattr(routing, "_nova_prefill_gate", False)
    reference = routing.routing_ds3(len(y), cfg, y, {})
    assert cfg.gate_tensor_f32 is not None
    cfg.gate_tensor_f32 = None
    monkeypatch.setattr(routing, "_nova_prefill_gate", True)
    actual = routing.routing_ds3(len(y), cfg, y, {})
    assert cfg.gate_tensor_f32 is None
    for expected, observed in zip(reference, actual):
        assert torch.equal(expected, observed)
    for params in ({"backend": None}, {"use_lora": True}, {"capture": True},
                   {"capture_sens": True}, {"autosplit_measure": True}):
        assert not routing._use_nova_prefill_gate(len(y), cfg, y, params)
    for other in (y[:-1], y.T.contiguous().T, y.float(), y[:, :-1]):
        assert not routing._use_nova_prefill_gate(len(other), cfg, other, {})
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    routing.routing_ds3(len(y), cfg, y, {})
    assert cfg.gate_tensor_f32 is not None
