"""Check Nova verification fallbacks and per-stream graph ownership."""
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.modules import nova_verify as verify
from exllamav3.modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU

pytestmark = pytest.mark.nogpu


def layer():
    def linear():
        return NS(quant_type="exl3", inner=NS(bc=object()), lora_a_tensors={})

    shared = type("MLP", (), {})()
    shared.ups, shared.downs, shared.num_slices = [linear()], [linear()], 1
    return NS(
        cpu_host=NS(stream_min_rows=32), routing_fn=verify.routing_ds3,
        num_experts=512, num_experts_per_tok=10, hidden_size=3072, expert_size=768,
        routed_latent_norm=NS(key="latent", skip_mm_embeddings=False),
        shared_experts=shared, shared_gate=None, shared_experts_post_norm=None,
        latent_in=linear(), latent_out=linear(), router_pre_norm=None,
        routed_pre_norm=None, routed_post_norm=None, gated=False,
        config=NS(infer_params=NS(no_reconstruct=False)), is_quantized=True,
        _lora_epoch=verify.lora_epoch.value, _split_spares=0, _experts_lora=False,
        _router_lora_cfg=None,
    )


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: object())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setattr(verify, "_VerifyPlan", lambda *args: NS(pool=args[-1]))

    def get(m, n=3, stream=17, **extra):
        params = {"recurrent_history": True, "export_state_norm_keys": {"final"}}
        params.update(extra)
        return verify.verify_plan(m, params, n, NS(device=0), stream)
    return get


@torch.inference_mode()
def test_warmup_ownership_and_invalidation(plan, monkeypatch):
    m = layer()
    assert plan(m) is None
    saved = plan(m)
    assert saved is not None and saved is plan(m)
    assert plan(m, stream=18) is None
    assert plan(m, n=2) is None
    assert plan(m, n=2).pool is not saved.pool
    second = layer()
    second.cpu_host = m.cpu_host
    assert plan(second) is None
    assert plan(second).pool is saved.pool
    monkeypatch.setattr(verify.g_tensor_cache, "gen", verify.g_tensor_cache.gen + 1)
    assert plan(m) is None
    assert plan(m) is not saved
    monkeypatch.setattr(verify.lora_epoch, "value", m._lora_epoch + 1)
    assert plan(m) is None and plan(m) is None
    m._lora_epoch = verify.lora_epoch.value
    m.latent_in.lora_a_tensors["adapter"] = object()
    assert plan(m) is None and plan(m) is None


@torch.inference_mode()
def test_gate_precision_change_rewarms_plan(plan, monkeypatch):
    m = layer()
    monkeypatch.setattr(verify, "_matmul_precision", lambda: "ieee")
    assert plan(m) is None
    previous = plan(m)
    assert previous is not None
    monkeypatch.setattr(verify, "_matmul_precision", lambda: "tf32")
    assert plan(m) is None
    current = plan(m)
    assert current is not None and current is not previous
    assert current is plan(m)


@torch.inference_mode()
def test_skip_unsupported_calls(plan, monkeypatch):
    m = layer()
    assert plan(m) is None
    saved = plan(m)
    assert saved is not None
    for args in (
        dict(n=1), dict(n=6), dict(n=16), dict(recurrent_history=False),
        dict(reconstruct=True), dict(export_state_norm_keys={"latent"}),
        dict(q_mlp_slice=0), dict(ovr={}), dict(moe_affinity={}),
    ):
        assert plan(m, **args) is None
    with torch.inference_mode(False):
        assert plan(m) is None
    for obj, flag in ((torch.cuda, "is_current_stream_capturing"),
                      (torch, "are_deterministic_algorithms_enabled"),
                      (torch, "is_autocast_enabled")):
        with monkeypatch.context() as change:
            change.setattr(obj, flag, lambda: True)
            assert plan(m) is None
    assert plan(m) is saved


def test_decline_unsupported_layers():
    m = layer()
    assert verify._eligible(m)
    for key, value in (
        ("expert_size", 1536), ("num_experts_per_tok", 8), ("router_pre_norm", object()),
        ("shared_gate", object()), ("_split_spares", 2), ("_experts_lora", True),
        ("_router_lora_cfg", object()), ("shared_experts", None), ("is_quantized", False),
    ):
        assert not verify._eligible(NS(**(vars(m) | {key: value})))
    m.latent_out.forward = lambda x: x
    assert not verify._eligible(m)


def test_copy_collector_updates_captured_projection_input():
    gpu = torch.tensor([[[2., 4.], [5., 7.]]])
    cpu = torch.tensor([[3., 2.], [4., 1.]])
    plan = NS(route=NS(replay=lambda: None), experts=NS(replay=lambda: None),
              project=NS(replay=lambda: plan.out.copy_(gpu)), out=torch.empty_like(gpu),
              n=2, latent=None, selected=None, weights=None, shape=gpu.shape, partial=gpu)
    m = NS(cpu_split_submit=lambda *args: (None, 17),
           cpu_host=NS(submit_collect=lambda pending: cpu if pending == 17 else None))
    m.cpu_split_combine = lambda *args: BlockSparseMLP_CPU.cpu_split_combine(m, *args)
    expected = gpu + cpu
    result = verify._VerifyPlan.run(plan, m, lambda: None)
    assert torch.equal(result, expected)


def test_attention_exception_drains_worker():
    events = []
    graph = lambda name: NS(replay=lambda: events.append(name))
    plan = NS(route=graph("route"), experts=graph("experts"), project=graph("project"),
              n=2, latent=None, selected=None, weights=None, shape=None, partial=None)
    m = NS(cpu_split_submit=lambda *args: (None, "job"),
           cpu_split_combine=lambda dst, data, pending, shape: events.append(pending))

    def fail():
        raise RuntimeError("attention failed")

    with pytest.raises(RuntimeError, match="attention failed"):
        verify._VerifyPlan.run(plan, m, fail)
    assert events == ["route", "job"]
