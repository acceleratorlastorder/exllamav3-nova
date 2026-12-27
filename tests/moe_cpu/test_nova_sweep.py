"""A ranked sweep must be safe from the generator's queue-drained hook."""
from types import SimpleNamespace

import pytest
import torch
from exllamav3.modules import block_sparse_mlp_cpu as cpu

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("eligible", [True, False])
def test_ranked_sweep_or_fallback(monkeypatch, eligible):
    monkeypatch.setattr(cpu, "_rank", True)
    monkeypatch.setenv("EXL3_MOE_CPU_SWAP_MAX", "1")
    monkeypatch.delenv("EXL3_MOE_CPU_SWAP_VERIFY", raising=False)
    monkeypatch.delenv("EXL3_MOE_CPU_SWAP_DEBUG", raising=False)
    with torch.inference_mode():
        slots = torch.arange(4)
        hits = torch.tensor([0., 1., 40., 20.])
    calls = []

    def swap(cold, hot, table):
        assert torch.is_inference_mode_enabled()
        calls.append((cold, hot))
        table[cold], table[hot] = table[hot].clone(), table[cold].clone()
        return True

    def fallback(budget):
        calls.append(budget)
        return 0

    layer = SimpleNamespace(device=None, _split_sweep_layer_reset=lambda: None,
                            _split_sweep_layer=fallback, _split_map=slots, _split_hist=hits)
    if eligible:
        layer.num_experts, layer.cpu_split_first = 4, 2
        layer._split_spares, layer._split_swap_experts = 0, swap
    params = SimpleNamespace(moe_cpu_swap_pending=True, moe_cpu_swap_modules=[layer])
    cpu.run_pending_swap_sweeps(params)
    assert not params.moe_cpu_swap_pending
    if eligible:
        assert calls == [(0, 2)]
        assert slots.tolist() == [2, 1, 0, 3]
        assert hits.tolist() == [0, 0.5, 20, 10]
    else:
        assert calls == [1]
        assert slots.tolist() == [0, 1, 2, 3]
