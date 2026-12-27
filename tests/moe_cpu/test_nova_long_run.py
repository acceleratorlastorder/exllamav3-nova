"""Regression checks for the opt-in long-run policy adapted from upstream PR 847."""
from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules import block_sparse_mlp_cpu as cpu

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse=True)
def clean_switches(monkeypatch):
    for key in ("HYST", "FLOOR", "DEBUG", "VERIFY"):
        monkeypatch.delenv("EXL3_MOE_CPU_SWAP_" + key, raising=False)


class Layer:
    def __init__(self, recent, prior=None):
        self.num_experts, self.cpu_split_first = len(recent), len(recent) // 2
        self._split_map = torch.arange(len(recent))
        self._split_hist = torch.tensor(recent, dtype=torch.float)
        self._nova_profile = cpu._RoutingProfile(prior or [0.] * len(recent))
        self.exchanges = []

    def _split_swap_experts(self, cold, hot, slots):
        assert slots[cold] < self.cpu_split_first <= slots[hot]
        slots[cold], slots[hot] = int(slots[hot]), int(slots[cold])
        self.exchanges.append((cold, hot))
        return True


def test_noise_margin():
    layers = [Layer([1] * 8 + [5] * 8), Layer([20] * 8 + [100] * 8)]
    assert cpu._ranked_sweep(layers, 96) == 8
    assert not layers[0].exchanges
    assert len(layers[1].exchanges) == 8


def test_no_recent_routes():
    layer = Layer([0] * 16, [50] * 16)
    assert cpu._ranked_sweep([layer], 96) == 0
    assert layer._nova_profile.snapshot(layer._split_hist) == [49.5] * 16


def test_prior_prevents_transient_replacement():
    prior, recent = [1000.] * 16, [100.] * 16
    prior[0], prior[12] = 5000., 200.
    recent[0], recent[12] = 20., 250.
    cold, seeded = Layer(recent), Layer(recent, prior)
    assert cpu._ranked_sweep([cold, seeded], 96) == 1
    assert cold.exchanges == [(0, 12)]
    assert seeded.exchanges == []


def test_global_budget_and_decay():
    layers = [Layer([5, 50, 50, hot]) for hot in (200, 900, 800)]
    assert cpu._ranked_sweep(layers, 2) == 2
    assert [m.exchanges for m in layers] == [[], [(0, 3)], [(0, 3)]]
    for layer in layers:
        assert layer._split_hist[0] == 2.5
        assert layer._nova_profile.long[0] == 5


def test_save_counts_once_in_checkpoint_order(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu, "EXPERT_STATS_DIR", str(tmp_path))
    m = Layer([2, 4, 90, 8], [44, 33, 22, 11])
    m.config, m.key = SimpleNamespace(directory=str(tmp_path)), "layer"
    m._split_perm = [2, 0, 3, 1]
    m._split_step_count = cpu._STATS_MIN_STEPS
    ip = SimpleNamespace(moe_cpu_swap_modules=[m])
    initial = torch.tensor([44., 33., 22., 11.])
    expected = 0.99 * initial + m._split_hist
    assert cpu._ranked_sweep([m], 96) == 1
    m._split_hist.add_(10.)
    for _ in range(2):
        cpu.save_expert_stats(ip)
        saved = cpu._expert_stats_load(m.config, 4, True)[m.key]
        assert [saved[i] for i in m._split_perm] == pytest.approx((expected + 10).tolist())
        assert cpu._expert_stats_load(m.config, 4) == {}
    cpu._ranked_sweep([m], 96)
    assert torch.allclose(m._nova_profile.long, 0.99 * expected + 10)


def test_scope(monkeypatch):
    cfg = type("NemoChonkConfig", (), {})()
    cfg.infer_params = SimpleNamespace(moe_cpu_component="text")
    layer = SimpleNamespace(config=cfg, _split_dynamic=True, _split_spares=0)
    monkeypatch.setattr(cpu, "_rank", True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setenv("EXL3_NEMO_BOUNDARY_SWAP", "1")
    monkeypatch.setattr(cpu, "_long_run", False)
    assert not cpu._use_long_run(layer)
    monkeypatch.setattr(cpu, "_long_run", True)
    assert cpu._use_long_run(layer)
    with monkeypatch.context() as patch:
        patch.delenv("EXL3_NEMO_BOUNDARY_SWAP", raising=False)
        assert not cpu._use_long_run(layer)
        patch.setenv("EXL3_NEMO_BOUNDARY_SWAP", "0")
        assert not cpu._use_long_run(layer)
    for obj, attr, value in [(layer, "_split_dynamic", False), (layer, "_split_spares", 4),
                            (cfg.infer_params, "moe_cpu_component", "draft"),
                            (layer, "config", SimpleNamespace()), (cpu, "_rank", False),
                            (torch, "are_deterministic_algorithms_enabled", lambda: True)]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, value)
            assert not cpu._use_long_run(layer)


def test_recent_path_and_long_path_keep_separate_files(monkeypatch, tmp_path):
    monkeypatch.setattr(cpu, "EXPERT_STATS_DIR", str(tmp_path))
    a = Layer([15, 4, 40, 3], [81, 9, 7, 3])
    b = Layer([40, 29, 23, 8])
    b._nova_profile = None
    for m in (a, b):
        m.config = SimpleNamespace(directory=str(tmp_path))
        m._split_step_count = cpu._STATS_MIN_STEPS
        m._split_perm = None
    a.key, b.key = "text", "draft"
    cpu.save_expert_stats(SimpleNamespace(moe_cpu_swap_modules=[a, b]))
    assert cpu._expert_stats_load(a.config, 4, True) == {"text": [96, 13, 47, 6]}
    assert cpu._expert_stats_load(a.config, 4) == {"draft": [40, 29, 23, 8]}


def test_repeated_sweeps_follow_router_ids():
    # The first swap places router ID 2 in slot 0. The next swap must return
    # router ID 0 to the GPU despite the initial permutation of physical slots.
    layer = Layer([0, 100, 500, 0])
    assert cpu._ranked_sweep([layer], 1) == 1
    assert layer._split_map.tolist() == [2, 1, 0, 3]
    layer._split_hist.add_(torch.tensor([1500, 1400, 0, 0]))
    assert cpu._ranked_sweep([layer], 1) == 1
    assert layer.exchanges == [(0, 2), (2, 0)]
    assert layer._nova_profile.long.tolist() == pytest.approx([1500, 1499, 495, 0])
    assert layer._split_map.tolist() == [0, 1, 2, 3]
