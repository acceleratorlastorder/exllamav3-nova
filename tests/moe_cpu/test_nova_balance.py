"""Budget conservation, checkpoint eligibility and lifetime of the Nova split plan."""
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.model.model import Model
from exllamav3.model.moe_cpu_host import MoeCpuHost
from exllamav3.modules import block_sparse_mlp_cpu as cpu, nova_balance as balance

pytestmark = pytest.mark.nogpu


def test_blocks_follow_marginal_probability_and_respect_total():
    # The busy layer uses many experts. The other layer rarely leaves its hot set.
    wide = [1] * 512
    narrow = [128] * 96 + [0] * 416
    stats = {"wide": wide, "narrow": narrow}
    plan = balance.allocate(list(stats), stats, 304)
    assert plan == {"wide": 432, "narrow": 176}
    assert sum(plan.values()) == 608
    assert balance.allocate(["narrow", "wide"], stats, 304) == plan
    assert stats["narrow"] == narrow


def test_flat_rows_and_frequency_scale_do_not_bias_ties():
    keys = ["z", "a", "m"]
    stats = {k: [scale] * 512 for k, scale in zip(keys, (7, 1, 1000))}
    assert balance.allocate(keys, stats, 304) == dict.fromkeys(keys, 304)
    assert balance.allocate(keys, stats, 129) is None
    assert balance.allocate(keys, stats, 384) is None


def test_budget_optimality_for_two_arbitrary_layers():
    a = [(i * 53) % 19 for i in range(512)]
    b = [(i * 17) % 113 for i in range(512)]
    stats = {"x": a[:], "y": b[:]}
    plan = balance.allocate(["x", "y"], stats, 304)
    def score(n):
        return (sum(sorted(a, reverse=True)[:n]) / sum(a)
                + sum(sorted(b, reverse=True)[:608 - n]) / sum(b))
    assert plan["x"] + plan["y"] == 608
    assert score(plan["x"]) == max(score(n) for n in range(176, 433, 8))
    assert (stats["x"], stats["y"]) == (a, b)


def test_reject_partial_or_corrupt_history_as_a_whole():
    good = [4] * 512
    for bad in (None, [], [0] * 512, [1] * 511, [0.25] * 512, "x" * 512,
                *([v] + good[1:] for v in (-1, True, "1", None, float("inf"), float("nan"), 10**80))):
        assert balance.allocate(["a", "b"], {"a": good, "b": bad}, 304) is None
    assert balance.allocate(["a", "b"], {"a": good}, 304) is None
    assert balance.allocate(["a", "a"], {"a": good}, 304) is None
    assert balance.allocate([], {}, 304) is None


def test_equal_bytes_required_for_every_projection():
    table = {}
    def group(name, k, n):
        layers = []
        for i in range(512):
            key = f"{name}.{i}"
            layers.append(NS(key=key))
            for field, dims, dtype in (("suh", [k], torch.float16), ("svh", [n], torch.float16),
                                       ("mul1", [], torch.int32), ("trellis", [k // 16, n // 16, 32], torch.int16)):
                table[f"{key}.{field}"] = dict(shape=dims, dtype=str(dtype))
        return layers

    m = NS(key="layer", config=NS(stc=NS(list_tensors=lambda key: table)),
           ups=group("up", 768, 4096), downs=group("down", 4096, 768))
    assert balance._uniform_tensors(m)
    table["down.511.trellis"]["shape"][2] = 48
    assert not balance._uniform_tensors(m)
    table["down.511.trellis"]["shape"][2] = 32
    table["up.73.suh"]["dtype"] = "torch.float32"
    assert not balance._uniform_tensors(m)
    table["up.73.suh"]["dtype"] = "torch.float16"
    table["up.0.bias"] = {}
    assert not balance._uniform_tensors(m)
    del table["down.511.mul1"]
    assert not balance._uniform_tensors(m)


@pytest.fixture
def trunk(monkeypatch):
    monkeypatch.setenv("EXL3_NOVA_BALANCE", "1")
    for name in ("NOVA_VERIFY", "NEMO_FUSED_DECODE", "NEMO_RANKED_SWAP", "NEMO_BOUNDARY_SWAP",
                 "NEMO_OVERLAP", "GRAPHS", "MOE_CPU_SWAP"):
        monkeypatch.setenv("EXL3_" + name, "1")
    for name in ("MOE_CPU_PROMOTE", "MOE_CPU_SPLIT_LAYERS", "NOVA_LONG_RUN"):
        monkeypatch.setenv("EXL3_" + name, "0")
    monkeypatch.delenv("EXL3_MOE_CPU_SPLIT_STATS", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i: 0)
    monkeypatch.setattr(balance, "_uniform_tensors", lambda m: True)

    class Trunk(list):
        caps = {}
        config = type("NemoChonkConfig", (), {})()
        config.infer_params = NS(moe_cpu_split=208)
        modules = []
        def _shutdown_idle_moe_cpu_host(self):
            pass

    t = Trunk()
    stats = {}
    for i in range(28):
        m = cpu.BlockSparseMLP_CPU()
        m.key, m.config = str(i), t.config
        m.ups = m.downs = [None] * 512
        m.cpu_split_first = m.routing_first = m.tid2eid_key = None
        m.gated, m.activation_fn = False, "clamped_relu2"
        m.num_experts, m.num_local_experts, m.num_experts_per_tok = 512, 512, 10
        t.append(m)
        stats[m.key] = [1] * 512 if i % 2 else [20] * 128 + [0] * 384
    monkeypatch.setattr(cpu, "_expert_stats_load", lambda *args: stats)
    return t, stats


def test_all_or_none_and_frozen_counts(trunk, monkeypatch):
    model, stats = trunk
    monkeypatch.setattr(balance, "_uniform_tensors", lambda m: m is not model[-1])
    assert not balance.prepare(model, 208)
    assert not any(hasattr(m, "_nova_balance") for m in model)
    monkeypatch.setattr(balance, "_uniform_tensors", lambda m: True)
    model[-1].gated = True
    assert not balance.prepare(model, 208)
    model[-1].gated = False
    old = stats.pop("27")
    assert not balance.prepare(model, 208)
    stats["27"] = old
    assert balance.prepare(model, 208) == model
    stats["27"] = [0] * 512
    assert model[-1]._nova_balance == (80, old)
    assert sum(m._nova_balance[0] for m in model) == 208 * 28


def test_do_not_override_other_placement_modes(trunk, monkeypatch):
    model, _ = trunk
    for key, value in (("NOVA_VERIFY", "0"), ("NOVA_LONG_RUN", "1"), ("NEMO_FUSED_DECODE", "0"),
                       ("NEMO_OVERLAP", "0"), ("NEMO_BOUNDARY_SWAP", "0"), ("NEMO_RANKED_SWAP", "0"),
                       ("GRAPHS", "0"), ("MOE_CPU_PROMOTE", "4"), ("MOE_CPU_SWAP", "0"),
                       ("MOE_CPU_SPLIT_LAYERS", "4"), ("MOE_CPU_SPLIT_STATS", "custom")):
        with monkeypatch.context() as patch:
            patch.setenv("EXL3_" + key, value)
            assert not balance.prepare(model, 208)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "device_count", lambda: 2)
        assert not balance.prepare(model, 208)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
        assert not balance.prepare(model, 208)
    model.config.infer_params.moe_cpu_component = "draft"
    assert not balance.prepare(model, 208)
    assert not any(hasattr(m, "_nova_balance") for m in model)


def test_opt_in_and_cleanup_after_interrupted_load(trunk, monkeypatch):
    model, _ = trunk
    monkeypatch.setattr(MoeCpuHost, "for_config", lambda config: NS(_spawn=lambda: None))

    class StopLoad(Exception):
        pass

    seen = []
    def check(*args):
        seen.append(sum(hasattr(m, "_nova_balance") for m in model))
        raise StopLoad()

    model._load_single = check
    monkeypatch.delenv("EXL3_NOVA_BALANCE", raising=False)
    for value in ("", "1", "0"):
        if value:
            monkeypatch.setenv("EXL3_NOVA_BALANCE", value)
        with pytest.raises(StopLoad):
            list(Model.load_gen(model, device="cuda:0"))
        assert not any(hasattr(m, "_nova_balance") for m in model)
    assert seen == [0, 28, 0]


def test_calibration_requires_explicit_request_and_valid_split(trunk, monkeypatch, tmp_path):
    from exllamav3.modules import nova_tail

    model, _ = trunk
    monkeypatch.setattr(nova_tail, "_path", lambda config: tmp_path / "curve.json")
    monkeypatch.setenv("EXL3_NOVA_BALANCE", "1")
    assert balance.prepare(model, 208)
    original = [m._nova_balance for m in model]
    assert all(len(p) == 2 for p in original)
    monkeypatch.setenv("EXL3_NOVA_BALANCE", "tail")
    assert balance.prepare(model, 207)
    assert all(len(m._nova_balance) == 2 for m in model)
    assert balance.prepare(model, 208)
    assert all(isinstance(m._nova_balance[2], nova_tail.Sample) for m in model)
    assert [m._nova_balance[:2] for m in model] == original
    assert len({id(m._nova_balance[2]) for m in model}) == 28
    for m in model:
        assert m._nova_balance[2].data is None
    curves = {m.key: [1000] * 38 + [0] * 26 for m in model}
    monkeypatch.setattr(nova_tail, "load", lambda *_: (512, curves))
    assert balance.prepare(model, 208)
    assert all(len(m._nova_balance) == 2 for m in model)
    assert sum(m._nova_balance[0] for m in model) == 28 * 208
    assert all(m._nova_balance[1] is prev[1] for m, prev in zip(model, original))
