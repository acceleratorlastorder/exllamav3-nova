import pytest

from exllamav3.model.moe_mixed import add_layouts, cache_order, packed_sizes, placement_mask, plan_batches, stage_views

pytestmark = pytest.mark.nogpu


def _layouts():
    # Identical total byte sizes with different projection boundaries.
    rates = [(1.0, 2.5), (2.0, 1.5), (2.5, 2.5), (1.0, 2.5),
             (1.5, 1.0), (2.0, 1.5), (1.0, 2.5), (1.5, 1.0)]
    return [((1536, 7168, u), (7168, 1536, d)) for u, d in rates]


def test_alias_handles_follow_existing_worker_layers():
    layers = [{}, {"num_experts": 8}, {}, {"num_experts": 8}]
    add_layouts(layers[1], _layouts())
    add_layouts(layers[3], _layouts()[::-1])
    aliases = stage_views(layers)
    assert len(aliases) == 8
    for source in (1, 3):
        for variant in layers[source]["variants"]:
            layer, ids = aliases[variant["stage_handle"] - len(layers)]
            assert source == layer
            for expert in ids:
                assert ids[variant["stage_map"][expert]] == expert


@pytest.mark.parametrize("slot_mb, limit", [(7, 16), (12, 2), (36, 1), (64, 24)])
def test_no_mixed_strides_in_dma(slot_mb, limit):
    shapes = _layouts()
    spec = {"num_experts": len(shapes)}
    add_layouts(spec, shapes)
    assert len(spec["variants"]) == 4
    assert spec["expert_bytes"] == 2 * 1536 * 7168 * 2.5 / 8
    selected = [0, 1, 2, 4, 5, 6, 7]
    batches, formats = plan_batches(spec["variants"], selected, list(range(8)), slot_mb << 20, limit)
    assert sorted(e for batch in batches for e in batch) == selected
    for batch, variant in zip(batches, formats, strict = True):
        assert 1 <= len(batch) <= limit
        assert len(batch) * variant["expert_bytes"] <= slot_mb << 20
        for e in batch:
            up, down = shapes[e]
            assert variant["proj_bytes"] == packed_sizes({"u": up, "d": down})
            assert variant["proj_dims"]["u"] == up
            assert variant["proj_dims"]["d"] == down


def test_bad_layout_does_not_reach_stager():
    with pytest.raises(ValueError):
        add_layouts({"num_experts": 9}, _layouts())
    spec = {"num_experts": 8}
    add_layouts(spec, _layouts())
    with pytest.raises(ValueError):
        plan_batches(spec["variants"], [0], [1] * 8, 1024, 2)


def test_placement_mask_recovers_original_expert_ids():
    # The single busiest expert is alone in its format. The best
    # compatible pair is in physical slots 1 and 5, original ids 6 and 2.
    counts = [2, 14, 100, 8, 4, 20, 1, 5]
    perm = list(reversed(range(8)))
    assert placement_mask(_layouts(), counts, perm, 2) == [0, 0, 1, 0, 0, 0, 1, 0]
    with pytest.raises(ValueError):
        placement_mask(_layouts(), counts, perm, 4)
    with pytest.raises(ValueError):
        placement_mask(_layouts(), [0] * 8, perm, 2)
    with pytest.raises(ValueError):
        placement_mask(_layouts(), counts, [0] * 8, 2)


def test_placement_tie_breaks_in_checkpoint_order():
    assert placement_mask(_layouts(), [1] * 8, list(reversed(range(8))), 2) == [1, 0, 0, 1, 0, 0, 0, 0]


def test_flash_preset():
    import os
    from nova.checks.check_flash import configure_3090
    from unittest.mock import patch

    with patch.dict(os.environ, {}, clear = True):
        configure_3090()
        assert os.environ["EXL3_NOVA_FLASH_STREAM"] == "1"
        assert os.environ["EXL3_MOE_CPU_TIER"] == "avx2_sk"
        assert 1 <= int(os.environ["EXL3_MOE_CPU_SLOTS"]) <= 8
        assert not any(key in os.environ for key in ("EXL3_MOE_CPU_SPLIT_STATS", "EXL3_NOVA_MTP"))
        assert "EXL3_NOVA_FLASH_RESIDENT" not in os.environ
        configure_3090(adaptive = True)
        assert os.environ["EXL3_NOVA_FLASH_RESIDENT"] == "1"
        assert os.environ["EXL3_NOVA_FLASH_HOT"] == "28"
        assert os.environ["EXL3_NOVA_FLASH_REFRESH"] == "10"
        assert os.environ["EXL3_NOVA_INLINE_CHECKPOINT"] == "1"
        assert not any(key in os.environ for key in ("EXL3_NOVA_FLASH_TUNE", "EXL3_NOVA_FLASH_ROUTE"))

    with patch.dict(os.environ, {}, clear = True):
        configure_3090(turbo = True)
        assert os.environ["EXL3_MOE_STREAM_T"] == "6"
        assert os.environ["EXL3_NOVA_FLASH_HOT"] == "28"
        for key in ("STREAM", "RESIDENT", "TUNE", "ROUTE", "GEMV", "ROWS", "DECODE", "SHORT"):
            assert os.environ["EXL3_NOVA_FLASH_" + key] == "1"
        assert "EXL3_NOVA_FLASH_UNPACK" not in os.environ

    with patch.dict(os.environ, {"EXL3_NOVA_FLASH_SHORT": "0", "EXL3_NOVA_FLASH_UNPACK": "1"}, clear = True):
        configure_3090(turbo = True)
        assert os.environ["EXL3_NOVA_FLASH_SHORT"] == "0"
        assert os.environ["EXL3_NOVA_FLASH_UNPACK"] == "1"


@pytest.mark.parametrize("rows, cutoff", [(1, 6), (15, 6), (16, 3), (79, 3), (80, 4), (159, 4),
                                         (160, 5), (239, 5), (240, 6), (512, 6), (8192, 16)])
def test_short_flash_chunks(rows, cutoff):
    from exllamav3.model.moe_mixed import flash_stream_threshold
    assert flash_stream_threshold(rows, 6, short = True) == cutoff
    if rows < 240:
        assert flash_stream_threshold(rows, 6) == 6
        assert flash_stream_threshold(rows, 2, short = True) == 2


@pytest.mark.parametrize("rows, cutoff", [(1, 6), (511, 6), (1535, 6), (1536, 10), (2047, 10),
                                         (3072, 12), (4095, 12), (6144, 16), (8191, 16)])
def test_flash_stream_threshold(rows, cutoff):
    from exllamav3.model.moe_mixed import flash_stream_threshold
    assert flash_stream_threshold(rows, 6) == cutoff
    assert flash_stream_threshold(511, 5) == 5


@pytest.mark.parametrize("resident, groups", [(1, 4), (4, 2), (7, 1)])
def test_cache_order_never_loses_experts(resident, groups):
    shapes = [(int(16 * u[-1]), int(16 * d[-1])) for u, d in _layouts()]
    order = cache_order(shapes, resident, groups)
    assert sorted(order) == list(range(len(shapes)))
    assert order == cache_order(shapes, resident, groups)
    prefix = [shapes[i] for i in order[:resident]]
    assert prefix == sorted(prefix)
    assert order[resident:] == sorted(order[resident:])
    if resident == 4:
        assert len(set(prefix)) == 2


@pytest.fixture(params = [0, 2])
def prompt_cache(request):
    from types import SimpleNamespace
    import torch
    from exllamav3.modules.nova_flash import PromptCache

    fixed = request.param
    def linear(width):
        return SimpleNamespace(inner = SimpleNamespace(
            trellis = torch.zeros(width, dtype = torch.int16),
            suh = torch.zeros(1), svh = torch.zeros(1)))

    # The first two CPU experts mirror the replaceable GPU slots. They have
    # identical total byte counts but the up/down boundary is different.
    layer = SimpleNamespace(cpu_split_first = fixed + 2, _split_wfirst = fixed,
                            device = "cpu", num_experts = fixed + 6,
                            ups = [None] * fixed + [linear(2), linear(3)],
                            downs = [None] * fixed + [linear(3), linear(2)])
    spec = {"variants": [{"ids": [0, 2, 4], "proj_bytes": (0, 6, 4)},
                         {"ids": [1, 3, 5], "proj_bytes": (0, 6, 4)}]}
    with pytest.raises(ValueError, match = "layouts"):
        PromptCache(layer, spec)
    spec["variants"][0]["proj_bytes"] = (0, 4, 6)
    return layer, PromptCache(layer, spec)


def test_hot_slots_replace_only_compatible_experts(prompt_cache):
    import torch

    layer, cache = prompt_cache
    fixed = cache.offset
    gpu = [99] * fixed + [5, 4]
    cpu = [0, 0, 8, 4, 10, 7]
    # Expert 4 is hot but does not stream. Expert 3 would tie.
    assert cache.plan(gpu, cpu, [[2], [3]]) == {2: 0}
    assert cache.plan(gpu, cpu, [[2, 4], [3, 5]]) == {4: 0, 5: 1}
    aux = {k: torch.arange(6).float().view(6, 1) for k in ("suh_u", "svh_u", "suh_d", "svh_d")}
    packed = torch.arange(5, dtype = torch.int16)
    for slot, expert in ((0, 4), (1, 5), (0, 2), (1, 1), (0, 0)):
        cache.fill(slot, expert, packed, aux)
        cache.publish()
        assert cache.mapping[fixed + expert] == fixed + slot
        assert cache.mapping == cache.device_map.tolist()
        assert len(set(cache.mapping)) == layer.num_experts
        for i in range(6):
            mapped = cache.mapping[fixed + i]
            if mapped >= layer.cpu_split_first:
                assert mapped == layer.cpu_split_first + i
        up, down = cache.linears[slot]
        assert torch.equal(torch.cat((up.trellis, down.trellis)), packed)
        assert up.suh.item() == down.svh.item() == expert
    assert cache.residents == [0, 1]


def test_decode_promotions_use_recent_logical_counts(prompt_cache):
    from types import SimpleNamespace
    import torch

    layer, cache = prompt_cache
    fixed = cache.offset
    # Decode counts stay in router order even when the resident changes.
    # The source must clear both the count floor and the gain threshold.
    assert cache.decode_plan([3, 0, 5, 3, 0, 0]) == []
    assert cache.decode_plan([0, 0, 6, 8, 4, 2]) == [(8, 1, 3), (6, 0, 2)]
    cache.replace(0, 2)
    assert cache.decode_plan([0, 0, 8, 0, 7, 0]) == []
    assert cache.decode_plan([6, 0, 0, 0, 5, 0]) == [(6, 0, 0)]

    # A layer only promotes from pinned chunks, with one event on the
    # shared transfer stream covering all earlier copies for the layer.
    events = []
    def promote(idx, expert, linears):
        assert idx == 0 and expert == 4 and linears == (None, *cache.linears[0])
        events.append(object())
        return events[-1]

    layer.cpu_host = SimpleNamespace(promote_ready = lambda idx, e: e != 3, promote_expert = promote)
    layer.cpu_layer_idx = 0
    layer._split_hist = torch.tensor([99.] * fixed + [0., 0., 0., 9., 7., 0.])
    cache.refresh = 10
    for _ in range(7):
        cache.after_resident(layer, 1)
    assert cache.pending is None
    cache.after_resident(layer, 1)
    assert cache.promotions == 1 and cache.pending is events[0]
    assert cache.residents == [4, 1] and cache.mapping == cache.device_map.tolist()
    assert layer._split_hist[fixed + 4] == 3.5
    cache.pending = None
    cache.after_resident(layer, 512)
    assert not layer._split_hist.any() and cache.steps == 0
