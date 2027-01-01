import pytest

from exllamav3.model.moe_mixed import add_layouts, packed_sizes, placement_mask, plan_batches, stage_views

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
