"""CPU tests for the opt-in verification job sampler and GPU slot allocator."""
from itertools import product
import json
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.modules import nova_tail as tail, nova_verify

pytestmark = pytest.mark.nogpu


def test_read_before_in_place_remap():
    ids = torch.arange(20, dtype=torch.long).view(2, 10)
    sample = tail.Sample()
    steps = []
    graph = lambda name: NS(replay=lambda: steps.append(name))

    def submit(*args):
        ids.fill_(511)
        return None, 9

    mod = NS(_nova_sample=sample, cpu_split_submit=submit, cpu_split_combine=lambda dst, *args: dst)
    plan = NS(route=graph("route"), experts=graph("experts"), project=graph("project"), out=None,
              n=2, latent=None, selected=ids, weights=None, shape=None, partial=None)
    nova_verify._VerifyPlan.run(plan, mod, lambda: None)
    assert steps == ["route", "experts", "project"]
    assert sample.data[0].tolist() == list(range(20)) + [-1] * 30
    sample.record(ids[:1])
    assert sample.used == 1
    sample.used = tail._LIMIT
    sample.record(ids)
    assert sample.data[-1].tolist() == [-1] * 50


def test_estimate_against_scalar_counts():
    rng = torch.Generator().manual_seed(816)
    sample = tail.Sample()
    raw = []
    for i in range(29):
        tokens = 2 + i % 4
        ids = torch.stack([torch.randperm(512, generator=rng)[:10] for _ in range(tokens)])
        ids[1] = ids[0]
        raw.append(ids.flatten().tolist())
        sample.record(ids)
    expected = [0] * 64
    for row in raw:
        for block in range(64):
            cold = [x for x in row if x >= block * 8]
            expected[block] += max(0, len(cold) + 2 * len(set(cold)) - 10)
    assert tail.costs(sample) == expected
    sample.data[0, 0] = 512
    with pytest.raises(ValueError):
        tail.costs(sample)


def test_exact_budget_and_global_minimum():
    names = ["a", "b", "c", "d"]
    rng = torch.Generator().manual_seed(19)
    stats = {name: sorted(torch.randint(1, 50, (512,), generator=rng).tolist(), reverse=True) for name in names}
    # Irregular marginal benefits invalidate a greedy single-block ranking.
    totals = {name: sorted(torch.randint(0, 12000, (64,), generator=rng).tolist(), reverse=True) for name in names}
    selected = tail.allocate(names, stats, 304, (512, totals), 16)
    assert selected == tail.allocate(names[::-1], stats, 304, (512, totals), 16)
    assert sum(selected.values()) == 4 * 304

    def loss(counts):
        return sum(totals[key][n // 8] / 512 + 12.5 * sum(stats[key][n:]) / sum(stats[key])
                   for key, n in zip(names, counts))

    best = min(loss(x) for x in product(range(288, 321, 8), repeat=4) if sum(x) == 4 * 304)
    assert loss([selected[key] for key in names]) == pytest.approx(best)


def test_equal_costs_stay_uniform_and_extreme_costs_respect_bounds():
    keys = [str(i) for i in range(28)]
    stats = {key: [1] * 512 for key in keys}
    costs = {key: [0] * 64 for key in keys}
    assert tail.allocate(keys, stats, 304, (512, costs), 128) == dict.fromkeys(keys, 304)

    for key in keys[:14]:
        costs[key] = [512 * (64 - i) for i in range(64)]
    slots = tail.allocate(keys, stats, 304, (512, costs), 128)
    assert [slots[k] for k in keys] == [432] * 14 + [176] * 14
    assert sum(slots.values()) == 8512


def make_sample(n):
    return NS(used=n, data=torch.arange(50).repeat(n, 1))


def test_complete_cache_contains_only_aggregate_costs(tmp_path, monkeypatch):
    p = tmp_path / "costs.json"
    monkeypatch.setattr(tail, "_path", lambda config: p)
    rows = [NS(key=str(i), config=None, _nova_sample=make_sample(tail._MINIMUM)) for i in range(28)]
    names = [m.key for m in rows]
    tail.save(rows[:-1])
    assert not p.exists()
    rows[-1]._nova_sample.used -= 1
    tail.save(rows)
    assert not p.exists()
    rows[-1]._nova_sample = make_sample(tail._MINIMUM + 1)
    tail.save(rows)
    assert not p.exists()
    rows[-1]._nova_sample = make_sample(tail._MINIMUM)
    tail.save(rows)
    saved = json.loads(p.read_text())
    assert set(saved) == {"version", "jobs", "costs"}
    assert all(m._nova_sample is None for m in rows)
    assert tail.load(None, names) == (tail._MINIMUM, saved["costs"])
    assert tail.load(None, names[:-1]) is None
    for bad in [[], [0] * 63, [False] * 64, [0] * 63 + [1], [10**20] * 64]:
        saved["costs"][names[0]] = bad
        p.write_text(json.dumps(saved))
        assert tail.load(None, names) is None
    p.write_text("not JSON")
    assert tail.load(None, names) is None


def test_failed_write_preserves_previous_file(tmp_path, monkeypatch):
    p = tmp_path / "costs.json"
    p.write_text("prior")
    monkeypatch.setattr(tail, "_path", lambda config: p)
    rows = [NS(key=str(i), config=None, _nova_sample=make_sample(tail._MINIMUM)) for i in range(28)]
    monkeypatch.setattr(tail, "costs", lambda sample: [0] * 64)

    def fail(*args):
        raise OSError("no space")

    monkeypatch.setattr(tail.os, "replace", fail)
    tail.save(rows)
    assert p.read_text() == "prior" and list(tmp_path.iterdir()) == [p]
    assert all(m._nova_sample is not None for m in rows)
