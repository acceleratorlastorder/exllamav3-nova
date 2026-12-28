"""Optional calibration for bursty CPU routing in NemoChonk verification.

Only layer-level costs at a range of possible allocations survive a reload.
"""
import json
import os
from pathlib import Path
import tempfile

_LIMIT = 2048
_MINIMUM = 512
_EXPERTS = 512
_STEP = 8
_VERSION = 1


class Sample:
    """Bounded device buffer of logical ranks, shared by all verification widths."""

    def __init__(self):
        self.data = None
        self.used = 0

    def record(self, selected):
        if self.used >= _LIMIT or selected.numel() not in (20, 30, 40, 50):
            return
        if self.data is None:
            self.data = selected.new_full((_LIMIT, 50), -1)
        self.data[self.used, :selected.numel()].copy_(selected.view(-1))
        self.used += 1


def costs(sample):
    """Sum the exposed CPU work at each possible 8-slot boundary."""
    import numpy as np

    ranks = sample.data[:sample.used].cpu().numpy()
    if ranks.min() < -1 or ranks.max() >= _EXPERTS:
        raise ValueError("Unexpected expert rank")
    a = np.sort(ranks, axis=1)

    # Group by job and rank block. A repeated expert has more activations
    # but shares its packed weights with other tokens in the same job.
    groups = _EXPERTS // _STEP
    unique = np.ones_like(a, dtype=bool)
    unique[:, 1:] = a[:, 1:] != a[:, :-1]
    valid = a >= 0
    index = a // _STEP + np.arange(len(a))[:, None] * groups

    def remaining(mask):
        bins = np.bincount(index[mask], minlength=len(a) * groups).reshape(len(a), groups)
        return bins[:, ::-1].cumsum(axis=1)[:, ::-1]

    hits = remaining(valid)
    different = remaining(valid & unique)
    # Roughly 3.3 distinct cold experts fit under the shared GPU projection
    # on the reference machine. Charge one unit for an extra row and three
    # for the first row. The estimate is in work units, not elapsed time.
    return np.maximum(hits + 2 * different - 10, 0).sum(axis=0).tolist()


def _path(config):
    from .block_sparse_mlp_cpu import _expert_stats_path

    path = Path(_expert_stats_path(config, _EXPERTS))
    return path.parent / "nova-tail" / path.name


def save(reg):
    """Publish a complete calibration atomically on the normal stats save path."""
    layers = [m for m in reg if getattr(m, "_nova_sample", None) is not None]
    if len(layers) != 28 or len({m.key for m in layers}) != len(layers):
        return
    n = min(m._nova_sample.used for m in layers)
    if n < _MINIMUM or any(m._nova_sample.used != n for m in layers):
        return
    tmp = None
    try:
        totals = {m.key: costs(m._nova_sample) for m in layers}
        path = _path(layers[0].config)
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
            tmp = f.name
            json.dump(dict(version=_VERSION, jobs=n, costs=totals), f)
        os.replace(tmp, path)
        tmp = None
        for m in layers:
            m._nova_sample = None
        print(f"Nova SM86 | saved CPU cost curves for {n} jobs per layer", flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Nova SM86 | could not save CPU cost curves ({type(exc).__name__})")
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load(config, keys):
    try:
        with _path(config).open() as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(obj, dict) or type(obj.get("version")) is not int or obj["version"] != _VERSION:
        return None
    n, totals = obj.get("jobs"), obj.get("costs")
    if type(n) is not int or not _MINIMUM <= n <= _LIMIT or not isinstance(totals, dict):
        return None
    if set(totals) != set(keys):
        return None
    for row in totals.values():
        if (not isinstance(row, list) or len(row) != _EXPERTS // _STEP
                or any(type(x) is not int or not 0 <= x <= 140 * n for x in row)
                or any(x < y for x, y in zip(row, row[1:]))):
            return None
    return n, totals


def allocate(keys, stats, resident, calibration, spread):
    """Minimize estimated exposed work under a fixed budget. Inputs are validated by the caller."""
    n, totals = calibration
    low = resident - spread
    assert low % _STEP == 0 and spread % _STEP == 0
    quota = len(keys) * (spread // _STEP)
    span = 2 * spread // _STEP
    # Sampled benefit need not decrease from one block to the next. Keep
    # the cheapest prefix for each possible number of blocks used so far.
    best = {0: (0.0, 0, ())}
    ordered = sorted(keys)
    for i, key in enumerate(ordered):
        ranked = sorted(stats[key], reverse=True)
        total = sum(ranked)
        costs = []
        for j in range(span + 1):
            slots = low + j * _STEP
            # Retain a small cost for expected misses on a new workload.
            prior = 12.5 * sum(ranked[slots:]) / total
            costs.append((totals[key][slots // _STEP] / n + prior, (slots - resident) ** 2, slots))
        nxt = {}
        minimum = quota - span * (len(keys) - i - 1)
        for used, (base, penalty, prefix) in best.items():
            for j in range(max(0, minimum - used), min(span, quota - used) + 1):
                cost, delta, slots = costs[j]
                option = base + cost, penalty + delta, prefix + (slots,)
                if used + j not in nxt or option < nxt[used + j]:
                    nxt[used + j] = option
        best = nxt
    return dict(zip(ordered, best[quota][2]))
