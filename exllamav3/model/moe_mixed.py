"""Batch packed experts by projection layout for the fixed-stride transfer ring."""
from __future__ import annotations

from collections import defaultdict


def flash_stream_threshold(rows, default, *, short = False):
    """Keep more low-count experts on the 5950X as a prefill chunk grows."""
    # Short chunks have few hits per expert. Start the DMA ring sooner to
    # avoid leaving most of the work on the CPU. Respect lower user cutoffs.
    if short and 16 <= rows < 240:
        return min(default, 3 + rows // 80)
    if rows < 1536:
        return default
    if rows < 3072:
        return 10
    if rows < 6144:
        return 12
    return 16


def packed_sizes(pd):
    def size(name):
        if not pd.get(name):
            return 0
        k, n, bits = pd[name]
        return (k // 16) * (n // 16) * int(16 * bits) * 2
    return tuple(size(p) for p in ("g", "u", "d"))


def add_layouts(spec, dims):
    """Keep global worker ids for routing. The legacy native stager computes
    offsets using expert zero, so it needs a homogeneous view for each shape."""
    groups = defaultdict(list)
    if len(dims) != spec["num_experts"]:
        raise ValueError("Missing mixed expert layouts")
    for index, pair in enumerate(dims):
        groups[pair].append(index)
    variants = []
    for (up, down), ids in groups.items():
        pd = dict(g = None, u = up, d = down)
        sizes = packed_sizes(pd)
        variants.append(dict(proj_dims = pd, proj_bytes = sizes, expert_bytes = sum(sizes),
                             ids = ids, stage_map = {e: i for i, e in enumerate(ids)}))
    # Keep a conservative size for eligibility checks and autosplit accounting.
    largest = max(variants, key = lambda v: v["expert_bytes"])
    spec.update(proj_dims = largest["proj_dims"], proj_bytes = largest["proj_bytes"],
                expert_bytes = largest["expert_bytes"], variants = variants)


def stage_views(specs):
    """The worker registers alias handles only after all ordinary layers exist."""
    views = []
    for layer, spec in enumerate(specs):
        for variant in spec.get("variants", ()):
            variant["stage_handle"] = len(specs) + len(views)
            views.append((layer, variant["ids"]))
    return views


def plan_batches(variants, streamed, counts, slot_size, max_experts):
    """Return physical expert ids, and one matching byte layout per batch."""
    wanted = set(streamed)
    batches, formats = [], []
    for variant in variants:
        capacity = min(max_experts, slot_size // variant["expert_bytes"])
        if capacity < 1:
            raise ValueError("Weight slot is too small for a packed expert")
        # Similar row counts minimize padding during batched reconstruction.
        ordered = sorted((e for e in variant["ids"] if e in wanted), key = lambda e: -counts[e])
        for start in range(0, len(ordered), capacity):
            batches.append(ordered[start:start + capacity])
            formats.append(variant)
    return batches, formats


def placement_mask(layouts, counts, permutation, resident):
    """Choose a uniform GPU group with the most calibration hits and return
    a static split profile indexed by checkpoint expert id."""
    n = len(layouts)
    if not 0 < resident < n or len(counts) != n or sorted(permutation) != list(range(n)):
        raise ValueError("Invalid expert placement inputs")
    if not sum(counts):
        raise ValueError("No prefill counts collected for this layer")
    groups = defaultdict(list)
    for slot in sorted(range(n), key = lambda i: (-counts[i], permutation[i])):
        groups[layouts[slot]].append(slot)
    candidates = [slots[:resident] for slots in groups.values() if len(slots) >= resident]
    if not candidates:
        raise ValueError("No homogeneous expert group fits this split")
    chosen = max(candidates, key = lambda slots: sum(counts[i] for i in slots))
    mask = [0] * n
    for i in chosen:
        mask[permutation[i]] = 1
    return mask


def cache_order(layouts, resident, max_groups = 4):
    """Allocate GPU slots across the common, expensive projection pairs.

    Rank layouts by population times squared packed size. Divide slots
    proportionately using midpoint rounding, capped by group population.
    No calibration text or previous routing history is needed.
    """
    if not 0 < resident < len(layouts) or max_groups <= 0:
        raise ValueError("Invalid resident group size")
    groups = defaultdict(list)
    for expert, pair in enumerate(layouts):
        groups[pair].append(expert)
    scores = {pair: len(ids) * sum(pair) ** 2 for pair, ids in groups.items()}
    ranked = sorted(groups, key = scores.__getitem__, reverse = True)
    eligible = ranked[:max_groups]
    capacity = sum(len(groups[pair]) for pair in eligible)
    for pair in ranked[max_groups:]:
        if capacity >= resident:
            break
        eligible.append(pair)
        capacity += len(groups[pair])
    sizes = dict.fromkeys(eligible, 0)
    for _ in range(resident):
        best = max((pair for pair in eligible if sizes[pair] < len(groups[pair])),
                   key = lambda pair: scores[pair] / (sizes[pair] + 0.5))
        sizes[best] += 1
    selected = [expert for pair in sorted(eligible) for expert in groups[pair][:sizes[pair]]]
    keep = set(selected)
    return selected + [i for i in range(len(layouts)) if i not in keep]
