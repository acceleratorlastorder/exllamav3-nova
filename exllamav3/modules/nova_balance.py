"""Allocate a fixed pool of equal-size GPU expert slots once at model load."""
import os
import torch

_EXPERTS = 512
_BLOCK = 8
_SPREAD = 128


def allocate(keys, stats, resident):
    """Rank consecutive blocks by expected GPU hits. Keep ties close to uniform."""
    if (not keys or len(set(keys)) != len(keys) or not isinstance(stats, dict)
            or resident - _SPREAD < 10 or resident + _SPREAD >= _EXPERTS):
        return None
    low = resident - _SPREAD
    scores = []
    for key in keys:
        row = stats.get(key)
        if not isinstance(row, list) or len(row) != _EXPERTS:
            return None
        if not all(type(x) in (int, float) and 0 <= x <= 1e30 for x in row):
            return None
        total = sum(row)
        if total < _EXPERTS:
            return None
        ranked = sorted(row, reverse=True)
        for start in range(low, resident + _SPREAD, _BLOCK):
            mass = sum(ranked[start:start + _BLOCK]) / total
            scores.append((-mass, start, key))

    # Marginal hits per block cannot increase down a sorted layer. Taking
    # the best blocks globally leaves each layer with a prefix of its list.
    slots = dict.fromkeys(keys, low)
    for _, _, key in sorted(scores)[:len(keys) * (_SPREAD // _BLOCK)]:
        slots[key] += _BLOCK
    assert sum(slots.values()) == resident * len(keys)
    return slots


def _uniform_tensors(m):
    # A slot is two 2-bit mul1 projections. Mixed precision could change
    # the byte budget even if the total number of experts were conserved.
    tensors = m.config.stc.list_tensors(m.key + ".experts")
    if len(tensors) != _EXPERTS * 8:
        return False
    for group, k, n in ((m.ups, 768, 4096), (m.downs, 4096, 768)):
        expected = ((".suh", [k], "torch.float16"), (".svh", [n], "torch.float16"),
                    (".mul1", [], "torch.int32"), (".trellis", [k // 16, n // 16, 32], "torch.int16"))
        for linear in group:
            for suffix, shape, dtype in expected:
                info = tensors.get(linear.key + suffix)
                if not info or info["shape"] != shape or info["dtype"] != dtype:
                    return False
    return True


def prepare(model, split):
    """Install a temporary load plan only for a complete, compatible text model."""
    from .block_sparse_mlp_cpu import BlockSparseMLP_CPU, _expert_stats_load

    config = model.config
    if not (type(config).__name__ == "NemoChonkConfig"
            and getattr(config.infer_params, "moe_cpu_component", "text") == "text"
            and os.environ.get("EXL3_NOVA_VERIFY") == "1"
            and os.environ.get("EXL3_NEMO_FUSED_DECODE") == "1"
            and os.environ.get("EXL3_NEMO_OVERLAP", "1") == "1"
            and not os.environ.get("EXL3_GRAPHS", "1").startswith("0")
            and os.environ.get("EXL3_NOVA_LONG_RUN") != "1"
            and os.environ.get("EXL3_NEMO_RANKED_SWAP") == "1"
            and os.environ.get("EXL3_NEMO_BOUNDARY_SWAP") == "1"
            and os.environ.get("EXL3_MOE_CPU_PROMOTE") == "0"
            and os.environ.get("EXL3_MOE_CPU_SWAP", "1") != "0"
            and os.environ.get("EXL3_MOE_CPU_SPLIT_LAYERS", "0") == "0"
            and not os.environ.get("EXL3_MOE_CPU_SPLIT_STATS")
            and not torch.are_deterministic_algorithms_enabled()
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 6)):
        return ()
    layers = [m for m in model if isinstance(m, BlockSparseMLP_CPU)]
    if len(layers) != 28 or not all(
            m.config is config and m.num_experts == len(m.ups) == len(m.downs) == _EXPERTS
            and m.num_experts_per_tok == 10 and not m.gated and not m.tid2eid_key
            and m.activation_fn == "clamped_relu2" and m.cpu_split_first is None
            and not m._cpu_incompatible(split=True) for m in layers):
        return ()
    stats = _expert_stats_load(config, _EXPERTS)
    resident = _EXPERTS - split
    slots = allocate([m.key for m in layers], stats, resident)
    if not slots or not any(x != resident for x in slots.values()) or not all(map(_uniform_tensors, layers)):
        return ()
    learn = False
    if os.environ.get("EXL3_NOVA_BALANCE") == "tail" and resident % _BLOCK == 0:
        from . import nova_tail
        calibration = nova_tail.load(config, list(slots))
        if calibration is None:
            learn = True
            print("Nova SM86 | sampling verification routes for next load", flush=True)
        else:
            slots = nova_tail.allocate(list(slots), stats, resident, calibration, _SPREAD)
            print("Nova SM86 | calibrated CPU cost allocation", flush=True)
    # Freeze the same counts for the per-layer permutation. The cache file
    # may be updated by a different process while the checkpoint is loading.
    for m in layers:
        m._nova_balance = (_EXPERTS - slots[m.key], stats[m.key])
        if learn:
            m._nova_balance += (nova_tail.Sample(),)
    print(f"Nova SM86 active | balanced expert slots | {sum(slots.values())} GPU, "
          f"{min(slots.values())} to {max(slots.values())} per layer", flush=True)
    return layers
