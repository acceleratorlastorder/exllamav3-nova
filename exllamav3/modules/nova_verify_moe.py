"""Optional SM86 mul1 expert projection for single-sequence verification graphs."""
import ctypes as c
import math
import os
from pathlib import Path

import torch


def _load():
    # The existing opt-in and all verification plan checks are still required.
    if os.environ.get("EXL3_NOVA_VERIFY") != "1" or os.environ.get("EXL3_NOVA_VERIFY_MOE", "1") != "1":
        return None
    if any(k in os.environ for k in ("EXL3_MOE_COOP_WIDE", "EXL3_MOE_COOP_KSPLIT", "EXL3_MOE_COOP_DBG")):
        return None
    path = Path(__file__).resolve().parents[1] / "_nova/verify_moe.so"
    if not path.is_file():
        return None
    fn = c.PyDLL(str(path)).nova_experts
    fn.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_float] + [c.c_void_p] * 14
    fn.restype = c.c_int
    return fn


_kernel = _load()
_logged = set()


def _compatible(m, n):
    up, down = getattr(m, "multi_up", None), getattr(m, "multi_down", None)
    if not (3 <= n <= 5 and up is not None and down is not None):
        return False
    cfg = m.experts_cfg
    count = m.cpu_split_first
    return (
        m.activation_fn == "clamped_relu2" and m.act_limit is not None
        and 0 < m.act_limit and math.isfinite(m.act_limit) and m.interm_dtype == torch.half
        and not m.gated and m.num_experts_per_tok == 10 and m.expert_size == 768
        and m.intermediate_size == m.intermediate_size_padded == 4096
        and up.in_features == down.out_features == 768 and up.out_features == down.in_features == 4096
        and up.K == down.K == 2 and up.mul1 and down.mul1 and not up.mcg and not down.mcg
        and cfg.min_expert == 0 and count is not None and 10 <= count < 512
        and cfg.max_expert == up.num_linears == down.num_linears == count
        and all(l.inner.bias is None for group in (up, down) for l in group.linears)
    )


def _buffer(t, device, dtype, size):
    return (
        isinstance(t, torch.Tensor) and t.device == device and t.dtype == dtype
        and t.is_contiguous() and t.numel() >= size and t.data_ptr() % 16 == 0
    )


def prepare(m, n, x, ids, weights):
    """Check once at capture. All CPU worker operations stay outside the graph."""
    if _kernel is None or not _compatible(m, n) or not x.is_cuda:
        return None
    device = x.device
    if torch.cuda.get_device_capability(device) != (8, 6):
        return None
    count = m.cpu_split_first
    cfg = m.experts_cfg
    tables = tuple(t for group in (m.multi_up, m.multi_down)
                   for t in (group.ptrs_trellis, group.ptrs_suh, group.ptrs_svh))
    slots = n * 10
    if not (
        x.shape == (n, 768) and ids.shape == weights.shape == (n, 10)
        and _buffer(x, device, torch.half, n * 768)
        and _buffer(ids, device, torch.long, slots)
        and _buffer(weights, device, torch.half, slots)
        and all(_buffer(t, device, torch.long, count) for t in tables)
        and _buffer(cfg.yh, device, torch.half, slots * 768)
        and _buffer(cfg.interm_a, device, torch.half, slots * 4096)
        and _buffer(cfg.out_d, device, torch.float, slots * 768)
        and _buffer(cfg.out_bszn, device, torch.float, n * 768)
    ):
        return None
    # Native grouping uses a count, one reserved word, slots+1 boundaries
    # and slots indices. Keep the table alive as long as the captured graph.
    runs = torch.empty(2 * slots + 3, dtype=torch.int32, device=device)
    tensors = (x, ids, weights, *tables, cfg.yh, cfg.interm_a, cfg.out_d, runs, cfg.out_bszn)
    return runs, (n, count, float(m.act_limit), *(t.data_ptr() for t in tensors))


def capture(stream, args):
    status = _kernel(stream.cuda_stream, *args)
    if status:
        raise RuntimeError(f"Nova mul1 verification launch failed ({status})")
    n = args[0]
    if n not in _logged:
        print("Nova SM86 active | 2-bit expert verification |", n, "rows", flush=True)
        _logged.add(n)
