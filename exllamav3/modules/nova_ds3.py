"""Use the upstream logit-bias kernel with wheels that predate its binding."""
import ctypes
from functools import cache

import torch

from .nova_native import bind


@cache
def _kernel():
    return bind("ds3", "nova_ds3_logit", [ctypes.c_void_p] * 5 + [ctypes.c_float] + [ctypes.c_int] * 6)


def logit_group(logits, bias, ids, weights, scale, act, groups, keep):
    if (not logits.is_cuda or torch.version.hip is not None or logits.ndim != 2 or ids.ndim != 2
            or logits.dtype != torch.float or ids.dtype != torch.long or weights.dtype != torch.half
            or logits.device != ids.device or logits.device != weights.device
            or not logits.is_contiguous() or not ids.is_contiguous() or not weights.is_contiguous()
            or torch.are_deterministic_algorithms_enabled()
            or torch.cuda.get_device_capability(logits.device) != (8, 6)):
        return False
    rows, experts = logits.shape
    k = ids.shape[1]
    if (not 1 <= rows <= 1048576 or ids.shape[0] != rows or weights.shape != ids.shape
            or not 1 <= experts <= 512 or not 1 <= keep <= groups <= experts or experts % groups
            or not 1 <= k <= min(32, keep * (experts // groups)) or act not in (0, 1)):
        return False
    if bias is not None and (bias.device != logits.device or bias.dtype != torch.float
                             or not bias.is_contiguous() or bias.numel() != experts):
        return False
    fn = _kernel()
    if fn is None:
        return False
    with torch.cuda.device(logits.device):
        status = fn(torch.cuda.current_stream(logits.device).cuda_stream, logits.data_ptr(),
                    bias.data_ptr() if bias is not None else None, ids.data_ptr(), weights.data_ptr(),
                    scale, act, rows, experts, k, groups, keep)
    if status:
        raise RuntimeError(f"Nova DS3 router launch failed ({status})")
    return True
