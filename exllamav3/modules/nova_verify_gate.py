"""Optional 32-part FP32 gate projection for short verification graphs on SM86."""
import ctypes
import os
from pathlib import Path

import torch

from .block_sparse_mlp_routing import _nova_router


def _load():
    if os.environ.get("EXL3_NOVA_GATE") != "1" or torch.version.hip is not None:
        return None
    path = Path(__file__).resolve().parents[1] / "_nova/verify_gate.so"
    if not path.is_file():
        return None
    ptr = ctypes.c_void_p
    fn = ctypes.PyDLL(str(path)).nova_verify_gate
    fn.argtypes = [ptr, ctypes.c_int, ptr, ptr, ptr, ptr]
    fn.restype = ctypes.c_int
    return fn


_kernel = _load()
_logged = set()


def _fp32():
    if hasattr(torch.backends, "fp32_precision"):
        return torch.backends.cuda.matmul.fp32_precision in ("none", "ieee") and (
            torch.backends.fp32_precision in ("none", "ieee")
        )
    return torch.get_float32_matmul_precision() == "highest"


def project(cfg, x):
    """Return None to retain the ordinary DS3 path. Only called when planning verification."""
    if _kernel is None or _nova_router or not x.is_cuda or x.ndim != 2:
        return None
    rows, width = x.shape
    gate = cfg.gate_tensor
    if not (
        2 <= rows <= 5 and width == 3072 and cfg.num_experts == 512 and cfg.num_experts_per_tok == 10
        and gate.shape == (3072, 512) and gate.device == x.device
        and x.dtype == gate.dtype == torch.half and x.is_contiguous() and gate.is_contiguous()
        and x.data_ptr() % 16 == 0 and torch.cuda.get_device_capability(x.device) == (8, 6)
        and not torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
        and _fp32() and (cfg.e_score_correction_bias is None or cfg.e_score_bias_f32 is not None)
    ):
        return None

    # Both tensors are scratch inside the route graph's shared capture pool.
    partial = torch.empty((32, rows, 512), device=x.device, dtype=torch.float32)
    logits = torch.empty((rows, 512), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        status = _kernel(torch.cuda.current_stream(x.device).cuda_stream, rows, x.data_ptr(),
                         gate.data_ptr(), partial.data_ptr(), logits.data_ptr())
    if status:
        raise RuntimeError(f"Nova gate launch failed ({status})")
    if rows not in _logged:
        print("Nova SM86 active | FP32 verification gate |", rows, "rows", flush=True)
        _logged.add(rows)
    return logits
