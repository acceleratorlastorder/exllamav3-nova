"""Half-precision input and output with the same FP32 intermediates as clamped_relu2."""
import ctypes as c
import torch
from .nova_native import bind

_fn = bind("square", "sq16", [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p])


def fused(x, original):
    if _fn is None:
        return original(x)
    n=x.numel()
    if (x.dtype!=torch.float16 or not x.is_cuda or not x.is_contiguous()
        or n<128 or n%128 or n>=2**31 or x.device.index!=torch.cuda.current_device()
        or (torch.is_grad_enabled() and x.requires_grad)):
        return original(x)
    dst=torch.empty_like(x)
    status=_fn(x.data_ptr(), dst.data_ptr(), n, torch._C._cuda_getCurrentRawStream(x.device.index))
    if status:
        raise RuntimeError(f"NemoChonk activation launch failed ({status})")
    return dst
