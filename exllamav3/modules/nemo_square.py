"""Half-precision input and output with the same FP32 intermediates as clamped_relu2."""
from pathlib import Path
import ctypes as c
import torch
_fn = c.PyDLL(str(Path(__file__).resolve().parents[1] / "_nova/square.so")).sq16
_fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
_fn.restype = c.c_int
def fused(x, original):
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
