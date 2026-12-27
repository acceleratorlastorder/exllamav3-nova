"""Fuse the three-stream SM86 update with the following RMSNorm(s)."""
import ctypes as c
import os
from pathlib import Path
import torch
from .nemo_decode import _norm_ok
from .wide_nemo import supported

_active = os.getenv("EXL3_NOVA_RESIDUAL_NORM", "1") == "1"
_fn = c.PyDLL(str(Path(__file__).resolve().parents[1] / "_nova/prefill.so")).prefill
P = c.c_void_p
_fn.argtypes = [P,c.c_int,P,P,P,P,P,P,P,c.c_float,P,P,P]
_fn.restype = c.c_int
_logged = set()

def update_norm(x,y,write,gain,alpha,norm,params,alt=None,alt_norm=None):
    if (not _active or not supported(x,alpha) or not supported(x,write)
        or not supported(x,gain) or (alt is not None and not supported(x,alt))
        or y.dtype!=torch.float32 or x.dtype!=torch.float32 or
        not y.is_contiguous() or y.device!=x.device or y.shape!=(1,x.shape[1],3072)
        or (x.data_ptr()|y.data_ptr())&15 or torch.cuda.current_device()!=x.device.index
        or norm is None or type(norm).__name__!='RMSNorm'
        or type(norm.config).__name__!='NemoChonkConfig'
        or 'forward' in norm.__dict__ or 'capture_sens' in params or 'capture' in params
        or 'quant_preserve' in params or params.get('use_lora') or params.get('backend') is not None):
        return None
    eps=norm.rms_norm_eps
    keys=params.get('export_state_norm_keys') or ()
    if (not _norm_ok(norm,eps,x.device) or norm.weight.data_ptr()&7 or norm.key in keys
        or (alt is not None and (not _norm_ok(alt_norm,eps,x.device)
            or type(alt_norm).__name__!='RMSNorm' or 'forward' in alt_norm.__dict__
            or alt_norm.weight.data_ptr()&7 or alt_norm.key in keys))):
        return None
    post=torch.empty_like(y,dtype=torch.half)
    pre=torch.empty_like(post) if alt is not None else None
    stream=torch._C._cuda_getCurrentRawStream(x.device.index)
    err=_fn(stream,x.shape[1],x.data_ptr(),y.data_ptr(),write.data_ptr(),gain.data_ptr(),
            alpha.data_ptr(),norm.weight.data_ptr(),post.data_ptr(),eps,
            alt.data_ptr() if pre is not None else None,
            alt_norm.weight.data_ptr() if pre is not None else None,
            pre.data_ptr() if pre is not None else None)
    if err:
        raise RuntimeError("SM86 residual normalization launch failed: "+str(err))
    mode='dual' if pre is not None else 'single'
    if mode not in _logged:
        print("Nova SM86 active | fused residual and RMSNorm |",mode,flush=True)
        _logged.add(mode)
    return pre,post
