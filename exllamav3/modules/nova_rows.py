"""Streamed latent experts, SM86 only. Retain the existing atomic accumulation policy."""
import os
import ctypes as c
from pathlib import Path
import torch
_p=c.c_void_p
_op=c.PyDLL(str(Path(__file__).resolve().parents[1] / "_nova/scatter.so")).accumulate
_op.restype=c.c_int
_op.argtypes=[_p]*6+[c.c_int,c.c_int,_p]
_enabled=os.getenv('EXL3_NOVA_ROWS','1')=='1'
_seen=False

def scatter_ok(x,out,tok,w,meta,b,n):
    return (_enabled and not torch.are_deterministic_algorithms_enabled()
        and x.ndim==2 and x.shape[1]==768 and x.is_cuda and x.dtype==torch.half and x.device.index==torch.cuda.current_device()
        and out.dtype==torch.float and out.ndim==2 and out.shape==(x.shape[0]+1,768)
        and x.shape[0]<=1048576 and 1<=b<=256 and 1<=n<=32768
        and tok.dtype==torch.int64 and w.dtype==torch.half and tok.ndim==1 and tok.shape==w.shape
        and meta.dtype==torch.int64 and meta.shape==(12,b) and meta.stride(1)==1
        and meta.device==x.device and all(t.device==x.device and t.is_contiguous() for t in (out,tok,w))
        and torch.cuda.get_device_capability(x.device)==(8,6))

def weighted_rows(tok,w,meta,d,out,b,n):
    global _seen
    if d.dtype!=torch.float or not d.is_contiguous() or d.numel()!=b*n*768 or d.device!=out.device or d.data_ptr()&15:
        raise RuntimeError("Unexpected projection layout")
    p=meta.data_ptr()
    stride=meta.stride(0)*8
    err=_op(tok.data_ptr(),w.data_ptr(),p+stride,p+stride*2,d.data_ptr(),out.data_ptr(),b,n,
        torch._C._cuda_getCurrentRawStream(out.device.index))
    if err:raise RuntimeError("SM86 weighted accumulation launch failed: "+str(err))
    if not _seen:
        print("Nova SM86 active | fused streamed expert accumulation",flush=True)
        _seen=True
