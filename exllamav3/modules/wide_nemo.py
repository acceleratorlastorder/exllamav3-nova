"""Exact SM86 prefill operations for NemoChonk's three FP32 residual streams."""
import torch
import triton
import triton.language as tl

@triton.jit
def _read3(X,A,OUT, B:tl.constexpr):
    # Each program owns B consecutive channels within one token.
    p = tl.program_id(0)
    col = tl.arange(0,B)
    off = (p // (3072 // B)) * 9216 + (p % (3072 // B)) * B + col
    a = tl.load(X + off) * tl.load(A + 0)
    b = tl.load(X + off + 3072) * tl.load(A + 1)
    c = tl.load(X + off + 6144) * tl.load(A + 2)
    tl.store(OUT + p * B + col, (a + b) + c)

@triton.jit
def _write3(X,Y,W,G,OUT,B:tl.constexpr):
    p = tl.program_id(0)
    col = tl.arange(0,B)
    off = (p // (3072 // B)) * 9216 + (p % (3072 // B)) * B + col
    a = tl.load(X + off)
    b = tl.load(X + off + 3072)
    c = tl.load(X + off + 6144)
    y = tl.load(Y + p * B + col).to(tl.float32)
    a = a * tl.load(G + 0) + y * tl.load(W + 0)
    b = b * tl.load(G + 1) + y * tl.load(W + 1)
    c = c * tl.load(G + 2) + y * tl.load(W + 2)
    tl.store(OUT + off,a)
    tl.store(OUT + off + 3072,b)
    tl.store(OUT + off + 6144,c)

_seen=set()
def _log(op):
    if op not in _seen:
        print("Nemo SM86 active | FP32 residual " + op + " | three streams", flush=True)
        _seen.add(op)

def supported(x,w):
    return (x.ndim == 4 and x.shape[0] == 1 and 128 <= x.shape[1] <= 32768
        and x.shape[2:] == (3,3072) and x.is_cuda and x.dtype == torch.float32
        and x.is_contiguous() and w is not None and w.shape == (1,1,3,1)
        and w.is_contiguous() and w.device == x.device and w.dtype == torch.float32
        and torch.cuda.get_device_capability(x.device) == (8,6))

def read3(x,alpha,b=1024,warps=4):
    n=x.shape[1]
    out=torch.empty((1,n,3072),device=x.device,dtype=torch.float32)
    # Stock PyTorch rounds each product before the additions.
    with torch.cuda.device(x.device):
        _read3[(n*(3072//b),)](x,alpha,out,b,num_warps=warps,enable_fp_fusion=False)
    _log("read")
    return out

def write3(x,y,post,comb,preserve,b=1024,warps=4):
    n=x.shape[1]
    out=torch.empty_like(x) if preserve else x
    with torch.cuda.device(x.device):
        _write3[(n*(3072//b),)](x,y,post,comb,out,b,num_warps=warps,enable_fp_fusion=False)
    _log("write")
    return out


@triton.jit
def _step3(X,Y,W,G,ALT,POST,BEFORE,AFTER,HAS_ALT:tl.constexpr, B:tl.constexpr):
    # Both MLP residual reads straddle the same attention update.
    p = tl.program_id(0)
    col = tl.arange(0,B)
    out = p * B + col
    off = (p // (3072 // B)) * 9216 + (p % (3072 // B)) * B + col
    a = tl.load(X + off)
    b = tl.load(X + off + 3072)
    c = tl.load(X + off + 6144)
    y = tl.load(Y + out).to(tl.float32)
    if HAS_ALT:
        r = (a * tl.load(ALT + 0) + b * tl.load(ALT + 1)) + c * tl.load(ALT + 2)
        tl.store(BEFORE + out, r)
    a = a * tl.load(G + 0) + y * tl.load(W + 0)
    b = b * tl.load(G + 1) + y * tl.load(W + 1)
    c = c * tl.load(G + 2) + y * tl.load(W + 2)
    s = (a * tl.load(POST + 0) + b * tl.load(POST + 1)) + c * tl.load(POST + 2)
    tl.store(X + off,a)
    tl.store(X + off + 3072,b)
    tl.store(X + off + 6144,c)
    tl.store(AFTER + out,s)

def step3(x,y,w,g,alt,post):
    n=x.shape[1]
    out=torch.empty((1,n,3072),device=x.device,dtype=torch.float32)
    before=torch.empty_like(out) if alt is not None else None
    with torch.cuda.device(x.device):
        _step3[(n*3,)](x,y,w,g,alt,post,before,out,alt is not None,1024,
                       num_warps=4,enable_fp_fusion=False)
    _log('attention update and MLP reads')
    return before,out
