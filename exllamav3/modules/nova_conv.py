"""NemoChonk prefill. Read the three projections directly and emit compact GDP inputs."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n", "cut"])
def _conv_pack(X, W, State, Slots, Out, n, cut, SS: tl.constexpr, Offset: tl.constexpr,
               P: tl.constexpr, D: tl.constexpr, Heads: tl.constexpr, Steps: tl.constexpr,
               Unroll: tl.constexpr):
    # A head's consecutive updates in X become separate time steps in Out.
    group = tl.program_id(0)
    t0 = tl.program_id(1) * Steps
    h = group * Heads + tl.arange(0, Heads)
    c = h[:, None] * D + tl.arange(0, D)[None, :]
    dst = ((h % P) * 24 + h // P)[:, None] * D + tl.arange(0, D)[None, :]
    width: tl.constexpr = P * 24 * D
    w = W + (Offset + c) * 4
    w0 = tl.load(w).to(tl.float32)
    w1 = tl.load(w + 1).to(tl.float32)
    w2 = tl.load(w + 2).to(tl.float32)
    w3 = tl.load(w + 3).to(tl.float32)
    if t0 == 0:
        slot = tl.load(Slots).to(tl.int64)
        prev = State + (slot * 16896 + Offset + c) * SS
        a = tl.load(prev + 1).to(tl.float32)
        b = tl.load(prev + 2).to(tl.float32)
        d = tl.load(prev + 3).to(tl.float32)
    else:
        a = tl.load(X + (t0 - 3) * width + c).to(tl.float32)
        b = tl.load(X + (t0 - 2) * width + c).to(tl.float32)
        d = tl.load(X + (t0 - 1) * width + c).to(tl.float32)
        # A split convolution reloads its three history values from a
        # BF16 ring. Only the first tile after the saved page does this.
        if cut is not None:
            if t0 == cut:
                a = a.to(tl.bfloat16).to(tl.float32)
                b = b.to(tl.bfloat16).to(tl.float32)
                d = d.to(tl.bfloat16).to(tl.float32)
    for i in range(0, Steps, Unroll):
        for j in tl.static_range(Unroll):
            t = t0 + i + j
            if cut is None:
                x = tl.load(X + t * width + c).to(tl.float32)
            else:
                x = tl.load(X + t * width + c, mask=t < n, other=0.).to(tl.float32)
            y = a * w0 + b * w1 + d * w2 + x * w3
            # Match the intermediate rounding of conv1d followed by _pack_qkv.
            v = (y * tl.sigmoid(y)).to(tl.bfloat16)
            if D == 128:
                f = v.to(tl.float32)
                scale = 1 / tl.sqrt(tl.sum(f * f, 1) + 1e-6)
                v = (f * scale[:, None]).to(tl.bfloat16)
            if cut is None:
                tl.store(Out + t * width + dst, v)
            else:
                tl.store(Out + t * width + dst, v, mask=t < n)
            a, b, d = b, d, x


@triton.jit(do_not_specialize=['N'])
def _store_state(Q, K, V, State, Slots, N, SS: tl.constexpr):
    # Separate launch so no writer can race the first tile's reads of the old state.
    c = tl.program_id(0) * 64 + tl.arange(0, 64)
    j = tl.arange(0, 4)
    t = N - 4 + j
    if tl.program_id(0) < 48:
        x = tl.load(Q + c[:, None] + t[None, :] * 3072)
    elif tl.program_id(0) < 192:
        x = tl.load(K + (c - 3072)[:, None] + t[None, :] * 9216)
    else:
        x = tl.load(V + (c - 12288)[:, None] + t[None, :] * 4608)
    slot = tl.load(Slots).to(tl.int64)
    tl.store(State + (slot * 16896 + c[:, None]) * SS + j[None, :], x.to(tl.float32))


def _run(q, k, v, weight, state, slots, cut=None):
    heads, steps = 8, 32
    n = q.shape[1]
    ss = state.shape[-1]
    out = []
    with torch.cuda.device(q.device):
        for x, offset, p, d in ((q, 0, 1, 128), (k, 3072, 3, 128), (v, 12288, 3, 64)):
            y = torch.empty((1, p * n, 24, d), dtype=torch.bfloat16, device=q.device)
            _conv_pack[(p * 24 // heads, triton.cdiv(n, steps))](
                x, weight, state, slots, y, n, cut, ss, offset, p, d, heads, steps, 2, num_warps=4)
            out.append(y)
        _store_state[(264,)](q, k, v, state, slots, n, ss)
    return tuple(out)


_seen = False


def try_conv(projections, weight, state, slots, cut=None):
    """Return None without touching state when the reference path is required."""
    global _seen
    q, k, v = projections
    if q.ndim != 3:
        return None
    n = q.shape[1]
    if cut is not None and (cut <= 0 or cut % 256 or not 32 < n - cut < 256):
        return None
    if (not q.is_cuda or n <= 256 or n > 4096 or (cut is None and n % 32) or state is None or slots is None
            or q.shape != (1, n, 3072) or k.shape != (1, n, 9216) or v.shape != (1, n, 4608)
            or weight.shape != (16896, 4) or weight.dtype != torch.bfloat16
            or state.ndim != 3 or state.shape[1] != 16896 or state.shape[2] < 4
            or state.dtype != torch.bfloat16 or slots.shape != (1,)
            or slots.dtype not in (torch.int32, torch.int64)
            or any(x.dtype != torch.half or x.data_ptr() % 16 for x in projections)
            or any(x.device != q.device or not x.is_contiguous() for x in (q, k, v, weight, state, slots))
            or torch.are_deterministic_algorithms_enabled()
            or torch.cuda.get_device_capability(q.device) != (8, 6)):
        return None
    result = _run(q, k, v, weight, state, slots, cut)
    if not _seen:
        print("Nova SM86 active | fused GDP convolution and packing", flush=True)
        _seen = True
    return result
