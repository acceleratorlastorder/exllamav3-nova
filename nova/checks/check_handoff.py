"""Exercise the actual CPU expert ring calls with mapped buffers on Linux SM86.

The test thread acts as the worker. It reads the new job as soon as the
ready word changes. Each use of a slot switches CUDA streams. The next
issue must wait for the preceding collect before overwriting host data.
"""
import os
import subprocess
import sys
import time

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer
from exllamav3.model.moe_cpu_host import (
    MOE_CTRL_SIZE, MOE_CTRL_JOBS_OFFSET, MOE_JOB_BYTES, MOE_JOB_RING, MOE_MAX_SLOTS, MOE_SLOT_FLAGS_OFFSET,
)


def wait_for(flag, expected):
    deadline = time.monotonic() + 5
    while int(flag[0]) != expected:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Expected flag {expected}, saw {int(flag[0])}")


def pinned(shape, dtype):
    return torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=True)


def gpu(t):
    return cuda_host_get_device_pointer(t.data_ptr())


def exercise(steps, width=768, topk=10, misaligned=False, separate=False, slot=0):
    control = pinned(MOE_CTRL_SIZE // 4, torch.int32)
    words = control.numpy().view("uint32")
    spacing = 16 * MOE_MAX_SLOTS
    flags = (pinned(3 * spacing, torch.int32) if separate else
             control.narrow(0, MOE_SLOT_FLAGS_OFFSET // 4, 3 * spacing))
    host = flags.numpy().view("uint32")[slot * 16:]
    ready, done, consumed = (gpu(flags) + slot * 64 + i * spacing * 4 for i in range(3))
    abort = gpu(control) + 128
    h_sel = pinned((6, topk), torch.int32)
    h_x = pinned((6, width), torch.half)
    h_w = pinned((6, topk), torch.half)
    h_out = pinned((6, width), torch.float32)
    ptrs = (gpu(h_sel), gpu(h_x), gpu(h_w))
    output_ptr = gpu(h_out)
    active = torch.zeros(MOE_MAX_SLOTS, dtype=torch.int, device="cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    permutation = torch.randperm(512)
    inverse = permutation.argsort()
    mapping = permutation.cuda()
    hist = torch.zeros(512, dtype=torch.float, device="cuda")
    expected_hist = torch.zeros_like(hist, device="cpu")
    previous = 0
    # Cross the full 32-bit wrap, including a valid zero sequence word.
    start = (1 << 32) - 73
    host[::spacing] = start - 1
    torch.cuda.synchronize()
    checked = []
    for i in range(steps):
        seq = start + i
        low = seq & 0xffffffff
        rows = (2, 3, 4, 5, 1, 6)[i % 6]
        translate = i // 6 % 2 == 0
        kind = (i // 12) % 3
        phys = torch.randint(0, 512, (rows, topk))
        if kind == 0:
            phys %= 304
        elif kind == 1:
            phys[:] = 511
        else:
            phys[0, 0] = 304
            phys[0, 1] = 303
        raw = inverse[phys] if translate else phys
        if translate:
            expected_hist += raw.flatten().bincount(minlength=512)
        expected_sel = (phys - 304).clamp_min(-1).int()
        x, w = torch.randn(rows, width).half(), torch.randn(rows, topk).half()
        partial, add = torch.randn(rows, width), torch.randn(rows, width)
        with torch.cuda.stream(streams[i % 2]):
            ids, weights = raw.cuda(non_blocking=True), w.cuda(non_blocking=True)
            pad = int(misaligned)
            y = torch.empty(rows * width + pad, device="cuda", dtype=torch.half)[pad:].view(rows, width)
            out = torch.empty(rows * width + pad, device="cuda")[pad:].view(rows, width)
            y.copy_(x, non_blocking=True)
            out.copy_(partial, non_blocking=True)
            args = (control.data_ptr(), seq, 7, rows, topk, slot, previous, ids,
                    mapping if translate else None, hist if translate else None, y, weights,
                    *ptrs, active, width, 304, ready, consumed, abort)
            if i == 0:
                words[64] = MOE_JOB_RING - 4
                assert not ext.exl3_moe_split_issue_fused(*args)
                assert words[64] == MOE_JOB_RING - 4
                words[64] = 0
            assert ext.exl3_moe_split_issue_fused(*args)
            wait_for(host, low)
            assert int(words[64]) == i + 1
            off = (MOE_CTRL_JOBS_OFFSET + (i % MOE_JOB_RING) * MOE_JOB_BYTES) // 4
            assert list(words[off:off + 6]) == [low, 7, rows, topk, slot, 2]
            assert int(words[off + MOE_JOB_BYTES // 4 - 1]) == seq >> 32
            words[80] = i + 1
            if previous:
                assert int(host[2 * spacing]) == (previous & 0xffffffff)
            assert torch.equal(h_sel[:rows], expected_sel)
            if kind:
                assert torch.equal(x, h_x[:rows]) and torch.equal(w, h_w[:rows])
                h_out[:rows].copy_(add)
            else:
                h_out.fill_(float("nan"))
            host[spacing] = low
            # Periodically leave a previous readback outstanding on the
            # other stream. A missing reuse wait can expose the old buffer.
            if i % 19 == 0:
                torch.cuda._sleep(2000000)
            ext.exl3_moe_split_collect_fused(out, output_ptr, active, slot, width, done, seq, consumed, abort)
            checked.append((ids, phys, out, partial + add if kind else partial))
        previous = seq
    torch.cuda.synchronize()
    assert int(host[2 * spacing]) == (previous & 0xffffffff) and not words[32]
    active[slot] = 0
    assert not active.count_nonzero().item()
    assert torch.equal(hist.cpu(), expected_hist)
    for ids, phys, out, ref in checked:
        assert torch.equal(ids.cpu(), phys) and torch.equal(out.cpu().view(torch.int32), ref.view(torch.int32))


@torch.inference_mode()
def check():
    assert torch.cuda.get_device_capability() == (8, 6)
    torch.set_num_threads(1)
    torch.manual_seed(10621)
    ext.exl3_moe_cpu_set_memops(True)
    for slot in (0, MOE_MAX_SLOTS // 2, MOE_MAX_SLOTS - 1):
        exercise(384, slot=slot)
    exercise(108, width=640)
    exercise(108, topk=8)
    exercise(108, misaligned=True)
    exercise(108, separate=True)
    ext.exl3_moe_cpu_set_memops(False)
    exercise(108)
    print("1692 jobs matched across streams, sequence wrap, empty jobs, ring pressure and fallbacks")


def compare_modes():
    for mode in ("0", "1"):
        result = subprocess.run(
            [sys.executable, __file__, "--worker"],
            env=dict(os.environ, EXL3_NOVA_HANDOFF=mode),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            sys.stderr.write(result.stderr)
            result.check_returncode()
        for stage in ("issue", "collect"):
            marker = f"Nova SM86 handoff active | {stage}"
            assert result.stderr.count(marker) == int(mode), (
                f"Expected {int(mode)} activation(s) for {stage}. Rebuild the native extension."
            )
        print(f"EXL3_NOVA_HANDOFF={mode}   {result.stdout.strip()}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this check with Python assertions enabled.")
    if sys.argv[1:] == ["--worker"]:
        check()
    else:
        compare_modes()
