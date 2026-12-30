"""Exercise AVX2 expert bands and optional overlap of expert projections."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def worker(group):
    import torch
    import exllamav3_ext as ext
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from testlib.moe import repack_trellis

    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261228)
    count = 10
    results = []

    def weights(k, n, bits, packed, sparse=False):
        ts, us, vs = [], [], []
        for _ in range(count):
            t = torch.randint(-32768, 32768, (k // 16, n // 16, bits * 16), dtype=torch.int16, generator=gen)
            if packed:
                g = ext.exl3_moe_cpu_swizzle_group(float(bits))
                t = repack_trellis(t, g, bool(ext.exl3_moe_cpu_planar_layout(float(bits))))
            ts.append(t)
            u = (torch.randn(k, generator=gen) * 0.012).half()
            if sparse:
                # Only one 128-column Hadamard block survives. The other
                # blocks round to zero and exercise wide row folding.
                u[128:].zero_()
            us.append(u)
            vs.append(torch.randn(n, generator=gen).half())
        return ts, us, vs

    def check(layer, sel, threads):
        n = sel.shape[0]
        x = torch.randn(n, 768, generator=gen).half()
        w = torch.rand(sel.shape, generator=gen).half()
        out = torch.full((n + 2, 768), -23.0)
        out[1:-1].fill_(float("nan"))
        ext.exl3_moe_cpu_forward(layer, x, sel, w, out[1:-1], threads)
        assert (out[0] == -23).all() and (out[-1] == -23).all()
        assert out.isfinite().all()
        if (sel >= 0).any():
            assert out[1:-1].abs().max() > 0
        else:
            assert out[1:-1].count_nonzero() == 0
        results.append(hashlib.sha256(out.numpy().tobytes()).hexdigest())

    def exercise(tier="avx2_sk", bits=2, packed=True, sparse=False, activation=6, gated=False, up_bits=2):
        ext.exl3_moe_cpu_select_tier(tier)
        up = weights(768, 4096, up_bits, packed)
        down = weights(4096, 768, bits, packed, sparse)
        gate = weights(768, 4096, 2, packed) if gated else ([], [], [])
        ub = [torch.ones(4096, dtype=torch.half) for _ in range(count)] if sparse else []
        db = [torch.randn(768, generator=gen).half() for _ in range(count)] if sparse else []
        handle = ext.exl3_moe_cpu_make_layer(*gate, *up, *down, [], ub, db, activation, 7.0, 0.0, int(packed))
        try:
            if group == "unique":
                # Distinct experts retain the split-K down projection. Vary
                # the slice count and include four-expert jobs at each width.
                for rows in (2, 3, 4, 5):
                    for n in range(2, count + 1):
                        sel = torch.full((rows, 10), -1, dtype=torch.int)
                        for i in range(n):
                            sel[i % rows, i // rows] = i
                        check(handle, sel, 11)
                return
            if group == "fallback":
                if tier != "avx2_sk" or not packed or gated or bits != 2 or up_bits != 2:
                    check(handle, torch.arange(10, dtype=torch.int).repeat(4, 1), 11)
                    return
                for rows, top, nt in [(1, 10, 11), (6, 10, 11), (3, 9, 11), (4, 10, 1), (3, 10, 8)]:
                    check(handle, torch.arange(top, dtype=torch.int).repeat(rows, 1), nt)
                # One chunk and an empty job have nothing to overlap.
                sel = torch.full((4, 10), -1, dtype=torch.int)
                check(handle, sel, 11)
                sel[:, 0] = 0
                check(handle, sel, 11)
                ext.exl3_moe_cpu_set_prof(True)
                try:
                    check(handle, torch.arange(10, dtype=torch.int).repeat(3, 1), 11)
                finally:
                    ext.exl3_moe_cpu_set_prof(False)
                return
            if group == "controls":
                # No case in this process should enter the specialized path.
                for rows, top, nt in [(1, 10, 11), (6, 10, 11), (3, 9, 11), (4, 10, 1), (3, 10, 8)]:
                    check(handle, torch.zeros(rows, top, dtype=torch.int), nt)
                unique = torch.full((4, 10), -1, dtype=torch.int)
                unique[:, 0] = torch.arange(4)
                check(handle, unique, 11)
                if tier != "avx2_sk" or bits != 2 or not packed or gated:
                    check(handle, torch.zeros(4, 10, dtype=torch.int), 11)
                return
            for rows in (2, 3, 4, 5):
                for i in range(24):
                    sel = torch.full((rows, 10), -1, dtype=torch.int)
                    if i == 1:
                        sel.fill_(0)  # more than four selections for the same expert
                    elif i == 2:
                        sel[:] = torch.arange(10)
                    elif i >= 3:
                        n = 1 + i % 10
                        for row in sel:
                            row[:n] = torch.randperm(10, generator=gen)[:n]
                        sel[0, 0] = sel[1, 0] = 0
                    check(handle, sel, 11)
        finally:
            ext.exl3_moe_cpu_free_layer(handle)

    exercise()
    if group in ("controls", "fallback"):
        exercise(tier="avx2")
        exercise(bits=3)
        exercise(packed=False)
        exercise(gated=True, activation=0)
        if group == "fallback":
            exercise(up_bits=3)
    else:
        exercise(sparse=True)
        exercise(activation=2)
    print(json.dumps(results))


def compare_pipeline():
    # The cached opt-in and the two prerequisites require fresh processes.
    for group, workers, avx, wide, pairs in (
        ("unique", "1", "1", "1", "0"),
        ("eligible", "1", "1", "1", "0"),
        ("eligible", "1", "1", "0", "0"),
        ("eligible", "1", "1", "1", "1"),
        ("fallback", "1", "1", "1", "0"),
        ("unique", "0", "1", "1", "0"),
        ("unique", "1", "0", "1", "0"),
    ):
        samples = []
        for enabled in ("0", "1"):
            env = dict(os.environ, EXL3_NOVA_PIPELINE=enabled, EXL3_NOVA_WORKERS=workers,
                       EXL3_NOVA_AVX2=avx, EXL3_NOVA_PAIRS=pairs, EXL3_MOE_CPU_WIDE=wide,
                       EXL3_MOE_CPU_SMALL_WORKERS="0", EXL3_MOE_CPU_SWIZZLE="1")
            result = subprocess.run([sys.executable, __file__, group], env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            assert result.returncode == 0, result.stderr
            expected = enabled == workers == avx == "1" and group != "fallback"
            assert result.stderr.count("pipelined expert projections") == int(expected), result.stderr
            samples.append(json.loads(result.stdout.splitlines()[-1]))
        assert len(samples[0]) == {"eligible": 288, "unique": 108, "fallback": 13}[group]
        assert samples[0] == samples[1], (group, workers, avx, wide, pairs)
        print(f"{group} workers={workers} AVX2={avx} wide={wide} pairs={pairs}  "
              f"{len(samples[0])} bitwise pipeline comparisons passed")


def compare():
    for group, avx, wide in (("eligible", "1", "1"), ("eligible", "1", "0"),
                             ("controls", "1", "1"), ("eligible", "0", "1")):
        samples = []
        for flag in ("0", "1"):
            env = dict(os.environ, EXL3_NOVA_WORKERS=flag, EXL3_NOVA_AVX2=avx, EXL3_MOE_CPU_WIDE=wide,
                       EXL3_MOE_CPU_SMALL_WORKERS="0", EXL3_MOE_CPU_SWIZZLE="1")
            result = subprocess.run([sys.executable, __file__, group], check=True, env=env,
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            expected = group == "eligible" and avx == flag == "1"
            assert result.stderr.count("32-column expert bands") == int(expected), result.stderr
            samples.append(json.loads(result.stdout.splitlines()[-1]))
        assert len(samples[0]) == (34 if group == "controls" else 288)
        for i, (a, b) in enumerate(zip(*samples, strict=True)):
            assert a == b, (group, avx, wide, i)
        print(f"{group} AVX2={avx} wide={wide}  {len(samples[0])} bitwise comparisons passed")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare()
    elif sys.argv[1] == "--pipeline":
        compare_pipeline()
    else:
        worker(sys.argv[1])
