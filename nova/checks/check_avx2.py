"""Compare the optional native AVX2 path to the same build with the switch off.

Run with the rebuilt extension on PYTHONPATH. Separate processes reset tier
selection, worker affinity and the cached switch. No model files are needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def worker():
    import torch
    import exllamav3_ext as ext
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from testlib.moe import repack_trellis

    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(901)
    results = {}

    def matrices(k, n, bits, packed):
        weights, inputs, outputs = [], [], []
        for _ in range(3):
            t = torch.randint(-32768, 32768, (k // 16, n // 16, int(16 * bits)),
                              generator=gen, dtype=torch.int16)
            if packed:
                g = ext.exl3_moe_cpu_swizzle_group(bits)
                t = repack_trellis(t, g, bool(ext.exl3_moe_cpu_planar_layout(bits)))
            weights.append(t)
            inputs.append((torch.randn(k, generator=gen) * 0.015).half())
            outputs.append(torch.randn(n, generator=gen).half())
        return weights, inputs, outputs

    for tier in ("avx2", "avx2_sk"):
        if tier not in ext.exl3_moe_cpu_supported_tiers():
            raise RuntimeError(f"{tier} is unavailable")
        ext.exl3_moe_cpu_select_tier(tier)
        assert ext.exl3_moe_cpu_active_tier() == tier
        assert ext.exl3_moe_cpu_swizzle_group(2.0) == 2 and ext.exl3_moe_cpu_planar_layout(2.0)
        # Include controls outside the specialization, then both eligible projections.
        cases = [(384, 256, 2.0, True), (768, 4096, 3.0, True),
                 (768, 4096, 2.5, True), (768, 4096, 2.0, False), (768, 4096, 2.0, True)]
        for h, mid, bits, packed in cases:
            up = matrices(h, mid, bits, packed)
            down = matrices(mid, h, bits, packed)
            handle = ext.exl3_moe_cpu_make_layer([], [], [], *up, *down, [], [], [], 6, 7.0, 0.0, int(packed))
            try:
                for rows in (1, 2, 3, 4, 5, 15):
                    x = torch.randn(rows, h, generator=gen).half()
                    if rows >= 5:
                        x[0].zero_()
                        x[1, 0] = 1000
                    for route in ((0, -1, -1), (2, 0, 1), (1, -1, 1)):
                        sel = torch.tensor([route], dtype=torch.long).repeat(rows, 1)
                        weights = torch.tensor([[0.5, 0.25, 0.125]], dtype=torch.half).repeat(rows, 1)
                        for threads in (1, 11):
                            out = torch.full((rows, h), float("nan"))
                            ext.exl3_moe_cpu_forward(handle, x, sel, weights, out, threads)
                            assert torch.isfinite(out).all() and out.abs().max() > 0
                            key = str((tier, h, mid, bits, packed, rows, route, threads))
                            results[key] = hashlib.sha256(out.numpy().tobytes()).hexdigest()
            finally:
                ext.exl3_moe_cpu_free_layer(handle)
    print(json.dumps(results))


def probe():
    import torch
    import exllamav3_ext as ext

    torch.set_num_threads(1)
    scores = []
    for _ in range(5):
        _, rates = ext.exl3_moe_cpu_benchmark_tiers(11, 768, 4096, 2.0, True, True)
        scores.append(dict(rates))
    print(json.dumps(scores))


def run_worker(flag, action):
    run = subprocess.run(
        [sys.executable, __file__, action], text=True, capture_output=True,
        env=dict(os.environ, EXL3_NOVA_AVX2=flag, EXL3_MOE_CPU_WIDE="1", EXL3_MOE_CPU_SWIZZLE="1")
    )
    if run.returncode:
        raise RuntimeError(run.stderr or f"Worker exited with {run.returncode}")
    if run.stderr.count("Nova AVX2 2-bit expert kernel active") != int(flag):
        raise RuntimeError("Unexpected native dispatch. Check the extension on PYTHONPATH.")
    return json.loads(run.stdout.splitlines()[-1])


def compare():
    original, nova = [run_worker(flag, "--worker") for flag in ("0", "1")]
    if original != nova:
        raise AssertionError([k for k, v in original.items() if nova.get(k) != v])
    print(f"{len(original)} bitwise CPU forward comparisons passed across AVX2 and AVX2 split-K.")


def benchmark():
    samples = {"0": [], "1": []}
    for flag in ("0", "1", "1", "0"):
        samples[flag].extend(run_worker(flag, "--probe"))
    for name in ("avx2", "avx2_sk"):
        off, on = [statistics.median(x[name] for x in trials) for trials in samples.values()]
        print(f"{name} median of 10 probes, 11 threads, off {off:.3f} GB/s, on {on:.3f} GB/s "
              f"({100 * (on / off - 1):+.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="also run the 11-thread throughput probe")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
    elif args.probe:
        probe()
    else:
        compare()
        if args.benchmark:
            benchmark()
