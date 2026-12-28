"""Compare direct GDP projection with the original in fresh processes on SM86."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from gdp_fixture import GDPFixture, bf, buffer, conv_dim, half, ints, widths


def digest(tensor):
    # Compare the actual storage bits, including both signs of zero.
    return hashlib.sha256(tensor.view(torch.int16).cpu().numpy().tobytes()).hexdigest()


def cases(outputs):
    enabled = (os.getenv("EXL3_NOVA_QKVZ") == "1" and
               not os.getenv("EXL3_GDN_FUSE_CONV", "1").startswith("0") and
               os.getenv("EXL3_FP32_GEMV", "1") != "0")
    for adapter, reordered in ((False, False), (True, False), (False, True)):
        fixture = GDPFixture(adapter=adapter, reordered=reordered)
        guarded = fixture.guarded
        for bias in (None, buffer(conv_dim, dtype=bf).normal_()):
            layer = fixture.layer(bias)
            for rows in ((2, 3, 4) if adapter or reordered else (1, 2, 3, 4, 5, 6)):
                for history in (False, True):
                    q, k, v, z = [guarded(1, rows, n) for n in widths]
                    packed = guarded(1, rows, conv_dim)
                    raw = guarded(1, rows, conv_dim, dtype=bf)
                    expanded = guarded(1, rows * 3, 7680, dtype=bf)
                    normalized = guarded(1, rows, 1536, dtype=half)
                    layer.configure_slot_gdp(
                        1, rows, history, q, k, v, packed, z.view(1, rows, 24, 64),
                        buffer(1, rows, 96), buffer(1, rows * 3, 24, dtype=bf), buffer(1, rows * 3, 24),
                        raw, expanded, buffer(1, rows * 3, 24, 64, dtype=bf),
                        buffer(1, rows, 24, 64, dtype=bf), normalized,
                        *[buffer(rows, 3072, dtype=half) for _ in widths], buffer(rows, 1536, dtype=half))
                    keep = []
                    for index, length in enumerate((20, 20, 20, 20, 4, 5, 7, 8, 9, 20)):
                        x = buffer(1, rows, 3072, dtype=half).normal_(std=0.05)
                        h = guarded(3, conv_dim, length, dtype=bf).normal_()
                        slot = ints([index % 3])
                        scan = ints([3 + (index + 1) % 3])
                        state = guarded(6, 1, 24, 128, 64).normal_(std=0.05)
                        y = guarded(1, rows, 3072, dtype=half)
                        keep.append((x, h, slot, scan, state, y))
                        for t in (q, k, v, packed, z, raw, expanded, y):
                            t.fill_(float('nan'))
                        layer.run_bszN(x, y, h, state, slot, scan, history, slot if history else None, adapter)
                        tag = (rows, history, index, bias is not None, adapter, reordered)
                        direct = enabled and not (adapter or reordered) and 2 <= rows <= 4
                        if direct:
                            assert raw.isnan().all() and packed.isnan().all(), ("missing direct path", tag)
                        else:
                            assert raw.isfinite().all(), ("missing fallback", tag)
                        assert y.isfinite().all(), ("non-finite output", tag)
                        outputs.write(y.cpu().numpy().tobytes())
                        for name, t in (("expanded", expanded), ("z", z), ("conv", h),
                                        ("state", state), ("normalized", normalized)):
                            assert t.isfinite().all(), (tag, name)
                            yield str((tag, name)), digest(t)
                    fixture.check_guards()


def run():
    # The separate output GEMM can vary by one FP16 step between launches,
    # even for identical normalized activations with the original extension.
    # Check every tensor through normalization bitwise, then bound that last step.
    with tempfile.TemporaryDirectory() as temp:
        results, paths = [], []
        for flag in ("0", "1"):
            path = Path(temp) / (flag + ".fp16")
            paths.append(path)
            env = dict(os.environ, EXL3_NOVA_QKVZ=flag, EXL3_NOVA_GDN5="0")
            text = subprocess.check_output([sys.executable, __file__, "--child", str(path)], env=env, text=True)
            results.append(json.loads(text.splitlines()[-1]))
        reference, direct = results
        assert len(reference) == 480 * 5 and reference.keys() == direct.keys()
        for key in reference:
            assert direct[key] == reference[key], ("bit mismatch", key)

        def ordered(path):
            values = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.int16).int()
            return torch.where(values < 0, -32768 - values, values)

        a, b = map(ordered, paths)
        assert a.numel() == b.numel() == 3072 * (40 * (1 + 2 + 3 + 4 + 5 + 6) + 80 * (2 + 3 + 4))
        assert (a - b).abs().max() <= 1, "downstream output differs by more than one FP16 step"
        print("Direct GDP projection passed 480 cases and 2400 bitwise comparisons")
        print(f"Output GEMM differed by one FP16 step at {(a != b).sum().item()} of {a.numel()} values")


if __name__ == "__main__":
    prop = torch.cuda.get_device_properties(0)
    if (prop.major, prop.minor, prop.multi_processor_count) != (8, 6, 82):
        print("This test expects the RTX 3090 split schedule")
        raise SystemExit(0)
    if "--child" in sys.argv:
        with torch.inference_mode(), open(sys.argv[2], "wb") as outputs:
            print(json.dumps(dict(cases(outputs))))
    else:
        run()
