"""Compare compact GDP output and all state slots to the native scan on SM86."""
import os
import torch
from exllamav3.ext import exllamav3_ext as ext
from gdp_fixture import GDPFixture, bf, buffer, conv_dim, fp, half, ints, widths


def check(enabled):
    fixture = GDPFixture()
    guarded = fixture.guarded
    count = 0
    layer = fixture.layer()
    for rows in range(1, 17):
        for history in (False, True):
            q, k, v, z = [buffer(1, rows, n) for n in widths]
            expanded = guarded(1, rows * 3, 7680, dtype=bf)
            beta = buffer(1, rows * 3, 24, dtype=bf)
            g = buffer(1, rows * 3, 24)
            full = guarded(1, rows * 3, 24, 64, dtype=bf)
            compact = guarded(1, rows, 24, 64, dtype=bf)
            layer.configure_slot_gdp(
                1, rows, history, q, k, v, buffer(1, rows, conv_dim), z.view(1, rows, 24, 64),
                buffer(1, rows, 96), beta, g, buffer(1, rows, conv_dim, dtype=bf), expanded,
                full, compact, buffer(1, rows, 1536, dtype=half),
                *[buffer(rows, 3072, dtype=half) for _ in widths], buffer(rows, 1536, dtype=half))
            # Keep old pointers alive, exercise eager launch, capture, replays,
            # a different state stride and FP16 fallback, then replay again.
            keep = []
            for index, (stride, dtype) in enumerate(((1, fp), (1, fp), (1, fp), (1, fp),
                                                      (2, fp), (1, half), (1, fp))):
                x = buffer(1, rows, 3072, dtype=half).normal_(std=0.05)
                h = buffer(3, conv_dim, 20, dtype=bf).normal_()
                slot = ints([index % 3])
                scan = ints([3 + (index + 1) % 3])
                state = guarded(6, stride, 24, 128, 64, dtype=dtype).normal_(std=0.05)
                y = guarded(1, rows, 3072, dtype=half)
                keep.append((x, h, slot, scan, state, y))
                base = slot if history else None
                expected = state.clone()
                ref = torch.empty_like(full)
                full.fill_(float('nan'))
                compact.fill_(float('nan'))
                layer.run_bszN(x, y, h, state, slot, scan, history, base, False)
                ext.cuda_recurrent_gated_delta_rule(
                    expanded, g, beta, expected, ref, 24, 24, 128, 64, scan, history, base)
                tag = (rows, history, index)
                assert torch.equal(state.view(torch.int16), expected.view(torch.int16)), ("state mismatch", tag)
                got = full[:, 2::3] if rows == 1 else compact
                assert torch.equal(got.view(torch.int16), ref[:, 2::3].view(torch.int16)), ("output mismatch", tag)
                assert torch.isfinite(y).all(), tag
                if enabled and dtype == fp:
                    # Width one aliases the third output in the expanded scratch.
                    skip = full[:, :2] if rows == 1 else full
                    assert skip.isnan().all(), ("compact path missing", tag)
                else:
                    assert torch.equal(full, ref), ("fallback missing", tag)
                count += 1
            fixture.check_guards()
    print(f"Compact scan enabled={enabled}  {count} exact state and output comparisons passed")


if __name__ == "__main__":
    prop = torch.cuda.get_device_properties(0)
    if (prop.major, prop.minor) != (8, 6):
        print("Compact GDP scan requires SM86")
        raise SystemExit(0)
    with torch.inference_mode():
        check(os.getenv("EXL3_NOVA_SCAN") == "1")
