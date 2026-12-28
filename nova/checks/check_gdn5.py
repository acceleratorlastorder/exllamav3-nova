"""Check five-row NemoChonk GDP against the stock sliced GEMM, causal conv and expansion.

Run on an otherwise idle SM86 GPU with the rebuilt native extension. The
test uses the actual C++ graph builder and synthetic, full-width projections.
"""
import os
import torch
from exllamav3.ext import exllamav3_ext as ext
from gdp_fixture import GDPFixture, bf, buffer, conv_dim, device, half, ints, ptr, widths


def check(enabled, *, adapter=False, reordered=False):
    fixture = GDPFixture(adapter=adapter, reordered=reordered)
    guarded = fixture.guarded
    sizes, strides, src = [v.to(device) for v in fixture.meta[2:]]
    count = 0
    for bias in (None, buffer(conv_dim, dtype=bf).normal_()):
        layer = fixture.layer(bias)
        cases = ((5, True),) if reordered or adapter else ((5, False), (5, True), (6, True))
        for rows, history in cases:
            q, k, v, z = [guarded(1, rows, n) for n in widths]
            packed = guarded(1, rows, conv_dim)
            raw = guarded(1, rows, conv_dim, dtype=bf)
            expanded = guarded(1, rows * 3, 7680, dtype=bf)
            layer.configure_slot_gdp(
                1, rows, history, q, k, v, packed, z.view(1, rows, 24, 64),
                buffer(1, rows, 96), buffer(1, rows * 3, 24, dtype=bf), buffer(1, rows * 3, 24),
                raw, expanded, buffer(1, rows * 3, 24, 64, dtype=bf),
                buffer(1, rows, 24, 64, dtype=bf), buffer(1, rows, 1536, dtype=half),
                *[buffer(rows, 3072, dtype=half) for _ in widths], buffer(rows, 1536, dtype=half))
            refs = [buffer(rows, n) for n in widths]
            dest = ptr([refs[j].data_ptr() + 4 * i for j, i in fixture.slices])
            xh = buffer(4, rows, 3072, dtype=half)
            carrier = buffer(12, 1, 1536).expand(12, rows, 1536)
            ref_raw = buffer(1, rows, conv_dim, dtype=bf)
            ref_out = torch.empty_like(expanded)
            # Keep old pointers alive while changing them between graph launches.
            inputs = []
            for index, length in enumerate((20, 20, 20, 20, 4, 5, 8, 9, 12, 20)):
                x = buffer(1, rows, 3072, dtype=half).normal_(std=0.05)
                h = guarded(3, conv_dim, length, dtype=bf).normal_()
                slot = ints([index % 3])
                scan = ints([3 + index % 3])
                recurrent = buffer(6, 1, 24, 128, 64).zero_()
                y = guarded(1, rows, 3072, dtype=half)
                inputs.append((x, h, slot, scan, recurrent, y))
                ref_h = h.clone()
                ext.exl3_mgemm(x, fixture.trellis, carrier, fixture.suh, xh, fixture.svh,
                               None, None, 6, -1,
                               False, True, -1, -1, 0, 1, sizes, dest, strides, src, 4)
                if adapter:
                    base_q = refs[0].clone()
                    fixture.bcs[0].run_lora(x, refs[0].unsqueeze(0))
                    assert not torch.equal(base_q, refs[0]), "Q adapter had no effect"
                ref_packed = torch.cat(refs[:3], dim=-1).unsqueeze(0)
                ext.cuda_causal_conv1d_update(ref_packed, ref_h, slot, fixture.weight, bias, ref_raw,
                                              True, history, False, None, True)
                ext.gdp_expand_conv(ref_raw, ref_out, 24, 24, 128, 64, 3)
                for t in (q, k, v, z, packed, raw, expanded, y):
                    t.fill_(float('nan'))
                layer.run_bszN(x, y, h, recurrent, slot, scan, history, slot if history else None, adapter)
                for got, ref in zip((q, k, v, z), refs):
                    assert torch.equal(got[0], ref), "projection mismatch"
                assert torch.equal(h, ref_h), "conv state or neighboring slot changed"
                assert torch.equal(expanded, ref_out), "scan input mismatch"
                assert torch.isfinite(y).all() and torch.isfinite(recurrent).all()
                if enabled and rows == 5 and not (reordered or adapter):
                    assert packed.isnan().all() and raw.isnan().all(), "expected fused path"
                else:
                    assert torch.equal(packed, ref_packed) and torch.equal(raw, ref_raw), "expected fallback"
                count += 1
            fixture.check_guards()
    mode = "active LoRA" if adapter else "reordered slices" if reordered else f"enabled={enabled}"
    print(f"GDN5 {mode}  {count} exact comparisons passed including graph replay and fallback")


if __name__ == "__main__":
    prop = torch.cuda.get_device_properties(0)
    if (prop.major, prop.minor) != (8, 6) or prop.multi_processor_count < 72:
        print("GDN5 requires SM86 and at least 72 SMs")
        raise SystemExit(0)
    enabled = (os.getenv("EXL3_NOVA_GDN5") == "1" and
               not os.getenv("EXL3_GDN_FUSE_CONV", "1").startswith("0"))
    with torch.inference_mode():
        check(enabled)
        if enabled:
            check(enabled, reordered=True)
            check(enabled, adapter=True)
