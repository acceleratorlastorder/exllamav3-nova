"""Check five-row NemoChonk GDP against the stock sliced GEMM, causal conv and expansion.

Run on an otherwise idle SM86 GPU with the rebuilt native extension. The
test uses the actual C++ graph builder and synthetic, full-width projections.
"""
import os
import torch
from exllamav3.ext import exllamav3_ext as ext


def check(enabled, *, adapter=False, reordered=False):
    torch.manual_seed(8091)
    device = torch.device("cuda:0")
    bf, fp, half = torch.bfloat16, torch.float32, torch.float16
    widths = [3072, 9216, 4608, 1536]
    conv_dim = sum(widths[:3])
    slices = [(j, i) for j, n in enumerate(widths) for i in range(0, n, 1536)]
    if reordered:
        # A valid bundle, but outside the canonical layout accepted by GDN5.
        slices.reverse()
    guards = []

    def buffer(*shape, dtype=fp):
        return torch.empty(shape, dtype=dtype, device=device)

    def guarded(*shape, dtype=fp):
        size = torch.Size(shape).numel()
        buf = buffer(size + 512, dtype=dtype).fill_(-51)
        guards.append(buf)
        return buf[256:-256].view(shape)

    def ptr(items):
        return torch.tensor(items, dtype=torch.long, device=device)

    def ints(items):
        return torch.tensor(items, dtype=torch.int, device=device)

    def linear(k, n):
        codes = torch.randint(-32768, 32768, (k // 16, n // 16, 96),
                              dtype=torch.int16, device=device)
        suh = buffer(k, dtype=half).normal_().sign_()
        svh = buffer(n, dtype=half).normal_().sign_().mul_(0.03125)
        bc = ext.BC_LinearEXL3(codes, suh, svh, 6, None, False, True, buffer(1, k, dtype=half))
        return bc, codes, suh, svh

    projections = [linear(3072, n) for n in widths]
    output = linear(1536, 3072)
    bcs = [p[0] for p in projections]
    if adapter:
        bcs[0].set_lora(buffer(8, 3072, dtype=half).normal_(std=0.05),
                        buffer(8, 3072, dtype=half).normal_(std=0.05))
    # Each 16-column group consists of 96 packed int16 words.
    trellis = ptr([projections[j][1].data_ptr() + 12 * i for j, i in slices])
    suh = ptr([p[2].data_ptr() for p in projections])
    svh = ptr([projections[j][3].data_ptr() + 2 * i for j, i in slices])
    meta = torch.tensor([[j, i, 1536, widths[j], j] for j, i in slices],
                        dtype=torch.int).T.contiguous()
    sizes, strides, src = [v.to(device) for v in meta[2:]]
    weight = buffer(conv_dim, 4, dtype=bf).normal_()
    ba = buffer(96, 3072, dtype=half).normal_(std=0.01)
    bp = ext.BC_LinearFP16(ba[:72].T.contiguous(), None)
    ap = ext.BC_LinearFP16(ba[72:].T.contiguous(), None)
    norm = ext.BC_GatedRMSNorm(buffer(64).fill_(1), 1e-6, 0.0, 1)
    count = 0
    for bias in (None, buffer(conv_dim, dtype=bf).normal_()):
        layer = ext.BC_GatedDeltaNetSplit(
            *bcs, output[0], ba, None, bp, ap, buffer(24, dtype=bf).zero_(), buffer(24).zero_(),
            24, 24, 128, 64, 3, False, 0., weight, bias, norm, 1.)
        layer.set_qkvz_bundle(trellis, suh, svh, meta, 6., False, True)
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
            dest = ptr([refs[j].data_ptr() + 4 * i for j, i in slices])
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
                ext.exl3_mgemm(x, trellis, carrier, suh, xh, svh, None, None, 6, -1,
                               False, True, -1, -1, 0, 1, sizes, dest, strides, src, 4)
                if adapter:
                    base_q = refs[0].clone()
                    bcs[0].run_lora(x, refs[0].unsqueeze(0))
                    assert not torch.equal(base_q, refs[0]), "Q adapter had no effect"
                ref_packed = torch.cat(refs[:3], dim=-1).unsqueeze(0)
                ext.cuda_causal_conv1d_update(ref_packed, ref_h, slot, weight, bias, ref_raw,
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
            for t in guards:
                assert (t[:256] == -51).all() and (t[-256:] == -51).all()
            guards.clear()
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
