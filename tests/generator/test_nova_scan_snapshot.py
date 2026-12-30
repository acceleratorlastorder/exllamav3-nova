"""Compare a checkpoint inside an SM86 GDP scan to two complete scans."""
import pytest
import torch

pytestmark = pytest.mark.cuda_only


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("cut,tail", [
    (256, 33), (256, 255), (512, 158), (768, 63), (1536, 99),
    (2048, 33), (2304, 254), (3584, 143), (3840, 255),
])
@torch.inference_mode()
def test_sm86_scan_snapshot(monkeypatch, device, cut, tail):
    if torch.cuda.get_device_capability(device) != (8, 6):
        pytest.skip("SM86 only")
    from exllamav3.generator.nova_checkpoint import ScanSnapshot
    from exllamav3.modules import nemo_gdp
    from exllamav3.modules.nova_conv import try_conv
    from exllamav3.modules.gated_delta_net_fn.conv1d import causal_conv1d_update

    monkeypatch.setattr(nemo_gdp, "_pack_enabled", True)
    rng = torch.Generator(device=device).manual_seed(521 + cut + tail)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, device=device, dtype=dtype, generator=rng)

    n = cut + tail
    x = rand(1, n, 16896, dtype=torch.float16)
    projections = tuple(t.contiguous() for t in x.split([3072, 9216, 4608], dim=-1))
    w = rand(16896, 4, dtype=torch.bfloat16)
    ring = rand(2, 16896, 20, dtype=torch.bfloat16)
    ref = ring.clone()
    slots = torch.tensor([1], device=device, dtype=torch.int32)
    for bad in (0, cut - 1, n, n + 256):
        assert try_conv(projections, w, ring, slots, bad) is None
    exact(ring, ref)
    before = causal_conv1d_update(x[:, :cut], ref, slots, w, None, token_major=True)
    saved = ref[1, :, :4].clone()
    after = causal_conv1d_update(x[:, cut:], ref, slots, w, None, token_major=True)
    q, k, v = try_conv(projections, w, ring, slots, cut)
    for actual, expected in zip((q, k, v), nemo_gdp.unpack(torch.cat((before, after), dim=1))):
        exact(actual, expected)
    exact(ring, ref)
    snapshot = ScanSnapshot(cut)
    snapshot.save_conv(projections)
    exact(snapshot.conv, saved)
    initial = rand(1, 24, 128, 64) * 0.2
    g = -rand(1, 3 * n, 24).abs() * 0.01
    beta = rand(1, 3 * n, 24).sigmoid().bfloat16()

    def scan(a, b, state, snap=None):
        rows = slice(3 * a, 3 * b)
        return nemo_gdp.compact(q[:, a:b], k[:, rows], v[:, rows], g[:, rows], beta[:, rows],
                                state, True, snapshot=snap)

    left, prefix = scan(0, cut, initial)
    right, final = scan(cut, n, prefix)
    out, end = scan(0, n, initial, snapshot)
    exact(snapshot.scan, prefix)
    exact(end, final)
    exact(out, torch.cat((left, right), dim=1))


@torch.inference_mode()
def test_host_staging_streams(device):
    from exllamav3.generator.nova_checkpoint import _staging_area

    a, b = [torch.cuda.Stream(device=device) for _ in range(2)]
    stage = _staging_area(3 * (8192 * 4 + 256 * 4 * 2))
    assert stage is not None and stage.buf.is_pinned()
    transfers = {}
    for i, stream in enumerate((a, b, a), 1):
        with torch.cuda.stream(stream):
            scan = torch.full((1, 8192), float(i), dtype=torch.float32, device=device)
            conv = torch.full((256, 20), float(i + 1), dtype=torch.bfloat16, device=device)
            transfers[i] = stage.enqueue(scan, conv[:, :4])
            scan.zero_()
            conv.zero_()
    assert len(stage.events) == 2 and stage.offset == stage.buf.numel()
    saved = stage.finish(transfers)
    stage.buf.zero_()
    for i, (scan, conv) in saved.items():
        assert (scan == i).all() and (conv == i + 1).all()
