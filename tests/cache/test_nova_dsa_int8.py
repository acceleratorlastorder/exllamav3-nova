"""DSA index storage is independent of the main Q4 K/V data."""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.qsa_indexer import DSAIndexer


@pytest.fixture
def sm86(device):
    if torch.version.hip is not None or torch.cuda.get_device_capability(device) != (8, 6):
        pytest.skip("Nova DSA is specific to SM86")
    return device


def _index(arch = "NemoChonkForConditionalGeneration", topk = 2048):
    return DSAIndexer(
        SimpleNamespace(arch_string = arch), "m", 384, 4, 128, topk,
        submodules = dict.fromkeys(DSAIndexer._tp_submodules),
    )


@pytest.mark.nogpu
def test_dsa_opt_in(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.delenv("EXL3_NOVA_DSA_INT8", raising = False)
    monkeypatch.delenv("EXL3_NOVA_DSA_VERIFY", raising = False)
    assert not _index().nova_int8 and not _index().nova_dsa_verify
    monkeypatch.setenv("EXL3_NOVA_DSA_VERIFY", "1")
    assert not _index().nova_int8 and _index().nova_dsa_verify
    monkeypatch.setenv("EXL3_NOVA_DSA_INT8", "1")
    assert _index().nova_int8 and _index().nova_dsa_verify
    assert not _index(arch = "other").nova_int8
    assert not _index(topk = 1024).nova_int8
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert not _index().nova_int8 and not _index().nova_dsa_verify
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    assert not _index().nova_int8 and not _index().nova_dsa_verify


@pytest.mark.nogpu
def test_dsa_page_format_and_size():
    count = 2 * PAGE_SIZE
    idx = SimpleNamespace(head_dim = 128, compress_ratio = 1, nova_int8 = True)
    attn = SimpleNamespace(qsa_indexer = idx, num_kv_heads = 1, head_dim = 256, layer_idx = 0)
    args = None, attn, 0, count
    assert CacheLayer_qsa(*args).pooled_dtype == torch.half
    assert CacheLayer_qsa_quant(*args, 4, 8).pooled_dtype == torch.half
    assert CacheLayer_qsa_quant(*args, 4, 4, sysmem = True, hot_tokens = 0).pooled_dtype == torch.half
    layer = CacheLayer_qsa_quant(*args, 4, 4)
    idx.nova_int8 = False
    base = CacheLayer_qsa_quant(*args, 4, 4)
    assert base.storage_size() - layer.storage_size() == count * (256 - 144)
    layer.alloc(torch.device("cpu"))
    assert layer.raw_k is layer.pooled and layer.pooled.dtype == torch.int8
    assert layer.storage_size() == sum(t.nbytes for t in layer.get_tensors())
    assert sum(t is layer.pooled for t in layer.get_archive_tensors()) == 1
    layer.pooled[0].random_(-127, 128)
    layer.copy_page(layer, 0, 1, 13)
    assert torch.equal(layer.pooled[0, :13], layer.pooled[1, :13])
    assert not layer.pooled[1, 13:].any()
    with pytest.raises(ValueError, match = "index formats"):
        layer.copy_page(base, 0, 1, PAGE_SIZE)


@torch.inference_mode()
def test_dsa_int8_paged_append(sm86):
    from exllamav3.modules.attention_fn.dsa_triton import _dsa_append_i8_kernel, dsa_unpack_i8

    device = sm86
    # Two distinct jobs, both crossing into a nonadjacent physical page.
    bt = torch.tensor([[3, 0], [1, 4]], dtype = torch.int32, device = device)
    starts = torch.tensor([PAGE_SIZE - 1, PAGE_SIZE - 3], dtype = torch.int32, device = device)
    plane = torch.full((5 * PAGE_SIZE, 144), -11, dtype = torch.int8, device = device)
    x = torch.randn((2, 7, 128), generator = torch.Generator().manual_seed(57)).half().to(device)
    x[0, 0].zero_()
    x[1, 3, :3] = torch.tensor([127., 0.5, -0.5], device = device)
    with torch.cuda.device(device):
        _dsa_append_i8_kernel[(14,)](x, plane, bt, starts, 2, 7, PAGE_SIZE, num_warps = 1)
    changed = torch.zeros(len(plane), dtype = torch.bool, device = device)
    for b, start in enumerate(starts.tolist()):
        pos = start + torch.arange(7, device = device)
        rows = bt[b, pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
        changed[rows] = True
        groups = x[b].float().view(7, 8, 16)
        scale = (groups.abs().amax(-1) / 127).clamp(min = 2 ** -24).half()
        q = (groups.abs() / scale.unsqueeze(-1) + 0.5).floor().clamp(max = 127) * groups.sign()
        packed = plane[rows].contiguous()
        assert torch.equal(packed[:, :128], q.view(7, 128).to(torch.int8))
        assert torch.equal(packed[:, 128:].view(torch.half), scale)
        got = dsa_unpack_i8(plane, bt[b], start + 7, PAGE_SIZE)
        assert torch.equal(got[start:], (q.half() * scale.unsqueeze(-1)).view(7, 128))
    assert (plane[~changed] == -11).all()


@torch.inference_mode()
def test_dsa_int8_selection(sm86):
    from exllamav3.modules.attention_fn.dsa_triton import dsa_indexer_scores

    device = sm86
    idx = _index()
    count = 32768 + 17  # Cross a score tile and stop partway through a page.
    gen = torch.Generator().manual_seed(42)
    pages = (count + PAGE_SIZE - 1) // PAGE_SIZE
    bt = torch.randperm(pages, generator = gen, dtype = torch.int32).to(device)
    packed = torch.randint(-127, 128, (pages * PAGE_SIZE, 144), dtype = torch.int8, generator = gen).to(device)
    scales = packed[:, 128:].view(torch.half)
    scales.copy_((torch.rand(scales.shape, generator = gen) * 0.02).half())
    decoded = (packed[:, :128].half().view(-1, 8, 16) * scales.unsqueeze(-1)).view(-1, 128)
    logical = decoded.view(pages, PAGE_SIZE, 128)[bt.long()].view(-1, 128)[:count]
    q = torch.randn((256, 4, 128), generator = gen).half().to(device)
    w = torch.randn((256, 4), generator = gen).half().to(device)
    for n in (1, 4, 19):
        def scores(pool):
            backing = torch.empty((n, pages * PAGE_SIZE), dtype = torch.float, device = device)
            return dsa_indexer_scores(q[:n], w[:n], pool, count - n, 1, count, backing,
                                      block_table = bt, epp = PAGE_SIZE)
        actual = scores(packed)
        torch.testing.assert_close(actual, scores(decoded), atol = 1e-5, rtol = 1e-5)
        assert torch.isneginf(actual).sum().item() == n * (n - 1) // 2
    # The large-batch path gathers once and reuses the ordinary fp16 scoring kernel.
    args = count - len(q), count
    got = idx._select_row_indices(q, w, packed, *args, bt, 2048)
    ref = idx._select_row_indices(q, w, logical, *args, None, 2048)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_dsa_verify_exact_scores(sm86, packed):
    from exllamav3.modules.attention_fn.dsa_triton import (
        _dsa_append_i8_kernel, _dsa_indexer_fewq_kernel, _dsa_indexer_verify_kernel,
    )

    gen = torch.Generator().manual_seed(19)
    count, pages = PAGE_SIZE * 17 - 3, 17
    width = pages * PAGE_SIZE
    bt = torch.randperm(pages, generator = gen, dtype = torch.int32).to(sm86)
    keys = torch.randn((width, 128), generator = gen).half().to(sm86)
    q = torch.randn((5, 4, 128), generator = gen).half().to(sm86)
    w = torch.randn((5, 4), generator = gen).half().to(sm86)
    with torch.cuda.device(sm86):
        if packed:
            z = torch.empty((width, 144), device = sm86, dtype = torch.int8)
            start = torch.zeros(1, dtype = torch.int32, device = sm86)
            _dsa_append_i8_kernel[(count,)](keys, z, bt, start, pages, count, PAGE_SIZE, num_warps = 1)
            keys = z
        for r in (2, 3, 4, 5):
            # A deliberately small grid forces multiple iterations. Keep padding untouched.
            grid = (r, 3)
            ref = torch.full((r, width), 123., device = sm86, dtype = torch.float)
            got = ref.clone()
            args = (count, r, count - r, count, bt, pages)
            kw = dict(S_stride = width, scale = 512 ** -0.5, BLOCK_N = 128, SEQ = r, EPP = PAGE_SIZE, num_stages = 2)
            _dsa_indexer_fewq_kernel[grid](
                q, w, keys, ref, *args, **kw, H_i = 4, H_pad = 16, D_i = 128, compress_rate = 1, num_warps = 8,
            )
            _dsa_indexer_verify_kernel[grid](
                q, w, keys, got, *args, **kw, GROUP = 4 if r <= 4 else 8, num_warps = 4 if packed else 8,
            )
            assert torch.equal(got, ref)
            assert (got[:, count:] == 123.).all()
