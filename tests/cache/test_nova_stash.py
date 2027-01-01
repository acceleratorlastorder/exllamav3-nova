"""Pinned checkpoint storage is opt-in. A stash is readable when stash_layers returns."""
from types import SimpleNamespace
import gc

import pytest
import torch

from exllamav3.cache import recurrent
from exllamav3.modules import gated_delta_net as gdn


def test_budget_counts_outstanding_slabs():
    pool = recurrent.HostPool(1)
    first = pool.take((256, 1024), torch.float32, pin = True)
    assert first.is_pinned()
    first.fill_(7)
    pool.release()
    assert not pool.take((32,), torch.float16, pin = True).is_pinned()
    assert first.min().item() == 7
    del first
    gc.collect()
    assert pool.take((32,), torch.float16, pin = True).is_pinned()
    assert not pool.take((1024, 1024), torch.float32, pin = True).is_pinned()


@pytest.mark.nogpu
def test_allocation_failure_disables_pinning(monkeypatch):
    pool = recurrent.HostPool(1)
    empty = torch.empty

    def fail_pinned(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("no pinned RAM")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pinned)
    with pytest.warns(UserWarning, match = "no pinned RAM"):
        out = pool.take((128,), torch.float32, pin = True)
    assert not out.is_pinned() and not pool.slab_bytes
    assert out.device.type == "cpu" and out.count_nonzero().item() == 0


@pytest.mark.nogpu
def test_pageable_buffers_ignore_default_device():
    pool = recurrent.HostPool(0)
    with torch.device("meta"):
        buf = pool.take((8, 32), torch.float16)
        zero = pool.take((0,), torch.float32)
    assert buf.device.type == "cpu" and buf.count_nonzero().item() == 0
    assert zero.device.type == "cpu" and zero.numel() == 0


@pytest.mark.parametrize("budget", [0, 1])
def test_checkpoint_ready_on_return(device, monkeypatch, budget):
    pool = recurrent.HostPool(budget)
    monkeypatch.setattr(recurrent, "host_pool", pool)
    monkeypatch.setattr(gdn, "host_pool", pool)
    state = SimpleNamespace(slot = 0, position = 32, parity = 1)
    layer = object.__new__(gdn.GDNLayerState)
    layer.module = SimpleNamespace(conv_kernel_size = 4)
    with torch.cuda.stream(torch.cuda.Stream(device = device)):
        layer.recurrent_state = torch.zeros(2, 256, 512, device = device)
        layer.conv_state = torch.empty(1, 1024, 11, device = device, dtype = torch.bfloat16)
        for n in range(2):
            layer.recurrent_state[1].fill_(n + 1)
            layer.conv_state.fill_(n - 1)
            snap = gdn.GDNState.stash_layers(state, {0: layer})
            rec, conv = snap[0]
            assert rec.is_pinned() == conv.is_pinned() == bool(budget)
            assert torch.all(rec == n + 1) and torch.all(conv == n - 1)
            assert conv.shape == (1024, 4)
            if budget:
                assert rec.untyped_storage() is conv.untyped_storage()
                assert rec.data_ptr() + rec.nbytes <= conv.data_ptr()
            pool.give(snap)
    assert pool.reused == 2
