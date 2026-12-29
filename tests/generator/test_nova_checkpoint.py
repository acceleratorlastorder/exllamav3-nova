"""A partial prompt page must never contaminate the checkpoint for a reusable prefix."""
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.cache.recurrent import PairedState, RecurrentCache
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator import nova_checkpoint
from exllamav3.generator.nova_checkpoint import inline_checkpoint
from exllamav3.modules import gated_delta_net as gdn

pytestmark = pytest.mark.nogpu


def example(monkeypatch, end = 32767):
    monkeypatch.setattr(gdn, "_gdn_sub_chunk", 4096)
    monkeypatch.setattr(nova_checkpoint, "_single_sm86", lambda layers: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    model = type("NemoChonkModel", (), {"loaded_tp": False})()
    layers = {}
    for i in range(2):
        layer = object.__new__(gdn.GDNLayerState)
        layer.module = object.__new__(gdn.GatedDeltaNet)
        layer.module.conv_kernel_size = 4
        layer.recurrent_state = torch.arange(16).view(4, 4).float() + i
        layer.conv_state = torch.arange(48).view(2, 4, 6).float() + i
        layers[(i, 0)] = layer
    target = object.__new__(gdn.GDNState)
    target.cache = NS(get_all_recurrent_layers = lambda: layers, model = model)
    target.position, target.slot, target.parity = 0, 1, 1
    target.exported, target.last_history, target.checkpoint_size = False, 0, 160
    gen = NS(model = model, pipeline = None, max_batch_size = 1, mtp_draft = True,
             draft_model = type("NemoChonkMTPModel", (), {})(),
             recurrent_cache = RecurrentCache(model))
    seq = NS(sequence_ids = range(end + 1), input_ids = range(end + 1), kv_position = 0,
             allocated_pages = [NS(kv_position = PAGE_SIZE, phash = i) for i in range(128)])
    job = NS(generator = gen, recurrent_state = PairedState(target), sequences = [seq],
             time_first_token = None, embeddings = [], last_recurrent_checkpoint_pos = None)
    return job, seq, layers


@pytest.mark.parametrize("end", [8193, 16383, 32513, 32767])
def test_snapshot_survives_live_tail(monkeypatch, end):
    job, seq, layers = example(monkeypatch, end)
    cut = end // PAGE_SIZE * PAGE_SIZE
    snapshot = inline_checkpoint(job, seq, 0, end, cut)
    state = job.recurrent_state
    for key, layer in layers.items():
        snapshot.capture(key, layer)
        layer.recurrent_state.fill_(-1)
        layer.conv_state.fill_(-1)
    assert not job.generator.recurrent_cache
    seq.kv_position = state.target.position = end
    snapshot.publish(job, seq)
    assert job.last_recurrent_checkpoint_pos == cut
    assert state.position == end
    cached = job.generator.recurrent_cache[cut // PAGE_SIZE - 1]
    assert cached["position"] == cached["target"]["position"] == cut
    assert cached["checkpoint_size"] == cached["target"]["checkpoint_size"] == 160
    state.target.slot, state.target.parity, state.target.position = 0, 0, cut
    state.target.unstash(cached["target"])
    for (i, _), layer in layers.items():
        assert torch.equal(layer.recurrent_state[0], torch.arange(12, 16).float() + i)
        assert torch.equal(layer.conv_state[0, :, :4], torch.arange(24, 48).view(4, 6)[:, :4].float() + i)
        assert (layer.conv_state[0, :, 4:] == -1).all()
        assert (layer.recurrent_state[3] == -1).all()


def test_incomplete_capture_is_never_published(monkeypatch):
    job, seq, layers = example(monkeypatch)
    snap = inline_checkpoint(job, seq, 0, 32767, 32512)
    snap.capture((0, 0), layers[(0, 0)])
    with pytest.raises(RuntimeError):
        snap.capture((0, 0), layers[(0, 0)])
    with pytest.raises(RuntimeError):
        snap.publish(job, seq)
    snap.capture((1, 0), layers[(1, 0)])
    with pytest.raises(RuntimeError):
        snap.publish(job, seq)
    seq.kv_position = job.recurrent_state.target.position = 32767
    seq.allocated_pages[126].kv_position -= 1
    with pytest.raises(RuntimeError):
        snap.publish(job, seq)
    assert not job.generator.recurrent_cache


@pytest.mark.parametrize("end", [8193, 16383, 32513, 32767])
def test_gdn_forward_splits_at_prefix_and_processes_tail_once(monkeypatch, end):
    job, seq, layers = example(monkeypatch, end)
    cut = end // PAGE_SIZE * PAGE_SIZE
    snapshot = inline_checkpoint(job, seq, 0, end, cut)
    target = job.recurrent_state.target
    target.cache.get_recurrent_layer = layers.__getitem__
    layer = layers[(0, 0)]
    module = layer.module
    module.layer_idx = 0
    module.device = torch.device("cpu")
    module.num_k_heads = 1
    module._lora_epoch = gdn.lora_epoch.value
    module.conv1d_weight = module.conv1d_weight_flat = torch.ones(4)
    module.dt_bias_bc = module.out_dtype = None
    module.bc_split = module.tp_reduce = False
    calls = []

    # Keep the real forward loop and host stash. Replace only the GPU work
    # with a counter for the last row seen by the scan and the convolution.
    def chunk(xs, params, conv, scan, slots, rows, *args):
        calls.append(len(xs[0]))
        last = xs[0, -1, 0].item()
        scan[rows[0]].fill_(last)
        conv[slots[0]].fill_(last)
        return xs + 1

    module._forward_chunk = chunk
    params = dict(recurrent_states = [target], recurrent_slots = torch.tensor([1]),
                  recurrent_slots_scan = torch.tensor([3]), _nova_checkpoint = snapshot)
    x = torch.arange(1, end + 1).float().view(1, -1, 1)
    assert torch.equal(module.forward(x, params), x + 1)
    assert sum(calls[:-1]) == cut and calls[-1] == end - cut
    assert 0 < min(calls) <= max(calls) <= 4096
    assert all((v == cut).all() for v in snapshot.saved[(0, 0)])
    assert (layer.recurrent_state[3] == end).all() and (layer.conv_state[1] == end).all()
    del params["_nova_checkpoint"]
    calls.clear()
    assert torch.equal(module.forward(x, params), x + 1)
    assert calls == [min(4096, end - t) for t in range(0, end, 4096)]


def test_inline_fallbacks(monkeypatch):
    job, seq, layers = example(monkeypatch)
    gen = job.generator
    state = job.recurrent_state
    def eligible():
        return inline_checkpoint(job, seq, 0, 32767, 32512)
    assert eligible()
    for obj, key, value in (
        (job, "sequences", [seq, seq]), (job, "time_first_token", 1), (job, "embeddings", [1]),
        (gen, "pipeline", object()), (gen, "max_batch_size", 2), (gen.model, "loaded_tp", True),
        (gen, "mtp_draft", False), (gen, "draft_model", None),
        (state, "draft", object()), (state.target, "exported", True), (state.target, "position", 256),
        (gen.recurrent_cache, "max_size", 1), (gdn, "_gdn_sub_chunk", 0),
        (torch, "are_deterministic_algorithms_enabled", lambda: True),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, key, value)
            assert eligible() is None
    for start, end, cut in ((256, 32767, 32512), (0, 32767, 32513), (0, 32767, 32256),
                             (0, 32512, 32512), (0, 4095, 3840)):
        assert inline_checkpoint(job, seq, start, end, cut) is None
    layers[(1, 0)] = object()
    assert eligible() is None
