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


@pytest.fixture(autouse = True)
def default_checkpoint_mode(monkeypatch):
    monkeypatch.delenv("EXL3_NOVA_EDIT_CHECKPOINT", raising = False)
    monkeypatch.delenv("EXL3_NOVA_SHORT_CHECKPOINT", raising = False)
    monkeypatch.delenv("EXL3_NOVA_DEFER_CHECKPOINT", raising = False)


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
             allocated_pages = [NS(kv_position = PAGE_SIZE, phash = i) for i in range(end // PAGE_SIZE + 1)])
    job = NS(generator = gen, recurrent_state = PairedState(target), sequences = [seq], cached_pages = 0,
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


@pytest.mark.parametrize("fail", [True, False])
def test_deferred_copy_is_private_until_every_stream_finishes(monkeypatch, fail):
    start, end = 25088, 25088 + 670
    job, seq, layers = example(monkeypatch, end)
    job.cached_pages = start // PAGE_SIZE
    seq.kv_position = job.recurrent_state.target.position = start
    monkeypatch.setenv("EXL3_NOVA_SHORT_CHECKPOINT", "1")
    buf = torch.empty(160, dtype = torch.uint8)
    monkeypatch.setattr(nova_checkpoint, "_staging_area", lambda size: nova_checkpoint._Transfer(buf))
    assert inline_checkpoint(job, seq, start, end, start + 512).transfer is None
    monkeypatch.setenv("EXL3_NOVA_DEFER_CHECKPOINT", "1")
    snapshot = inline_checkpoint(job, seq, start, end, start + 512)
    streams = iter([11, 22])
    done = set()

    class Event:
        def record(self, stream):
            self.stream = stream

        def synchronize(self):
            assert not job.generator.recurrent_cache
            if fail and self.stream == 22:
                raise RuntimeError("Incomplete transfer")
            done.add(self.stream)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: next(streams))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    for key, layer in layers.items():
        snapshot.capture(key, layer)
        layer.recurrent_state.fill_(-1)
        layer.conv_state.fill_(-1)
    assert not done and not job.generator.recurrent_cache
    assert snapshot.transfer.offset == buf.numel()
    seq.kv_position = job.recurrent_state.target.position = end
    if fail:
        with pytest.raises(RuntimeError, match="Incomplete transfer"):
            snapshot.publish(job, seq)
        assert not job.generator.recurrent_cache
        return
    snapshot.publish(job, seq)
    assert done == {11, 22} and snapshot.transfer is None
    buf.zero_()
    saved = job.generator.recurrent_cache[snapshot.boundary // PAGE_SIZE - 1]["target"]
    for i in range(2):
        scan, ring = saved[i, 0]
        assert torch.equal(scan, torch.arange(12, 16).view(1, 4).float() + i)
        assert torch.equal(ring, torch.arange(24, 48).view(4, 6)[:, :4].float() + i)


def test_deferred_copy_allocation_fallback(monkeypatch):
    def unavailable(*args, **kwargs):
        assert kwargs["pin_memory"]
        raise MemoryError

    monkeypatch.setattr(torch, "empty", unavailable)
    assert nova_checkpoint._staging_area(160) is None
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("unexpected allocation"))
    assert nova_checkpoint._staging_area(0) is None
    assert nova_checkpoint._staging_area(32 * 1024**2 + 1) is None


@pytest.mark.parametrize("start,rows", [
    (0, 8193), (0, 16383), (0, 32513), (0, 32767),
    (25088, 289), (25088, 670), (25088, 4095), (25088, 4595), (25088, 8191),
])
def test_gdn_forward_splits_at_prefix_and_processes_tail_once(monkeypatch, start, rows):
    end = start + rows
    job, seq, layers = example(monkeypatch, end)
    if start:
        monkeypatch.setenv("EXL3_NOVA_SHORT_CHECKPOINT", "1")
        job.cached_pages = start // PAGE_SIZE
        seq.kv_position = job.recurrent_state.target.position = start
    cut = end // PAGE_SIZE * PAGE_SIZE
    snapshot = inline_checkpoint(job, seq, start, end, cut)
    assert snapshot.offset == cut - start and snapshot.earlier is None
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
    x = torch.arange(start + 1, end + 1).float().view(1, -1, 1)
    assert torch.equal(module.forward(x, params), x + 1)
    assert sum(calls[:-1]) == cut - start and calls[-1] == end - cut
    assert 0 < min(calls) <= max(calls) <= 4096
    assert all((v == cut).all() for v in snapshot.saved[(0, 0)])
    assert (layer.recurrent_state[3] == end).all() and (layer.conv_state[1] == end).all()
    del params["_nova_checkpoint"]
    calls.clear()
    assert torch.equal(module.forward(x, params), x + 1)
    assert calls == [min(4096, end - t) for t in range(start, end, 4096)]


@pytest.mark.parametrize("rows", [128, 256, 257, 272, 288, 512, 4096, 4128, 8192, 8193])
def test_short_checkpoint_retains_fallback(monkeypatch, rows):
    monkeypatch.setenv("EXL3_NOVA_SHORT_CHECKPOINT", "1")
    start, end = 25088, 25088 + rows
    job, seq, _ = example(monkeypatch, end)
    job.cached_pages = start // PAGE_SIZE
    seq.kv_position = job.recurrent_state.target.position = start
    assert inline_checkpoint(job, seq, start, end, end // PAGE_SIZE * PAGE_SIZE) is None


def test_short_checkpoint_requires_opt_in_and_prefix_hit(monkeypatch):
    start, end = 32768, 32768 + 670
    job, seq, _ = example(monkeypatch, end)
    seq.kv_position = job.recurrent_state.target.position = start
    job.cached_pages = start // PAGE_SIZE
    def build():
        return inline_checkpoint(job, seq, start, end, start + 512)

    assert build() is None
    monkeypatch.setenv("EXL3_NOVA_EDIT_CHECKPOINT", "1")
    assert build() is None
    monkeypatch.setenv("EXL3_NOVA_SHORT_CHECKPOINT", "1")
    assert build().earlier is None
    job.cached_pages -= 1
    assert build() is None
    job.cached_pages = 0
    assert build() is None
    job, seq, _ = example(monkeypatch, 670)
    assert inline_checkpoint(job, seq, 0, 670, 512) is None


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


@pytest.mark.parametrize("start", [0, 25088, 32768, 65536])
def test_extra_checkpoint_following_actual_scan(monkeypatch, start):
    monkeypatch.setenv("EXL3_NOVA_EDIT_CHECKPOINT", "1")
    end = start + 25246
    job, seq, layers = example(monkeypatch, end)
    target = job.recurrent_state.target
    seq.kv_position = target.position = start
    target.cache.get_recurrent_layer = layers.__getitem__
    snap = inline_checkpoint(job, seq, start, end, start + 25088)
    assert snap.earlier.boundary == start + 24576
    calls = []

    def chunk(xs, params, conv, scan, slots, rows, *args):
        calls.append(len(xs[0]))
        last = xs[0, -1, 0].item()
        scan[rows[0]].fill_(last)
        conv[slots[0]].fill_(last)
        return xs

    params = dict(recurrent_states = [target], recurrent_slots = torch.tensor([1]),
                  recurrent_slots_scan = torch.tensor([3]), _nova_checkpoint = snap)
    x = torch.arange(start + 1, end + 1).float().view(1, -1, 1)
    for (idx, _), layer in layers.items():
        module = layer.module
        module.layer_idx, module.device, module.num_k_heads = idx, torch.device("cpu"), 1
        module._lora_epoch = gdn.lora_epoch.value
        module.conv1d_weight = module.conv1d_weight_flat = torch.ones(4)
        module.dt_bias_bc = module.out_dtype = None
        module.bc_split = module.tp_reduce = False
        module._forward_chunk = chunk
        assert torch.equal(module.forward(x, params), x)
        assert (layer.recurrent_state[3] == end).all()
    assert calls == ([4096] * 6 + [512, 158]) * 2
    seq.kv_position = target.position = end
    assert not job.generator.recurrent_cache
    snap.publish(job, seq)
    assert job.last_recurrent_checkpoint_pos == start + 25088
    for pos in [start + 24576, start + 25088]:
        entry = job.generator.recurrent_cache[pos // PAGE_SIZE - 1]
        assert entry["position"] == entry["target"]["position"] == pos
        target.slot, target.parity, target.position = 0, 0, pos
        target.unstash(entry["target"])
        for layer in layers.values():
            assert (layer.recurrent_state[0] == pos).all()
            assert (layer.conv_state[0, :, :4] == pos).all()
            assert (layer.recurrent_state[3] == end).all()


@pytest.mark.parametrize("issue", ["missing_early", "missing_last", "short_early", "short_last"])
def test_extra_pair_rejects_incomplete_state(monkeypatch, issue):
    monkeypatch.setenv("EXL3_NOVA_EDIT_CHECKPOINT", "1")
    job, seq, layers = example(monkeypatch)
    snap = inline_checkpoint(job, seq, 0, 32767, 32512)
    assert snap.earlier.boundary == 28672
    for which, state in [("early", snap.earlier), ("last", snap)]:
        for key, layer in layers.items():
            if key != (0, 0) or issue != "missing_" + which:
                state.capture(key, layer)
        if issue == "short_" + which:
            seq.allocated_pages[state.boundary // PAGE_SIZE - 1].kv_position -= 1
    seq.kv_position = job.recurrent_state.target.position = 32767
    with pytest.raises(RuntimeError):
        snap.publish(job, seq)
    assert not job.generator.recurrent_cache


def test_extra_checkpoint_guards(monkeypatch):
    job, seq, _ = example(monkeypatch)
    def build():
        return inline_checkpoint(job, seq, 0, 32767, 32512)
    monkeypatch.delenv("EXL3_NOVA_EDIT_CHECKPOINT", raising = False)
    assert build().earlier is None
    monkeypatch.setenv("EXL3_NOVA_EDIT_CHECKPOINT", "1")
    cache = job.generator.recurrent_cache
    cache.max_size = 319
    assert build().earlier is None
    cache.max_size = 320
    assert build().earlier is not None
    cache.disk_tier = object()
    assert build().earlier is None
    cache.disk_tier = None
    cache[999] = {"checkpoint_size": 160}
    assert build().earlier is None
    cache.max_size = 640
    cache[111] = {"checkpoint_size": 160}
    assert build().earlier is None
    job, seq, _ = example(monkeypatch, 8193)
    assert inline_checkpoint(job, seq, 0, 8193, 8192).earlier is None


def test_resumed_prefill_retains_fallback(monkeypatch):
    start, end = 25088, 39140
    job, seq, _ = example(monkeypatch, end)
    seq.kv_position = job.recurrent_state.target.position = start
    def build():
        return inline_checkpoint(job, seq, start, end, end // PAGE_SIZE * PAGE_SIZE)

    assert build() is None
    monkeypatch.setenv("EXL3_NOVA_EDIT_CHECKPOINT", "1")
    assert build().earlier.boundary == start + 12288
    job.generator.recurrent_cache.max_size = 319
    assert build() is None
    job.generator.recurrent_cache.max_size = 320
    job.generator.recurrent_cache.disk_tier = object()
    assert build() is None
    job.generator.recurrent_cache.disk_tier = None
    job.recurrent_state.target.last_history = 1
    assert build() is None
