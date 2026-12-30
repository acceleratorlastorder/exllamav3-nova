"""Save reusable page prefixes inside the final NemoChonk prefill pass."""
from __future__ import annotations

import os

import torch

from ..constants import PAGE_SIZE


def _single_sm86(layers):
    device = next(iter(layers.values())).conv_state.device
    return (device.type == "cuda" and torch.cuda.get_device_capability(device) == (8, 6)
            and all(layer.conv_state.device == layer.recurrent_state.device == device
                    for layer in layers.values()))


def inline_checkpoint(job, seq, start, end, boundary):
    """Plan checkpoints for the final chunk of a new or resumed prompt."""
    gen = job.generator
    edits = os.environ.get("EXL3_NOVA_EDIT_CHECKPOINT") == "1"
    rows = end - start
    short = rows < 8192
    if short:
        # Only a real prefix hit qualifies. A small final chunk of a long
        # cold prompt also has a nonzero start. Keep tiny tails on the
        # regular path, which can use the dedicated small-row kernels.
        if (os.environ.get("EXL3_NOVA_SHORT_CHECKPOINT") != "1"
                or start <= 0 or start != job.cached_pages * PAGE_SIZE
                or rows <= PAGE_SIZE or end - boundary <= 32):
            return None
    elif rows > 32768 or (start and not edits):
        return None
    if (start < 0 or start % PAGE_SIZE or end != len(seq.sequence_ids) - 1
            or not 0 < end - boundary < PAGE_SIZE or boundary % PAGE_SIZE
            or len(seq.input_ids) != end + 1 or len(job.sequences) != 1
            or job.time_first_token is not None or job.embeddings
            or gen.max_batch_size != 1 or not gen.mtp_draft
            or gen.draft_model.__class__.__name__ != "NemoChonkMTPModel"
            or gen.pipeline is not None or gen.model.loaded_tp or torch.version.hip is not None
            or gen.model.__class__.__name__ != "NemoChonkModel"
            or torch.are_deterministic_algorithms_enabled()):
        return None
    from ..modules.gated_delta_net import GDNState, GDNLayerState, GatedDeltaNet, _gdn_sub_chunk

    state = job.recurrent_state
    if (state is None or state.draft is not None or not isinstance(state.target, GDNState)
            or state.target.exported or not state.settled_at(start)
            or _gdn_sub_chunk != 4096 or state.checkpoint_size > gen.recurrent_cache.max_size):
        return None
    layers = state.target.cache.get_all_recurrent_layers()
    if not layers or not all(isinstance(layer, GDNLayerState) and isinstance(layer.module, GatedDeltaNet)
                             for layer in layers.values()):
        return None
    if not _single_sm86(layers):
        return None
    checkpoint = InlineCheckpoint(state, layers, boundary, end)
    # An edit before the last full page makes its state unusable. Preserve one
    # earlier state at an existing scan boundary, without splitting any work.
    if edits and not short:
        offset = (boundary - start - 1) // _gdn_sub_chunk * _gdn_sub_chunk
        earlier = start + offset
        cache = gen.recurrent_cache
        if (offset >= 8192 and cache.disk_tier is None
                and cache.update_total_size() + 2 * state.checkpoint_size <= cache.max_size
                and not cache.has(seq.allocated_pages[earlier // PAGE_SIZE - 1].phash)):
            checkpoint.earlier = InlineCheckpoint(state, layers, earlier, end)
        elif start:
            # Without a second snapshot retain the usual resumed prefill path.
            return None
    return checkpoint


class InlineCheckpoint:
    """Capture only the prefix. Publish after target, MTP and page hashes are complete."""
    def __init__(self, state, layers, boundary, end):
        self.target = state.target
        self.layers = layers
        self.boundary = boundary
        # The GDN scan numbers rows from zero, including after a cache hit.
        self.offset = boundary - state.position
        self.end = end
        self.saved = {}
        self.earlier = None

    def capture(self, key, layer):
        if self.layers[key] is not layer or key in self.saved:
            raise RuntimeError("Unexpected recurrent layer at Nova prefill boundary")
        # The tail mutates the live scan row and convolution ring in place.
        # Use the regular blocking host copy before either can be overwritten.
        self.saved[key] = layer.stash(self.target.slot, self.boundary, self.target.parity)

    def publish(self, job, seq):
        if (self.saved.keys() != self.layers.keys() or seq.kv_position != self.end
                or not job.recurrent_state.settled_at(self.end)):
            raise RuntimeError("Incomplete Nova prefill checkpoint")
        page = seq.allocated_pages[self.boundary // PAGE_SIZE - 1]
        if page.kv_position != PAGE_SIZE:
            raise RuntimeError("Incomplete Nova checkpoint page")
        if self.earlier is not None:
            # Both stashes and the final page must be complete before writing
            # either one. Publish the final page last so it stays most recent.
            self.earlier.publish(job, seq)
        target = self.target.stash_header()
        target["position"] = self.boundary
        target.update(self.saved)
        job.generator.recurrent_cache.adopt(page.phash, {
            "position": self.boundary,
            "checkpoint_size": job.recurrent_state.checkpoint_size,
            "target": target,
        })
        job.last_recurrent_checkpoint_pos = self.boundary
