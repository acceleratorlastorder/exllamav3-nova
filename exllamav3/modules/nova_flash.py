"""Flash expert caching and groups for the existing fixed-layout CUDA kernels."""

import ctypes
import os
from collections import deque
from copy import copy
from functools import cache
from itertools import groupby

import torch

from .nova_native import bind
from ..ext import exllamav3_ext as ext


_gemv = os.environ.get("EXL3_NOVA_FLASH_GEMV") == "1"


@cache
def _route_kernel():
    ptr = ctypes.c_void_p
    return bind("flash_route", "nova_flash_route", [ptr, ctypes.c_int, ptr, ptr, ptr, ptr, ctypes.c_float])


@cache
def _scatter_kernel():
    ptr = ctypes.c_void_p
    return bind("flash_route", "nova_flash_scatter", [ptr, ctypes.c_int, ctypes.c_int] + [ptr] * 6)


def scatter(tokens, weights, meta, down, out):
    """Accumulate an unpadded Flash down projection using the gather metadata."""
    if (not down.is_cuda or torch.version.hip is not None or torch.are_deterministic_algorithms_enabled()
            or down.dtype != torch.float or down.ndim != 2 or down.shape[1] != 1536
            or not down.is_contiguous() or down.data_ptr() % 16 or not 1 <= down.shape[0] <= 1048576
            or out.ndim != 2 or not out.shape[0] or out.shape[1] != 1536 or out.dtype != torch.float
            or tokens.ndim != 1 or not tokens.numel() or tokens.dtype != torch.long or weights.dtype != torch.half
            or tokens.shape != weights.shape or meta.ndim != 2 or meta.dtype != torch.long
            or meta.shape[0] != 12 or meta.stride(1) != 1 or not 1 <= meta.shape[1] <= 32
            or meta.device != down.device or any(t.device != down.device or not t.is_contiguous()
                                                 for t in (tokens, weights, out))
            or torch.cuda.get_device_capability(down.device) != (8, 6)):
        return False
    fn = _scatter_kernel()
    if fn is None:
        return False
    base = meta.data_ptr()
    stride = meta.stride(0) * meta.element_size()
    with torch.cuda.device(down.device):
        status = fn(torch.cuda.current_stream(down.device).cuda_stream, down.shape[0], meta.shape[1],
                    tokens.data_ptr(), weights.data_ptr(), base + stride, base + 2 * stride,
                    down.data_ptr(), out.data_ptr())
    if status:
        raise RuntimeError(f"Nova Flash scatter launch failed ({status})")
    return True


def route(rows, cfg, y):
    """Keep router logits in fp32. Fuse bias, selection, sigmoid and normalization."""
    bias, gate = cfg.e_score_correction_bias, cfg.gate_tensor
    if (not y.is_cuda or torch.version.hip is not None or y.dtype != torch.half
            or not 1 <= rows <= 1048576 or y.shape != (rows, 5632) or not y.is_contiguous()
            or gate.dtype != torch.half or gate.shape != (5632, 512) or gate.device != y.device
            or cfg.num_experts != 512 or cfg.num_experts_per_tok != 10 or cfg.routed_scaling_factor is None
            or bias is None or bias.device != y.device or bias.dtype != torch.float
            or bias.numel() != 512 or not bias.is_contiguous()
            or torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled()
            or torch.cuda.get_device_capability(y.device) != (8, 6)):
        return None
    fn = _route_kernel()
    if fn is None:
        return None
    if rows == 1:
        if cfg.router_logits_f32_bsz1 is None:
            cfg.router_logits_f32_bsz1 = torch.empty((1, 512), device = y.device, dtype = torch.float)
        logits = cfg.router_logits_f32_bsz1
        ids, weights = cfg.selected_experts_bsz1, cfg.routing_weights_bsz1
        if any(t is None or t.device != y.device or t.shape != (1, cols) or t.dtype != dtype
               or not t.is_contiguous() for t, cols, dtype in
               ((logits, 512, torch.float), (ids, 10, torch.long), (weights, 10, torch.half))):
            return None
    else:
        logits = torch.empty((rows, 512), device = y.device, dtype = torch.float)
        ids = torch.empty((rows, 10), device = y.device, dtype = torch.long)
        weights = torch.empty((rows, 10), device = y.device, dtype = torch.half)
    if _gemv and rows <= 32 and y.data_ptr() % 4 == 0:
        if cfg.gate_tensor_t is None:
            cfg.gate_tensor_t = gate.T.contiguous()
        if (cfg.gate_tensor_t.shape != (512, 5632) or cfg.gate_tensor_t.dtype != torch.half
                or cfg.gate_tensor_t.device != y.device or not cfg.gate_tensor_t.is_contiguous()
                or cfg.gate_tensor_t.data_ptr() % 4):
            return None
        ext.routing_gemv_f32(y, cfg.gate_tensor_t, logits)
    else:
        if cfg.gate_tensor_f32 is None:
            cfg.gate_tensor_f32 = gate.float()
        torch.mm(y.float(), cfg.gate_tensor_f32, out = logits)
    with torch.cuda.device(y.device):
        status = fn(torch.cuda.current_stream(y.device).cuda_stream, rows, logits.data_ptr(), bias.data_ptr(),
                    ids.data_ptr(), weights.data_ptr(), cfg.routed_scaling_factor)
    if status:
        raise RuntimeError(f"Nova Flash router launch failed ({status})")
    return ids, weights


class PromptCache:
    """Keep the worker's original weights for reusable GPU slots. No write
    ever targets the host arena. Ids in plans are relative to the CPU slice."""

    def __init__(self, layer, spec):
        self.first = layer.cpu_split_first
        self.offset = layer._split_wfirst
        self.size = self.first - self.offset
        self.linears = [(layer.ups[i].inner, layer.downs[i].inner) for i in range(self.offset, self.first)]
        self.residents = list(range(self.size))
        self.slots = []
        for variant in spec["variants"]:
            slots = [e for e in variant["ids"] if e < self.size]
            if slots:
                # The ring supplies up/down in this exact order. Equal total
                # sizes alone are insufficient when projection bitrates differ.
                for slot in slots:
                    sizes = tuple(l.trellis.nbytes for l in self.linears[slot])
                    if (0, *sizes) != variant["proj_bytes"]:
                        raise ValueError("Incompatible GPU and CPU expert layouts in Flash cache")
                self.slots.append((slots, variant["ids"]))
        self.mapping = list(range(self.first)) + list(range(self.first + self.size, layer.num_experts + self.size))
        self.device_map = torch.tensor(self.mapping, dtype = torch.long, device = layer.device)
        self.fills = 0
        self.refresh = max(0, int(os.environ.get("EXL3_NOVA_FLASH_REFRESH", "0")))
        self.pending = None
        self.steps = self.promotions = 0
        self.queued = False
        self.queue = None
        if (self.refresh and os.environ.get("EXL3_NOVA_FLASH_ASYNC") == "1"
                and self.device_map.is_cuda and torch.version.hip is None):
            # Share a bounded FIFO only within this worker and device. Histograms
            # are small (2 KiB per Flash layer). Keep one pinned slot per layer.
            host = layer.cpu_host
            self.layer_idx = layer.cpu_layer_idx
            self.snapshot = torch.empty(self.device_map.numel(), device = "cpu", dtype = torch.float, pin_memory = True)
            self.ready = torch.cuda.Event()
            queues = vars(host).setdefault("_flash_refresh_queues", {})
            self.queue = queues.setdefault(self.device_map.device, deque())

    def plan(self, gpu, cpu, batches):
        # A cache hit is represented by its GPU slot. Only consider replacements
        # that will already be transferred by this layer's streamed prefill.
        available = {e for batch in batches for e in batch}
        replacements = {}
        for slots, ids in self.slots:
            cold = sorted(slots, key = lambda s: gpu[self.offset + s])
            hot = sorted((e for e in ids if e in available), key = cpu.__getitem__, reverse = True)
            for slot, expert in zip(cold, hot):
                if cpu[expert] <= gpu[self.offset + slot]:
                    break
                replacements[expert] = slot
        return replacements

    def fill(self, slot, expert, packed, aux):
        # The original GPU contribution was computed before finish_prefill.
        # Copy on the consuming stream before the ring slot can be reused.
        pos = 0
        for name, linear in zip(("u", "d"), self.linears[slot]):
            dst = linear.trellis.view(torch.int16).view(-1)
            dst.copy_(packed[pos:pos + dst.numel()])
            pos += dst.numel()
            linear.suh.copy_(aux["suh_" + name][expert])
            linear.svh.copy_(aux["svh_" + name][expert])
        self.replace(slot, expert)
        self.fills += 1

    def replace(self, slot, expert):
        previous = self.residents[slot]
        self.mapping[self.offset + previous] = self.first + previous
        self.mapping[self.offset + expert] = self.offset + slot
        self.residents[slot] = expert

    def decode_plan(self, hist):
        # Histograms use router ids. Match only within a single layout and
        # favor a few frequent misses over DMA for one-off selections.
        candidates = []
        for slots, ids in self.slots:
            hot = sorted((e for e in ids if hist[e] >= 4 and self.mapping[self.offset + e] >= self.first),
                         key = hist.__getitem__, reverse = True)
            cold = sorted(slots, key = lambda s: hist[self.residents[s]])
            for expert, slot in zip(hot, cold):
                gain = hist[expert] - hist[self.residents[slot]]
                if gain < 3:
                    break
                candidates.append((gain, slot, expert))
        return sorted(candidates, reverse = True)[:2]

    def after_resident(self, layer, rows):
        host, idx = layer.cpu_host, layer.cpu_layer_idx
        if rows != 1:
            if self.steps:
                layer._split_hist.zero_()
                self.steps = 0
            return
        self.steps += 1
        # Allow eight steps for the first sample. Offset the check by layer
        # so the whole model never starts a large transfer at a single step.
        if self.steps < 8 or (self.steps - 8) % self.refresh != idx % self.refresh:
            return
        if self.queue is None:
            hist = layer._split_hist[self.offset:].tolist()
            layer._split_hist.mul_(0.5)
            self._promote(host, idx, hist)
            return
        # Snapshot after the GPU's last read of the old resident weights. Let
        # two more scheduled layers submit work before waiting on that copy.
        self.snapshot.copy_(layer._split_hist, non_blocking = True)
        layer._split_hist.mul_(0.5)
        self.ready.record(torch.cuda.current_stream(self.device_map.device))
        self.queued = True
        self.queue.append(self)
        if len(self.queue) > 2:
            self.queue.popleft()._finish_refresh(host)

    def _finish_refresh(self, host):
        self.ready.synchronize()
        self.queued = False
        self._promote(host, self.layer_idx, self.snapshot[self.offset:].tolist())

    def before_submit(self, host, rows):
        # A short run or a transition to prefill may leave fewer than two
        # snapshots in the queue. Publish before translating the next ids.
        if self.queued or (rows != 1 and self.queue):
            while self.queue:
                self.queue.popleft()._finish_refresh(host)
        if self.pending is not None:
            torch.cuda.current_stream(self.device_map.device).wait_event(self.pending)
            self.pending = None

    def discard_refresh(self):
        if self.queued:
            self.queue.remove(self)
            self.ready.synchronize()
            self.queued = False

    def _promote(self, host, idx, hist):
        for _, slot, expert in self.decode_plan(hist):
            if host.promote_ready(idx, expert):
                self.pending = host.promote_expert(idx, expert, (None, *self.linears[slot]))
                self.replace(slot, expert)
                self.promotions += 1
        if self.pending is not None:
            self.publish()

    def publish(self):
        from ..util.device_copy import host_to_device
        self.device_map.copy_(host_to_device(torch.tensor(self.mapping, dtype = torch.long), self.device_map.device))


def resident_groups(layer):
    """Reuse the original linears and shared scratch, with a pointer table
    and a disjoint router interval per pair of resident bitrates."""
    groups = []

    def rates(i):
        return layer.ups[i].inner.K, layer.downs[i].inner.K

    for _, slots in groupby(range(layer.cpu_split_first), rates):
        ids = list(slots)
        first, end = ids[0], ids[-1] + 1
        view = copy(layer)
        view.ups, view.downs = layer.ups[first:end], layer.downs[first:end]
        view.num_local_experts = len(ids)
        view.routing_first, view.routing_last = first, end
        view.load_local()
        if not view.support_quant_paths or view.bc is None or view.bc_sh_exp:
            raise ValueError(f"{layer.key}: unsupported Flash expert group")
        groups.append(view)
    return groups


def decode(groups, y, selected, weights):
    # All groups write the same output scratch. Copy the first partial
    # before the next pair of fused kernels overwrites it.
    total = None
    for view in groups:
        view.bc.run_bszN(y, selected, weights, False, False)
        partial = view.experts_cfg.out_bszn[:y.shape[0]]
        if total is None:
            total = partial.clone()
        else:
            total.add_(partial)
    return total


def prefill(layer, y, selected, weights):
    """Sort once, then let each group reconstruct using its own bit widths."""
    rows, hidden = y.shape
    total = torch.zeros((rows + 1, hidden), dtype = torch.float, device = y.device)
    resident = layer.cpu_split_first
    flat = selected.reshape(-1)
    valid = (flat >= 0) & (flat < resident)
    keys, order = torch.where(valid, flat, resident).sort()
    counts = getattr(layer, "_split_prefill_gpu_counts", None)
    layer._split_prefill_gpu_counts = None
    if counts is None:
        bounds = torch.searchsorted(keys, torch.arange(resident + 1, device = y.device))
        counts = (bounds[1:] - bounds[:-1]).tolist()
    starts = [0]
    for count in counts[:resident]:
        starts.append(starts[-1] + count)
    if not starts[-1]:
        return total
    order = order[:starts[-1]]
    tokens = torch.cat((order // selected.shape[-1], order.new_full((1,), rows)))
    weights = weights.reshape(-1).index_select(0, order).half()
    weights = torch.cat((weights, weights.new_zeros(1)))
    y = y.contiguous()
    for view in layer._flash_groups:
        lo, hi = view.routing_first, view.routing_last
        sizes = counts[lo:hi]
        active = [i for i, size in enumerate(sizes) if size]
        if active:
            recon = view._batch_recon_layer(y)
            for batch in recon.plan(active, sizes.__getitem__):
                recon.run_group(y, total, tokens, weights, batch,
                                [starts[lo + i] for i in batch], [sizes[i] for i in batch])
    return total
