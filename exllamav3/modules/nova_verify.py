"""Replay a split NemoChonk verification layer in three GPU-only sections.

CPU ring descriptors, stream waits, routing statistics, recurrent state and
the attention call remain live. The graphs only refer to device buffers.
"""
import torch

from .block_sparse_mlp_routing import _ds3_group, _routing_buffers, routing_ds3
from .linear import has_runtime_lora, lora_epoch
from . import nova_verify_gate, nova_verify_moe
from ..util.tensor import g_tensor_cache


_logged = set()


def _matmul_precision():
    # The gate uses FP32 matmul. A precision change requires a fresh capture.
    if hasattr(torch.backends, "fp32_precision"):
        return torch.backends.fp32_precision, torch.backends.cuda.matmul.fp32_precision
    return torch.get_float32_matmul_precision()


class _Workspace:
    def __init__(self, device, stream):
        self.device = device
        self.stream = stream
        self.capture_stream = torch.cuda.Stream(device=device)
        self.pools = {}


def _eligible(m):
    # short_block has already checked the architecture, device and CPU split.
    shared = m.shared_experts
    if not (
        m.routing_fn is routing_ds3 and m.num_experts == 512 and m.num_experts_per_tok == 10
        and m.hidden_size == 3072 and m.expert_size == 768 and not m.gated
        and m.router_pre_norm is None and m.routed_pre_norm is None and m.routed_post_norm is None
        and m.latent_in is not None and m.latent_out is not None
        and m.routed_latent_norm is not None and not m.routed_latent_norm.skip_mm_embeddings
        and shared is not None and type(shared).__name__ == "MLP" and shared.num_slices == 1
        and m.shared_gate is None and m.shared_experts_post_norm is None
        and m.is_quantized and not m.config.infer_params.no_reconstruct
        and not m._split_spares and not m._experts_lora and m._router_lora_cfg is None
    ):
        return False
    linears = (m.latent_in, m.latent_out, shared.ups[0], shared.downs[0])
    return (
        all(l.quant_type == "exl3" and l.inner.bc is not None for l in linears)
        and not has_runtime_lora(*linears)
        and all("forward" not in layer.__dict__ for layer in (m, shared, m.routed_latent_norm, *linears))
    )


def verify_plan(m, params, n, template, stream):
    if not (
        2 <= n <= 5 and n < m.cpu_host.stream_min_rows and params.get("recurrent_history")
        and torch.is_inference_mode_enabled() and not torch.are_deterministic_algorithms_enabled()
        and not torch.cuda.is_current_stream_capturing() and not torch.is_autocast_enabled()
        and m.routed_latent_norm is not None and "ovr" not in params
        and m.routed_latent_norm.key not in (params.get("export_state_norm_keys") or ())
        and "q_mlp_slice" not in params and not params.get("reconstruct")
        and params.get("moe_affinity") is None and m._lora_epoch == lora_epoch.value
    ):
        return None
    # One stream owns the CPU ring. Do not make graphs for caller-specific streams.
    host = m.cpu_host
    owner = getattr(host, "_nova_verify_owner", None)
    if owner is None:
        owner = host._nova_verify_owner = _Workspace(template.device, stream)
    if template.device != owner.device or stream != owner.stream:
        return None
    version = (lora_epoch.value, g_tensor_cache.gen, _matmul_precision())
    cache = getattr(m, "_nova_verify_cache", None)
    if cache is None or cache[0] != version:
        cache = m._nova_verify_cache = (version, {} if _eligible(m) else None)
    slots = cache[1]
    if slots is None:
        return None
    if n not in slots:
        # Warm the original kernels, lazy buffers and autotuner for this shape.
        slots[n] = None
        return None
    plan = slots[n]
    if plan is None:
        if n not in owner.pools:
            owner.pools[n] = torch.cuda.graph_pool_handle()
        plan = slots[n] = _VerifyPlan(m, n, template, owner.capture_stream, owner.pools[n])
    return plan


class _VerifyPlan:
    def __init__(self, m, n, template, capture_stream, pool):
        self.n = n
        self.pre = torch.empty_like(template)
        self.post = torch.empty_like(template)
        self.shape = (1, n, m.expert_size)
        self.partial = m.experts_cfg.out_bszn[:n].view(self.shape)
        params = {"use_lora": False}

        # Each width traverses the model in layer order on a single stream.
        # Hold every tensor used across sections alive. Only scratch is recycled.
        with torch.cuda.stream(capture_stream):
            self.route = torch.cuda.CUDAGraph()
            self.route.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                pre = self.pre.view(n, 3072)
                logits = nova_verify_gate.project(m.routing_cfg, pre)
                if logits is None:
                    self.selected, self.weights = m.routing_fn(n, m.routing_cfg, pre, params)
                else:
                    _, ids, weights = _routing_buffers(m.routing_cfg, n, pre.device)
                    self.selected, self.weights = _ds3_group(m.routing_cfg, logits, ids, weights)
                self.latent = m.latent_in.forward(pre, params)
            finally:
                self.route.capture_end()

            specialized = nova_verify_moe.prepare(m, n, self.latent, self.selected, self.weights)
            self.experts = torch.cuda.CUDAGraph()
            self.experts.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                if specialized is None:
                    m.bc.run_bszN(self.latent, self.selected, self.weights, True, False)
                else:
                    self.runs, args = specialized
                    nova_verify_moe.capture(capture_stream, args)
                self.shared = m.shared_experts.forward(self.post, params)
            finally:
                self.experts.capture_end()

            self.project = torch.cuda.CUDAGraph()
            self.project.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                h = m.routed_latent_norm.forward(self.partial, params, out_dtype=torch.half)
                self.out = m.latent_out.forward(h, params)
                self.out += self.shared
            finally:
                self.project.capture_end()
        if n not in _logged:
            print("Nova SM86 active | CUDA verification graphs |", n, "rows", flush=True)
            _logged.add(n)

    def run(self, m, attention):
        # Submit applies the routing map and updates its histogram. Both submit
        # and collect must run outside capture.
        self.route.replay()
        sample = getattr(m, "_nova_sample", None)
        if sample is not None:
            # Save logical hot-to-cold ranks before submit remaps them in place.
            sample.record(self.selected)
        partial, pending = m.cpu_split_submit(self.latent, self.n, self.selected, self.weights)
        try:
            attention()
            self.experts.replay()
        finally:
            combined = m.cpu_split_combine(self.partial, partial, pending, self.shape)
        # The fused collector adds in place. The copy fallback returns a new
        # sum, while the graph always reads the original device address.
        if combined is not self.partial:
            self.partial.copy_(combined)
        self.project.replay()
        return self.out
