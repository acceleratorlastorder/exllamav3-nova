"""Flash residuals and single-token MoE overlap with live attention and placement."""
import ctypes
from functools import cache
import os

import torch

from .block_sparse_mlp_routing import routing_sigmoid_logit
from .linear import has_runtime_lora, lora_epoch
from . import nova_flash
from .nova_native import bind
from ..util.tensor import g_tensor_cache


_graphs = not os.environ.get("EXL3_GRAPHS", "1").startswith("0")
_shape = (1, 1, 5632)


@cache
def _kernels():
    p, f = ctypes.c_void_p, ctypes.c_float
    read = bind("flash_residual", "nova_flash_read", [p] * 5 + [f] + [p] * 3)
    update = bind("flash_residual", "nova_flash_update", [p] * 8 + [f])
    write = bind("flash_residual", "nova_flash_write", [p] * 5)
    return (read, update, write) if read and update and write else None


def _norm_ok(norm, device, eps):
    return (type(norm).__name__ == "RMSNorm" and norm.rms_norm_eps == eps
            and norm.constant_scale == 1.0 and norm.constant_bias == 0.0 and not norm.span_heads
            and norm.groups == 1 and not norm.skip_mm_embeddings and "forward" not in norm.__dict__
            and norm.weight is not None and norm.weight.dtype == torch.bfloat16
            and norm.weight.device == device and norm.weight.numel() == 5632 and norm.weight.is_contiguous())


def _lane_ok(h, device, write):
    return (type(h).__name__ == "WideResidual" and h.use_write == write and h.hc_mult == 3
            and h.out_dtype in (None, torch.float32) and "forward" not in h.__dict__
            and all(t is not None and t.device == device and t.is_contiguous()
                    and t.dtype == torch.float and t.numel() == 3
                    for t in ((h._alpha, h._w, h._gamma) if write else (h._alpha,))))


def _eligible(b, device):
    m = b.mlp
    if not (type(b.config).__name__ == "MistralLarge5Config" and b.device == device
            and not b.hc_enter and not b.hc_leave and b.out_dtype in (None, torch.float)
            and b.attn_norm is not None and b.attn is not None and b.attn.device == device
            and b.attn.out_dtype == torch.float and not b.attn.tp_reduce
            and b.layer_scalar_f is None and b.attn_post_norm is None and b.mlp_post_norm is None
            and b.attn_resid_scalar is None and b.mlp_resid_scalar is None
            and _lane_ok(b.attn_hc, device, True) and _lane_ok(b.alt_mlp_hc, device, False)
            and _lane_ok(b.mlp_hc, device, True)
            and all(_norm_ok(n, device, b.attn_norm.rms_norm_eps) for n in
                    (b.attn_norm, b.alt_mlp_norm, b.mlp_norm))
            and m.device == device and m.alt_residual_channel and m.routing_device is None
            and m.routing_fn is routing_sigmoid_logit and m.hidden_size == 5632 and m.expert_size == 1536
            and m.num_experts == 512 and m.num_experts_per_tok == 10 and not m.gated
            and not m.tp_reduce and not m.cpu_offload and m.cpu_split_first is not None
            and m._flash_groups and not m.bc_sh_exp and m._flash_cache is not None
            and m.router_pre_norm is None and m.routed_pre_norm is None and m.routed_post_norm is None
            and m.routed_latent_norm is not None and not m.routed_latent_norm.skip_mm_embeddings
            and m.latent_in is not None and m.latent_out is not None
            and m.shared_experts is not None and m.shared_gate is None and m.shared_experts_post_norm is None
            and not m._experts_lora and not m._sh_fused_lora and m._router_lora_cfg is None
            and not m.config.infer_params.no_reconstruct and torch.version.hip is None
            and torch.cuda.get_device_capability(device) == (8, 6)):
        return False
    return (not has_runtime_lora(m.latent_in, m.latent_out)
            and all("forward" not in l.__dict__ for l in
                    (b.attn, m, m.latent_in, m.latent_out, m.routed_latent_norm))
            and _kernels() is not None)


class _Plan:
    def __init__(self, x, stream):
        self.stream = stream
        self.pre, self.z, self.post = [x.new_empty(_shape, dtype = torch.half) for _ in range(3)]
        self.ready = False

    def capture(self, m):
        # Capture only work that uses fixed device addresses. Attention, the
        # CPU ring, shared MLP (which has its own graph), histogram and DMA
        # all remain live. Promotions update the captured slots in place.
        host = m.cpu_host
        if not hasattr(host, "_flash_capture_stream"):
            host._flash_capture_stream = torch.cuda.Stream(device = self.pre.device)
        params = {"use_lora": False}
        with torch.cuda.stream(host._flash_capture_stream):
            self.route = torch.cuda.CUDAGraph()
            self.route.capture_begin(capture_error_mode = "thread_local")
            try:
                flat = self.pre.view(1, 5632)
                self.selected, self.weights = m.routing_fn(1, m.routing_cfg, flat, params)
                self.latent = m.latent_in.forward(flat, params)
            finally:
                self.route.capture_end()

            self.experts = torch.cuda.CUDAGraph()
            self.experts.capture_begin(capture_error_mode = "thread_local")
            try:
                self.partial = nova_flash.decode(m._flash_groups, self.latent, self.selected, self.weights)
                self.partial = self.partial.view(1, 1, 1536)
            finally:
                self.experts.capture_end()

            self.project = torch.cuda.CUDAGraph()
            self.project.capture_begin(capture_error_mode = "thread_local")
            try:
                h = m.routed_latent_norm.forward(self.partial, params, out_dtype = torch.half)
                self.out = m.latent_out.forward(h, params)
            finally:
                self.project.capture_end()
        self.ready = True

    def run(self, m, attention, params):
        self.route.replay()
        partial, pending = m.cpu_split_submit(self.latent, 1, self.selected, self.weights)
        try:
            attention()
            self.experts.replay()
            shared = m.shared_experts.forward(self.post, params)
            if m._flash_cache.refresh:
                m._flash_cache.after_resident(m, 1)
        finally:
            combined = m.cpu_split_combine(self.partial, partial, pending, self.partial.shape)
        if combined is not self.partial:
            self.partial.copy_(combined)
        self.project.replay()
        self.out.add_(shared)
        return self.out


def _checked(y, x, shape = _shape):
    if y.dtype != torch.float or y.shape != shape or y.device != x.device or not y.is_contiguous():
        raise RuntimeError("Unexpected Flash shortcut output")
    return y.data_ptr()


def _can_run(b, x, params):
    if (not x.is_cuda or x.dtype != torch.float or not x.is_contiguous()
            or x.device.index != torch.cuda.current_device()):
        return False
    return not (params.get("prefill") or params.get("backend") is not None or params.get("export_state_layers")
            or params.get("export_state_norm_keys") or "hc_pending" in params or "resid_pending" in params
            or params.get("use_lora") or params.get("activate_all_experts") or params.get("autosplit_measure")
            or params.get("tp_warmup") or params.get("reconstruct") or params.get("moe_affinity") is not None
            or "capture" in params or "capture_sens" in params or "quant_preserve" in params
            or "ovr" in params or "q_mlp_slice" in params or "forward" in b.__dict__
            or not torch.is_inference_mode_enabled()
            or torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled()
            or torch.cuda.is_current_stream_capturing())


def shortcut(b, x, params):
    m = b.mlp
    if (getattr(m, "_flash_cache", None) is None or x.shape != (1, 1, 3, 5632)
            or m._lora_epoch != lora_epoch.value or not _can_run(b, x, params)):
        return None

    stream = torch._C._cuda_getCurrentRawStream(x.device.index)
    version = (lora_epoch.value, g_tensor_cache.gen)
    cache = getattr(m, "_flash_decode", None)
    if cache is None or cache[0] != version:
        plan = _Plan(x, stream) if _eligible(b, x.device) else None
        m._flash_decode = (version, plan)
    else:
        plan = cache[1]
        if plan is not None and plan.stream != stream:
            return None
        # The first visit warms every native operation before recording.
        if plan is not None and _graphs and not plan.ready and nova_flash._route_kernel() is not None:
            plan.capture(m)
    if plan is None:
        return None
    read, update, write = _kernels()
    a, alt, mlp = b.attn_hc, b.alt_mlp_hc, b.mlp_hc
    eps = b.attn_norm.rms_norm_eps
    ptr = x.data_ptr()
    if read(stream, ptr, a._alpha.data_ptr(), b.attn_norm.weight.data_ptr(), plan.z.data_ptr(), eps,
            alt._alpha.data_ptr(), b.alt_mlp_norm.weight.data_ptr(), plan.pre.data_ptr()):
        raise RuntimeError("Nova Flash shortcut read failed")

    def attention():
        y = b.attn.forward(plan.z, params)
        if update(stream, ptr, _checked(y, x), a._w.data_ptr(), a._gamma.data_ptr(), mlp._alpha.data_ptr(),
                  b.mlp_norm.weight.data_ptr(), plan.post.data_ptr(), eps):
            raise RuntimeError("Nova Flash attention update failed")
        return plan.post

    params["residual"] = plan.pre
    y = (plan.run(m, attention, params) if plan.ready else
         m.forward(plan.pre, params, prepare_shared = attention))
    if write(stream, ptr, _checked(y, x), mlp._w.data_ptr(), mlp._gamma.data_ptr()):
        raise RuntimeError("Nova Flash shortcut write failed")
    return x


@cache
def _row_kernels():
    p, f, i = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
    read = bind("flash_residual", "nova_flash_rows_read", [p] * 5 + [f] + [p] * 3 + [i], optional = True)
    update = bind("flash_residual", "nova_flash_rows_update", [p] * 8 + [f, i], optional = True)
    write = bind("flash_residual", "nova_flash_rows_write", [p] * 5 + [i], optional = True)
    return (read, update, write) if read and update and write else None


def _plain_block(b, device):
    if (type(b.config).__name__ != "MistralLarge5Config" or b.device != device
            or b.hc_enter or b.hc_leave or b.out_dtype not in (None, torch.float)
            or b.layer_scalar_f is not None or b.attn_resid_scalar is not None or b.mlp_resid_scalar is not None
            or b.attn_post_norm is not None or b.mlp_post_norm is not None or b.alt_mlp_norm is not None
            or type(b.attn).__name__ != "GatedDeltaNet" or b.attn.tp_reduce or b.attn.device != device
            or b.attn.out_dtype != torch.float or b.attn_norm is None or "forward" in b.attn.__dict__
            or not _lane_ok(b.attn_hc, device, True) or not _norm_ok(b.attn_norm, device, b.attn_norm.rms_norm_eps)
            or torch.version.hip is not None or torch.cuda.get_device_capability(device) != (8, 6)):
        return False
    return (b.mlp is None or (
        type(b.mlp).__name__ == "MLP" and b.mlp.device == device and not b.mlp.tp_reduce
        and b.mlp.out_dtype == torch.float and "forward" not in b.mlp.__dict__
        and _lane_ok(b.mlp_hc, device, True) and _norm_ok(b.mlp_norm, device, b.attn_norm.rms_norm_eps)
    ))


def wide_block(b, x, params):
    """Keep normal sublayer calls. Collapse FP32 streams directly into the normalized FP16 inputs."""
    if (x.ndim != 4 or x.shape[0] != 1 or x.shape[2:] != (3, 5632)
            or not 1 <= x.shape[1] <= 65535 or not _can_run(b, x, params)):
        return None
    alt = b.alt_mlp_hc
    if alt is not None:
        if (x.shape[1] == 1 or getattr(b.mlp, "_flash_cache", None) is None
                or b.mlp._lora_epoch != lora_epoch.value or not _eligible(b, x.device)):
            return None
    elif not _plain_block(b, x.device):
        return None
    kernels = _row_kernels()
    if kernels is None:
        return None
    read, update, write = kernels
    stream = torch._C._cuda_getCurrentRawStream(x.device.index)
    rows = x.shape[1]
    shape = (1, rows, 5632)
    a = b.attn_hc
    eps = b.attn_norm.rms_norm_eps
    z = x.new_empty(shape, dtype = torch.half)
    extra = (None, None, None)
    if alt is not None:
        pre = torch.empty_like(z)
        extra = (alt._alpha.data_ptr(), b.alt_mlp_norm.weight.data_ptr(), pre.data_ptr())
    ptr = x.data_ptr()
    if read(stream, ptr, a._alpha.data_ptr(), b.attn_norm.weight.data_ptr(), z.data_ptr(), eps, *extra, rows):
        raise RuntimeError("Nova Flash row read failed")
    y = b.attn.forward(z, params)
    if b.mlp is not None:
        mlp = b.mlp_hc
        if update(stream, ptr, _checked(y, x, shape), a._w.data_ptr(), a._gamma.data_ptr(),
                  mlp._alpha.data_ptr(), b.mlp_norm.weight.data_ptr(), z.data_ptr(), eps, rows):
            raise RuntimeError("Nova Flash row update failed")
        if alt is not None:
            params["residual"] = pre
        del y
        y = b.mlp.forward(z, params)
        a = mlp
    if write(stream, ptr, _checked(y, x, shape), a._w.data_ptr(), a._gamma.data_ptr(), rows):
        raise RuntimeError("Nova Flash row write failed")
    return x
