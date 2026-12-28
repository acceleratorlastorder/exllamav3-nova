"""GPU-only sections of one NemoChonk draft step. Attention stays live."""
import torch

from ..ext import exllamav3_ext as ext
from ..util.tensor import g_tensor_cache
from .linear import has_runtime_lora, lora_epoch
from .nova_verify import _eligible as _expert_layout, _matmul_precision


_SHAPE = (1, 1, 3072)
_KEYS = frozenset({
    "attn_mode", "block_table", "cache", "cache_seqlens", "draft_step", "draft_embedding",
    "sparse_head", "target_hidden", "target_aux", "export_draft_conf", "position_ids",
    "positions", "use_lora",
})


def _supported(model, device):
    if len(model.fwd_modules) != 3 or len(model.modules) != 3 or model.loaded_tp:
        return False
    for (module, _, _), original in zip(model.fwd_modules, model.modules):
        if module is not original or module.device != device or "forward" in module.__dict__:
            return False
    target = model.attached_model() if model.attached_model is not None else None
    if target is None or target.loaded_tp or target.modules[0] is not model.target_embed():
        return False
    layer, block, norm = model.modules
    if not (layer is model.input_layer and norm is model.final_norm
            and type(block).__name__ == "TransformerBlock" and block.alt_mlp_norm is not None
            and block.attn_hc is block.mlp_hc is block.alt_mlp_hc is None
            and block.attn_resid_scalar is block.mlp_resid_scalar is None
            and block.attn_post_norm is block.mlp_post_norm is block.layer_scalar_f is None
            and block.attn is not None and not block.hc_leave
            and block.attn.device == device and block.attn.out_dtype == torch.float32
            and "forward" not in block.attn.__dict__):
        return False
    m = block.mlp
    if not (type(m).__name__ == "BlockSparseMLP" and m.device == device
            and m.bc is not None and m.alt_residual_channel and not m.bc_sh_exp
            and getattr(m, "cpu_host", None) is None and not m.tp_reduce
            and _expert_layout(m)):
        return False
    shared = m.shared_experts
    norms = (layer.pre_fc_norm_hidden, layer.pre_fc_norm_embedding,
             block.attn_norm, block.alt_mlp_norm, block.mlp_norm, norm)
    return (
        layer.fc.quant_type == "exl3" and layer.fc.inner.bc is not None
        and layer.fc.device == device and layer.fc.out_dtype == torch.float32 and not has_runtime_lora(layer.fc)
        and "forward" not in layer.fc.__dict__ and norm.out_dtype == torch.half
        and shared.activation_fn == "clamped_relu2" and shared.act_limit > 0
        and shared.intermediate_size == 4096 and shared.bc is not None and not shared.tp_reduce
        and shared.ups[0].out_features == 4096 and shared.interm_dtype in (None, torch.half)
        and m._lora_epoch == lora_epoch.value and not m._sh_fused_lora
        and shared.downs[0].out_dtype == torch.float32
        and all(type(n).__name__ == "RMSNorm" and n.device == device
                and not n.skip_mm_embeddings and "forward" not in n.__dict__ for n in norms)
    )


class _DraftGraphs:
    def __init__(self, model, device):
        layer, b, norm = model.modules
        self.capture_stream = torch.cuda.Stream(device=device)
        self.hidden = torch.empty(_SHAPE, device=device, dtype=torch.half)
        self.embedding = torch.empty_like(self.hidden)
        self.attention = torch.empty(_SHAPE, device=device, dtype=torch.float32)
        self.ones = torch.ones((1, 1, 4096), device=device, dtype=torch.half)
        self.before, self.after = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        params = {"use_lora": False}
        with torch.cuda.stream(self.capture_stream):
            self.before.capture_begin(capture_error_mode="thread_local")
            try:
                h = layer.pre_fc_norm_hidden.forward(self.hidden, params)
                e = layer.pre_fc_norm_embedding.forward(self.embedding, params)
                self.residual = layer.fc.forward(torch.cat((e, h), dim=-1), params)
                self.query = b.attn_norm.forward(self.residual, params, out_dtype=torch.half)
            finally:
                self.before.capture_end()

            self.after.capture_begin(capture_error_mode="thread_local")
            try:
                pre = b.alt_mlp_norm.forward(self.residual, params, out_dtype=torch.half)
                post = b.mlp_norm.forward(self.attention, params, out_dtype=torch.half,
                                          residual_in=self.residual)
                self.residual += _experts(b.mlp, post, pre, self.ones, params)
                self.output = norm.forward(self.residual, params)
            finally:
                self.after.capture_end()

    def run(self, model, ids, params):
        for host in getattr(model.config, "moe_cpu_hosts", {}).values():
            host.begin_pass()
        embed = model.target_embed().forward(ids, params, out_dtype=torch.half)
        self.hidden.copy_(params["target_hidden"])
        self.embedding.copy_(embed)
        self.before.replay()
        # K/V positions, page tables and the indexer's choice of attention
        # path belong to this step. Update the draft cache exactly once.
        params["layer_instance"] = model.fwd_modules[1][1]
        attn = model.modules[1].attn.forward(self.query, params)
        self.attention.copy_(attn)
        self.after.replay()
        params["layer_instance"] = model.fwd_modules[2][1]
        return self.output.clone()


def _experts(m, post, pre, ones, params):
    flat = pre.view(1, 3072)
    sel, w = m.routing_fn(1, m.routing_cfg, flat, params)
    latent = m.latent_in.forward(flat, params)
    m.bc.run_bszN(latent, sel, w, True, False)
    tmp = m.experts_cfg.out_bszn[:1].view(1, 1, 768)
    h = m.routed_latent_norm.forward(tmp, params, out_dtype=torch.half)
    y = m.latent_out.forward(h, params)
    # BC_MLP.run_bsz1 replays a graph of its own. Record its three
    # operations here so that there is no nested cudaGraphLaunch.
    shared = m.shared_experts
    up = shared.ups[0].forward(post, params)
    ext.clamped_relu2_mul(up, ones, up, shared.act_limit)
    y += shared.downs[0].forward(up, params)
    return y


class _Cache:
    def __init__(self, version, stream):
        self.version = version
        self.stream = stream
        self.warmups = 1
        self.plan = None
        self.disabled = False


def draft_forward(model, ids, params):
    # Return None only before attention. Falling back after that point
    # would update the draft cache twice for the same position.
    h = params.get("target_hidden")
    if (ids.shape != (1, 1) or ids.dtype != torch.long or "draft_step" not in params
            or h is None or h.shape != _SHAPE or h.dtype != torch.half or not h.is_cuda
            or params.get("attn_mode") != "flash_attn" or params.get("use_lora")
            or not _KEYS.issuperset(params) or not torch.is_inference_mode_enabled()
            or torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled()
            or h.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing()):
        return None
    e = params.get("draft_embedding")
    if e is not None and (e.shape != _SHAPE or e.dtype != h.dtype or e.device != h.device):
        return None
    stream = torch._C._cuda_getCurrentRawStream(h.device.index)
    version = (lora_epoch.value, g_tensor_cache.gen, _matmul_precision())
    state = model._nova_mtp
    if state is None or state.version != version:
        model._nova_mtp = _Cache(version, stream)
        return None
    if state.stream != stream or state.disabled:
        return None
    if state.plan is None:
        # Allow the ordinary kernels to prepare their shape-specific scratch.
        if state.warmups < 8:
            state.warmups += 1
            return None
        if torch.cuda.get_device_capability(h.device) != (8, 6) or not _supported(model, h.device):
            state.disabled = True
            return None
        state.plan = _DraftGraphs(model, h.device)
        print("Nova SM86 active | MTP draft graphs", flush=True)
    return state.plan.run(model, ids, params)
