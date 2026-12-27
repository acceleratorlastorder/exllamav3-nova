"""Short decode path for a single SM86 NemoChonk trunk. Long inputs keep Joint."""
import os
import ctypes as c
from pathlib import Path
import torch

lib = c.PyDLL(str(Path(__file__).resolve().parents[1] / "_nova/early.so"))
p = c.c_void_p
combine = lib.combine
combine.argtypes = [p,c.c_int,p,p,p,p,p,p,p,c.c_float,p,p,p]
combine.restype = c.c_int
write = lib.write_out
write.argtypes = [p,c.c_int,p,p,p,p]
write.restype = c.c_int
_seen = False
_early_seen = False
_early = os.environ.get("EXL3_NEMO_OVERLAP","1") == "1"
_verify = (_early and os.environ.get("EXL3_NOVA_VERIFY") == "1"
           and os.environ.get("EXL3_NEMO_BOUNDARY_SWAP") == "1"
           and not os.environ.get("EXL3_GRAPHS", "1").startswith("0"))
_read_attention = None
_attention_seen = False
if _verify:
    from .nova_verify import verify_plan
    _read_attention = getattr(lib, "read_attention", None)
    if _read_attention is not None:
        _read_attention.argtypes = [p,c.c_int,p,p,p,p,c.c_float]
        _read_attention.restype = c.c_int

def _norm_ok(norm, eps, device):
    return (norm is not None and norm.weight is not None and norm.weight.dtype == torch.bfloat16
            and norm.weight.device == device and norm.weight.is_contiguous()
            and norm.weight.numel() == 3072 and norm.rms_norm_eps == eps
            and norm.constant_scale == 1.0 and norm.constant_bias == 0.0 and not norm.span_heads
            and norm.groups == 1 and not norm.skip_mm_embeddings)

def _lane_ok(h, device, write):
    if h is None or type(h).__name__ != 'WideResidual' or h.use_write != write:
        return False
    return all(w is not None and w.numel() == 3 and w.dtype == torch.float32
               and w.device == device and w.is_contiguous()
               for w in ((h._alpha,h._w,h._gamma) if write else (h._alpha,)))

def _eligible(b, device):
    if (type(b.config).__name__ != 'NemoChonkConfig' or b.mlp is None or b.attn is None
        or b.attn_norm is None or b.mlp_norm is None or b.attn.device != device or b.device != device or b.hc_enter or b.hc_leave
        or b.attn_resid_scalar is not None or b.mlp_resid_scalar is not None
        or b.attn_post_norm is not None or b.mlp_post_norm is not None
        or b.layer_scalar_f is not None or b.out_dtype not in (None,torch.float32)
        or torch.cuda.get_device_capability(device) != (8,6)
        or not _lane_ok(b.attn_hc,device,True) or not _lane_ok(b.mlp_hc,device,True)):
        return False
    eps=b.attn_norm.rms_norm_eps
    shortcut=b.alt_mlp_hc is not None
    return (_norm_ok(b.attn_norm,eps,device) and _norm_ok(b.mlp_norm,eps,device)
            and ((_lane_ok(b.alt_mlp_hc,device,False) and _norm_ok(b.alt_mlp_norm,eps,device))
                 if shortcut else b.alt_mlp_norm is None))

def _checked(t, x):
    if t.dtype!=torch.float32 or t.shape!=(1,x.shape[1],3072) or t.device!=x.device or not t.is_contiguous():
        raise RuntimeError("Unexpected NemoChonk layer output")
    return t.data_ptr()

def _attention_only(b, x, params):
    # Layers without a feed-forward block normally use a PyTorch reduction.
    # Only the signed-zero-preserving reader can replace that operation.
    global _attention_seen
    n = x.shape[1]
    a, norm = b.attn_hc, b.attn_norm
    if not (
        _read_attention is not None and 2 <= n <= 5 and params.get("recurrent_history")
        and torch.is_inference_mode_enabled() and not torch.are_deterministic_algorithms_enabled()
        and not torch.is_autocast_enabled() and not torch.cuda.is_current_stream_capturing()
        and type(b.config).__name__ == "NemoChonkConfig" and not b.hc_enter and not b.hc_leave
        and b.alt_mlp_hc is None and b.alt_mlp_norm is None and b.layer_scalar_f is None
        and b.attn_post_norm is None and b.attn_resid_scalar is None
        and b.attn is not None and b.attn.out_dtype == torch.float32
        and b.attn.device == b.device == x.device and not b.attn.tp_reduce
        and type(norm).__name__ == "RMSNorm" and "forward" not in norm.__dict__
        and "capture_sens" not in params and not params.get("autosplit_measure")
        and norm.key not in (params.get("export_state_norm_keys") or ())
        and _lane_ok(a, x.device, True) and _norm_ok(norm, norm.rms_norm_eps, x.device)
        and torch.cuda.get_device_capability(x.device) == (8,6)
    ):
        return None
    stream = torch._C._cuda_getCurrentRawStream(x.device.index)
    z = x.new_empty((1, n, 3072), dtype=torch.half)
    if _read_attention(stream, n, x.data_ptr(), a._alpha.data_ptr(), norm.weight.data_ptr(),
                       z.data_ptr(), norm.rms_norm_eps):
        raise RuntimeError("Nova attention-only read failed")
    y = b.attn.forward(z, params)
    if write(stream, n, x.data_ptr(), _checked(y, x), a._w.data_ptr(), a._gamma.data_ptr()):
        raise RuntimeError("Nova attention-only write failed")
    if not _attention_seen:
        print("Nova SM86 active | fused attention-only verification", flush=True)
        _attention_seen = True
    return x


def short_block(b, x, params):
    global _seen, _early_seen
    if (x.ndim!=4 or x.shape[0]!=1 or x.shape[2:]!=(3,3072) or not x.is_cuda or
        x.dtype!=torch.float32 or not x.is_contiguous() or params.get('prefill')
        or params.get('backend') is not None or params.get('export_state_layers')
        or 'capture' in params or 'quant_preserve' in params or 'hc_pending' in params
        or 'resid_pending' in params or 'forward' in b.__dict__ or params.get('use_lora')
        or torch.cuda.current_device()!=x.device.index):
        return None
    if _verify and b.mlp is None:
        return _attention_only(b, x, params)
    if not hasattr(b,'_short_ok'):
        b._short_ok=_eligible(b,x.device)
    if not b._short_ok:
        return None
    normkeys=params.get('export_state_norm_keys',())
    if normkeys and (b.attn_norm.key in normkeys or b.mlp_norm.key in normkeys or
                      (b.alt_mlp_norm is not None and b.alt_mlp_norm.key in normkeys)):
        return None
    s=torch._C._cuda_getCurrentRawStream(x.device.index)
    n=x.shape[1]
    a=b.attn_hc
    m=b.mlp_hc
    alt=b.alt_mlp_hc
    eps=b.attn_norm.rms_norm_eps
    z=torch.empty((1,n,3072),device=x.device,dtype=torch.half)
    ptr=x.data_ptr()
    mlp=b.mlp
    early=(_early and alt is not None and type(mlp).__name__=="BlockSparseMLP"
           and mlp.alt_residual_channel and mlp.cpu_split_first is not None
           and not mlp.cpu_offload and not mlp.tp_reduce and mlp.routing_device is None
           and mlp.bc is not None and n<=mlp._bszn_max() and not mlp.bc_sh_exp
           and not params.get("activate_all_experts") and not params.get("autosplit_measure")
           and "capture_sens" not in params and not params.get("tp_warmup"))
    plan = verify_plan(mlp, params, n, z, s) if _verify and early else None
    if plan is not None:
        pre, post = plan.pre, plan.post
    else:
        pre = torch.empty_like(z) if alt is not None else None
        post = torch.empty_like(z)
    if combine(s,n,ptr,None,None,None,a._alpha.data_ptr(),b.attn_norm.weight.data_ptr(),
               z.data_ptr(),eps,alt._alpha.data_ptr() if early else None,
               b.alt_mlp_norm.weight.data_ptr() if early else None,pre.data_ptr() if early else None):
        raise RuntimeError("NemoChonk residual read failed")

    def attention():
        y=b.attn.forward(z,params)
        late=alt is not None and not early
        if combine(s,n,ptr,_checked(y,x),a._w.data_ptr(),a._gamma.data_ptr(),m._alpha.data_ptr(),
                   b.mlp_norm.weight.data_ptr(),post.data_ptr(),eps,alt._alpha.data_ptr() if late else None,
                   b.alt_mlp_norm.weight.data_ptr() if late else None,pre.data_ptr() if late else None):
            raise RuntimeError("NemoChonk attention update failed")
        return post

    if early:
        params["residual"]=pre
        y = plan.run(mlp, attention) if plan is not None else mlp.forward(pre, params, prepare_shared=attention)
        if not _early_seen:
            print("Nemo SM86 active | overlap CPU experts with attention",flush=True)
            _early_seen=True
    else:
        attention()
        if pre is not None:
            params["residual"]=pre
        y=mlp.forward(post,params)
    if write(s,n,ptr,_checked(y,x),m._w.data_ptr(),m._gamma.data_ptr()):
        raise RuntimeError("NemoChonk MLP update failed")
    if not _seen:
        print("Nemo SM86 active | fused decode and RMSNorm",flush=True)
        _seen=True
    return x
