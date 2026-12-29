"""Compare the extra attention-only CUDA kernels with WideResidual and RMSNorm."""
from types import SimpleNamespace as NS
import torch
from exllamav3.modules.rmsnorm import RMSNorm
from exllamav3.modules import nemo_decode as decode
from exllamav3.modules.nova_verify import _VerifyPlan


@torch.inference_mode()
def check():
    assert decode._read_attention is not None, "Enable EXL3_NOVA_VERIFY and rebuild the Nova libraries"
    assert torch.cuda.get_device_capability() == (8, 6)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(237)
    cfg = type("NemoChonkConfig", (), {})()
    lane = type("WideResidual", (), {"use_write": True})()
    norm = RMSNorm(None, "test", 1e-6)
    attn = NS(device=device, out_dtype=torch.float32, tp_reduce=False)
    block = NS(config=cfg, attn_hc=lane, attn_norm=norm, attn=attn,
               mlp=None, device=device, alt_mlp_hc=None, alt_mlp_norm=None,
               layer_scalar_f=None, attn_resid_scalar=None, attn_post_norm=None,
               hc_enter=False, hc_leave=False)
    params = {"recurrent_history": True, "export_state_norm_keys": {"final"}}
    differences = []
    for n in range(2, 6):
        for eps in (1e-6, 1e-5):
            norm.rms_norm_eps = eps
            norm.weight = torch.randn(3072, device=device, dtype=torch.bfloat16)
            for scale in (0., .0003, .1, 1., 40.):
                for _ in range(50):
                    x = torch.randn(1, n, 3, 3072, device=device) * scale
                    a, w, g = [torch.rand(1, 1, 3, 1, device=device) for _ in range(3)]
                    lane._alpha, lane._w, lane._gamma = a, w, g
                    y = torch.randn(1, n, 3072, device=device)
                    reference = norm.forward((x * a).sum(2), {}, out_dtype=torch.half)
                    expected = x * g + w * y.unsqueeze(2)

                    def attention(z, p):
                        assert p is params
                        differences.append((reference.view(torch.int16) != z.view(torch.int16)).sum())
                        return y

                    attn.forward = attention
                    assert decode.short_block(block, x, params) is x
                    differences.append((expected.view(torch.int32) != x.view(torch.int32)).sum())
    assert torch.stack(differences).sum().item() == 0
    print(len(differences) // 2, "attention-only checks matched exactly")
    for skip in ({"prefill": True}, {"capture_sens": {}}, {"use_lora": True},
                 {"recurrent_history": False}, {"export_state_norm_keys": {"test"}}):
        assert decode.short_block(block, x, params | skip) is None


class _Split:
    """Small exact arithmetic stand-in for two layers sharing ordered graph scratch."""

    routing_cfg = NS(num_experts=1, gate_tensor=None)
    expert_size = 768

    def __init__(self, layer, device):
        self.serial = 0
        self.layer = layer
        self.experts_cfg = NS(out_bszn=torch.empty(5, 768, device=device))
        self.latent_in = NS(forward=lambda x, p: x[:, :768].contiguous())
        self.routed_latent_norm = NS(forward=lambda x, p, out_dtype: x.to(out_dtype))
        self.latent_out = NS(forward=lambda x, p: x.float().repeat(1, 1, 4))
        self.shared_experts = NS(forward=lambda x, p: x.float() * 2)
        self.bc = self

    def routing_fn(self, n, cfg, x, params):
        return x[:, :1].long(), x[:, 1:2].float()

    def run_bszN(self, x, selected, weights, aux, adapters):
        self.experts_cfg.out_bszn[:len(x)].copy_(x.float() + selected + weights)

    def cpu_split_submit(self, x, n, selected, weights):
        self.serial += 1
        selected.add_(self.layer)
        return None, self.serial

    def cpu_split_combine(self, out, partial, pending, shape):
        assert pending == self.serial and tuple(out.shape) == shape
        return out.add_(pending) if pending % 2 else out + pending


@torch.inference_mode()
def check_replay():
    # GPU work must see fresh pre-attention inputs, current translated routes,
    # the post-attention input and the latest CPU result on every replay.
    d = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=d)
    layers = [_Split(i, d) for i in (1, 2)]
    plans = {}
    for n in (2, 3, 4, 5):
        pool = torch.cuda.graph_pool_handle()
        template = torch.empty(1, n, 3072, dtype=torch.half, device=d)
        plans[n] = [_VerifyPlan(m, n, template, stream, pool) for m in layers]
    checks = []
    for n in (2, 5, 4, 2, 3, 4, 5, 3) * 8:
        for m, plan in zip(layers, plans[n]):
            x = torch.randint(0, 16, (1, n, 3072), device=d).half()
            plan.pre.copy_(x)
            got = plan.run(m, lambda: plan.post.copy_(x + m.layer))
            latent = x[:, :, :768].float() + x[:, :, :1] + x[:, :, 1:2] + m.layer + m.serial
            expected = latent.repeat(1, 1, 4) + 2 * (x.float() + m.layer)
            checks.append((got != expected).sum())
    assert torch.stack(checks).sum().item() == 0
    assert all(m.serial == 64 for m in layers)
    print(len(checks), "ordered graph replays matched fresh inputs, routes and worker results")


if __name__ == "__main__":
    check()
    check_replay()
