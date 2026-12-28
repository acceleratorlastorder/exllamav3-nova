"""Exercise the two CUDA graphs independently of the checkpoint and tokenizer."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import nova_mtp as mtp
from exllamav3.modules.rmsnorm import RMSNorm


def projection(fn):
    return NS(forward=lambda x, params: fn(x))


def combine(x):
    a, b = x.float().chunk(2, dim=-1)
    return a - b


class Experts:
    """Vary routed values at runtime, using the same scratch across replays."""

    routing_cfg = None

    def __init__(self, device):
        self.experts_cfg = NS(out_bszn=torch.empty(1, 768, device=device))
        self.latent_in = projection(lambda x: x[:, :768].contiguous())
        self.latent_out = projection(lambda x: x.float().repeat(1, 1, 4))
        self.routed_latent_norm = RMSNorm(None, "latent", 1e-6)
        self.routed_latent_norm.weight = torch.rand(768, dtype=torch.bfloat16, device=device)
        self.shared_experts = NS(
            act_limit=16.0,
            ups=[projection(lambda x: torch.cat((x, x[..., :1024]), dim=-1))],
            downs=[projection(lambda x: x[..., 1024:].float())],
        )
        self.bc = self

    def routing_fn(self, n, cfg, flat, params):
        assert n == 1 and params["use_lora"] is False
        return flat[:, -10:].argmax(dim=-1), flat[:, -1:].float()

    def run_bszN(self, latent, index, weight, decode, lora):
        assert decode and not lora
        self.experts_cfg.out_bszn.copy_(latent.float() * weight + index[:, None].float())


def ordinary(layer, block, final, hidden, embedding, attention):
    h = layer.pre_fc_norm_hidden.forward(hidden, {})
    e = layer.pre_fc_norm_embedding.forward(embedding, {})
    residual = e.float() - h.float()
    query = block.attn_norm.forward(residual, {}, out_dtype=torch.half)
    pre = block.alt_mlp_norm.forward(residual, {}, out_dtype=torch.half)
    post = block.mlp_norm.forward(attention, {}, out_dtype=torch.half, residual_in=residual)
    values = pre[..., :768].float() * pre[..., -1:].float() + pre[..., -10:].argmax(-1, keepdim=True).float()
    routed = block.mlp.routed_latent_norm.forward(values, {}, out_dtype=torch.half)
    up = torch.cat((post, post[..., :1024]), dim=-1)
    ext.clamped_relu2_mul(up, torch.ones_like(up), up, 16.0)
    residual += routed.float().repeat(1, 1, 4) + up[..., 1024:].float()
    return query, final.forward(residual, {})


def check_dispatch():
    """A declined step must call the base implementation exactly once."""
    from exllamav3.architecture import nemochonk_mtp as arch

    model = object.__new__(arch.NemoChonkMTPModel)
    ids, params = torch.zeros((1, 1), dtype=torch.long), {}
    for enabled, eligible in [(False, False), (True, False), (True, True)]:
        output = object() if eligible else None
        with (
            patch.object(arch, "_draft_graphs", enabled),
            patch.object(mtp, "draft_forward", return_value=output) as draft,
            patch.object(arch.Model, "forward_ls", return_value=ids) as ordinary,
        ):
            result = model.forward_ls(ids, params)
            assert result is (output if eligible else ids)
            assert draft.call_count == int(enabled)
            assert ordinary.call_count == int(not eligible)
    model._nova_mtp = object()
    with patch.object(arch.Model, "unload") as unload:
        model.unload()
        unload.assert_called_once()
        assert model._nova_mtp is None


@torch.inference_mode()
def check():
    assert torch.cuda.get_device_capability() == (8, 6)
    torch.manual_seed(3107)
    device = torch.device("cuda", torch.cuda.current_device())

    def norm():
        r = RMSNorm(None, "test", 1e-6, out_dtype=torch.half)
        r.weight = torch.rand(3072, device=device, dtype=torch.bfloat16)
        return r

    layer = NS(pre_fc_norm_hidden=norm(), pre_fc_norm_embedding=norm(), fc=projection(combine))
    block = NS(alt_mlp_norm=norm(), mlp_norm=norm(), attn_norm=norm(), mlp=Experts(device))
    final = norm()
    order = []
    diffs = []
    outputs = []

    def embed(ids, params, out_dtype):
        assert out_dtype == torch.half
        order.append("embedding")
        return params.get("draft_embedding", fallback_embedding)

    def attend(q, params):
        assert params["layer_instance"] == 17 and params["cache_seqlens"].item() == i
        order.append("attention")
        diffs.append((q.view(torch.int16) != expected_query.view(torch.int16)).sum())
        return attention

    host = NS(begin_pass=lambda: order.append("begin"))
    block.attn = NS(forward=attend)
    model = NS(modules=[layer, block, final], _nova_mtp=None, config=NS(moe_cpu_hosts={"text": host}),
               fwd_modules=[(layer, 0, 0), (block, 17, 1), (final, 0, 2)], target_embed=lambda: NS(forward=embed))
    ids = torch.zeros((1, 1), dtype=torch.long)

    def half():
        return torch.randn((1, 1, 3072), device=device, dtype=torch.half)

    params = dict(draft_step=0, target_hidden=half(), attn_mode="flash_attn")
    for changes in ({"use_lora": True}, {"prefill": True}, {"capture": {}}, {"attn_mode": "torch"},
                    {"draft_embedding": torch.empty(1)}, {"target_hidden": half().float()},
                    {"target_hidden": None}, {"skip_lm_head": True}):
        assert mtp.draft_forward(model, ids, params | changes) is None
    assert mtp.draft_forward(model, ids.repeat(2, 1), params) is None
    with torch.inference_mode(False):
        assert mtp.draft_forward(model, ids, params) is None
    with torch.autocast("cuda"):
        assert mtp.draft_forward(model, ids, params) is None
    assert model._nova_mtp is None and not order
    for _ in range(8):
        assert mtp.draft_forward(model, ids, params) is None
    # Only bypass the checkpoint layout check. Attention and cache state
    # must be read from the current call, including after the first replay.
    with patch.object(mtp, "_supported", return_value=True):
        for i in range(256):
            hidden, embedding, fallback_embedding = half(), half(), half()
            attention = torch.randn((1, 1, 3072), device=device) * (0.0, 0.01, 1.0, 10.0)[i % 4]
            p = dict(params, draft_step=i % 4, cache_seqlens=torch.tensor([i]), target_hidden=hidden)
            if i % 3:
                p["draft_embedding"] = embedding
            expected_query, expected = ordinary(layer, block, final, hidden,
                                                embedding if i % 3 else fallback_embedding, attention)
            actual = mtp.draft_forward(model, ids, p)
            assert actual.dtype == torch.half and p["layer_instance"] == 0
            # Check after every replay to catch outputs aliasing graph scratch.
            outputs.append((actual, expected))
    assert order == ["begin", "embedding", "attention"] * len(outputs)
    assert not torch.stack(diffs).any()
    for actual, expected in outputs:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        assert mtp.draft_forward(model, ids, params) is None
    assert mtp.draft_forward(model, ids, params | {"use_lora": True}) is None
    with patch.object(mtp, "lora_epoch", NS(value=mtp.lora_epoch.value + 1)):
        assert mtp.draft_forward(model, ids, params) is None
        assert model._nova_mtp.plan is None
    assert order == ["begin", "embedding", "attention"] * len(outputs)
    print(len(outputs), "MTP graph replays matched changing inputs, live attention and held outputs")


if __name__ == "__main__":
    check_dispatch()
    check()
