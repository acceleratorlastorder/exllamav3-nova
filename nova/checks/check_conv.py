"""Exercise the compact GDP prefill kernel against both stages of the reference path."""
import torch
from exllamav3.modules.gated_delta_net_fn.conv1d import causal_conv1d_update
from exllamav3.modules.nemo_gdp import _packed
from exllamav3.modules.nova_conv import try_conv


def projections(n, scale):
    return tuple(torch.randn((1, n, c), dtype=torch.float16, device="cuda") * scale
                 for c in (3072, 9216, 4608))


@torch.inference_mode()
def check(state_size, slot_type):
    w = torch.randn((16896, 4), device="cuda", dtype=torch.bfloat16)
    state = torch.randn((3, 16896, state_size), device="cuda", dtype=torch.bfloat16)
    ref = state.clone()
    # A nonzero slot, consecutive chunks and a slot switch. Compare the entire
    # ring including unused slots and speculative history beyond the four taps.
    for slot, n, scale in ((2, 288, 1.), (2, 4096, 0.5), (1, 3840, 2.), (2, 1024, 0.01)):
        slots = torch.tensor([slot], device="cuda", dtype=slot_type)
        xs = projections(n, scale)
        result = try_conv(xs, w, state, slots)
        assert result is not None
        expected = _packed(causal_conv1d_update(
            torch.cat(xs, dim=-1), ref, slots, w, None, token_major=True))
        for name, x, y in zip(("q", "k", "v", "state"), result + (state,), expected + (ref,)):
            assert x.dtype == y.dtype and x.shape == y.shape
            assert torch.equal(x.view(torch.int16), y.view(torch.int16)), (name, n, state_size)
        del xs, result, expected, x, y
    for n in (256, 257, 511):
        assert try_conv(projections(n, 1.), w, state, slots) is None
    q, k, v = projections(512, 1.)
    assert try_conv((q, k.float(), v), w, state, slots) is None
    assert try_conv((q, k, v), w, state[:, :, :3], slots) is None
    assert try_conv((q, k, v), w, state, None) is None
    assert try_conv((q, k, v), w[:, :3], state, slots) is None
    assert try_conv((q, k, v), w, state, slots.float()) is None
    unaligned = torch.empty(q.numel() + 1, dtype=q.dtype, device=q.device)[1:].view_as(q)
    assert try_conv((unaligned, k, v), w, state, slots) is None
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert try_conv((q, k, v), w, state, slots) is None
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)
    assert torch.equal(state.view(torch.int16), ref.view(torch.int16))
    print("GDP outputs and entire convolution ring match bit for bit", state_size, slot_type)


if __name__ == "__main__":
    torch.manual_seed(8053)
    check(19, torch.int32)
    check(4, torch.int64)
