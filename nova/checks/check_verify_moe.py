"""Compare captured 2-bit SM86 projections to the native ExLlamaV3 cooperative kernels."""
from types import SimpleNamespace as NS

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import nova_verify_moe as moe


def _projection(k, n, count):
    # Random packed trellis words exercise every 2-bit pattern. Keep the
    # underlying tensors alive while the device pointer tables are in use.
    trellis = torch.randint(-32768, 32768, (count, k // 16, n // 16, 32), dtype=torch.int16)
    suh = torch.randn(count, k, dtype=torch.half) * 0.75
    svh = torch.randn(count, n, dtype=torch.half) * 0.4

    def table(t):
        return torch.arange(count) * (t.stride(0) * t.element_size()) + t.data_ptr()

    return NS(in_features=k, out_features=n, num_linears=count, K=2, mul1=True, mcg=False,
              linears=[NS(inner=NS(bias=None)) for _ in range(count)],
              weights=(trellis, suh, svh), ptrs_trellis=table(trellis), ptrs_suh=table(suh),
              ptrs_svh=table(svh))


def _routes(n, count):
    # Unique, all CPU, all repeated, mixed CPU/GPU, and physical slot edges.
    yield torch.arange(n * 10).view(n, 10)
    yield torch.full((n, 10), count)
    yield torch.arange(10).expand(n, 10)
    yield torch.full((n, 10), count - 1)
    yield torch.arange(n * 10).view(n, 10) + count - 6
    yield torch.full((n, 10), -1)
    for _ in range(58):
        yield torch.randint(-1, count + 36, (n, 10))


def _cases(n, count, x, rw):
    for i, ids in enumerate(_routes(n, count)):
        x.normal_(0., (0., .01, .1, .75)[i % 4])
        rw.uniform_(0., .25)
        if i % 2:
            rw[:, 2] = 0
        yield ids

    # A down-projection warp now stores up to four rows. Exercise every
    # run length, including a partial second warp and non-adjacent slots.
    rw.fill_(.125)
    for length in range(1, 9):
        x.normal_(0., .1)
        ids = torch.full((n, 10), count)
        ids[1, 9] = 0
        ids[0, 4:4 + min(4, length)] = count - 1
        ids[-1, 4:4 + max(0, length - 4)] = count - 1
        yield ids


def _check(n, up, down):
    count = up.num_linears
    slots = n * 10
    cfg = NS(yh=torch.empty(slots, 1, 768, dtype=torch.half),
             interm_a=torch.empty(slots, 1, 4096, dtype=torch.half),
             out_d=torch.empty(slots, 1, 768), out_bszn=torch.empty(n, 768),
             min_expert=0, max_expert=count)
    m = NS(multi_up=up, multi_down=down, experts_cfg=cfg, cpu_split_first=count,
           activation_fn="clamped_relu2", act_limit=16., interm_dtype=torch.half, gated=False,
           num_experts_per_tok=10, expert_size=768, intermediate_size=4096, intermediate_size_padded=4096)
    x = torch.empty(n, 768, dtype=torch.half)
    sel = torch.empty(n, 10, dtype=torch.long)
    rw = torch.empty(n, 10, dtype=torch.half)
    prepared = moe.prepare(m, n, x, sel, rw)
    assert prepared is not None
    runs, args = prepared
    # The native kernel and the candidate have independent scratch buffers.
    refs = [torch.empty_like(t) for t in (cfg.yh, cfg.yh, cfg.interm_a, cfg.interm_a,
                                          cfg.interm_a, cfg.out_d, cfg.out_bszn)]
    had_g, had_u, gu_g, gu_u, act, d_out, expected = refs
    ctr = torch.zeros(slots * 32 + n * 6 + 2 * slots + 3, dtype=torch.int)
    u = (up.ptrs_trellis, up.ptrs_suh, up.ptrs_svh)
    d = (down.ptrs_trellis, down.ptrs_suh, down.ptrs_svh)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        moe.capture(stream, args)
    cases = 0
    for i, ids in enumerate(_cases(n, count, x, rw)):
        sel.copy_(ids)
        # Poison stale scratch and compare only the slots actually selected.
        cfg.out_bszn.fill_(float("nan"))
        cfg.interm_a.fill_(float("nan"))
        cfg.out_d.fill_(float("nan"))
        runs.fill_(-99)
        graph.replay()
        ext.exl3_moe_coop(
            x, sel, rw, 0, count, 768, *u, *u, *d,
            None, None, None, 2, 2, 2, False, True, 5, m.act_limit, 0., False,
            had_g, had_u, gu_g, gu_u, act, d_out, ctr, expected, None, None,
        )
        mask = ((sel >= 0) & (sel < count) & (rw != 0)).view(-1)
        for stage, got, ref in (("activation", cfg.interm_a[mask], act[mask]),
                                ("down", cfg.out_d[mask], d_out[mask]),
                                ("routed sum", cfg.out_bszn, expected)):
            assert torch.isfinite(ref).all(), (n, i, stage)
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)), (n, i, stage)
        cases += 1
    return cases


@torch.inference_mode()
def check():
    assert moe._kernel is not None, "Enable EXL3_NOVA_VERIFY and build the SM86 kernels"
    assert torch.cuda.get_device_capability() == (8, 6)
    torch.manual_seed(38617)
    with torch.device("cuda"):
        up = _projection(768, 4096, 64)
        down = _projection(4096, 768, 64)
        cases = sum(_check(n, up, down) for n in (3, 4, 5))
    print(cases, "expert graph replays matched native activation, down projection and routed sum exactly")


if __name__ == "__main__":
    check()
