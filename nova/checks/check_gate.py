"""Exact DS3 verification checks. Use --benchmark for per-projection CUDA event samples."""
import argparse
import contextlib
import csv
from dataclasses import replace
from itertools import permutations
import sys
from unittest.mock import patch

import torch

with contextlib.redirect_stdout(sys.stderr):
    from exllamav3.modules import block_sparse_mlp_routing as routing, nova_verify_gate as gate


def half(*shape):
    return torch.empty(shape, dtype=torch.float16, device="cuda").normal_()


def config(groups, bias):
    return routing.RoutingCFG(
        gate_tensor=half(3072, 512), gate_tensor_t=None, num_experts=512, num_experts_per_tok=10,
        router_logits_bsz1=None, routing_weights_bsz1=None, selected_experts_bsz1=None,
        e_score_correction_bias=bias, e_score_bias_h=None, routed_scaling_factor=3.16,
        n_group=groups, topk_group=max(1, groups // 2), per_expert_scale=None,
    )


def check_guards():
    x = half(3, 3072)
    cfg = config(8, half(512))
    assert gate.project(cfg, x) is None  # Cold bias
    cfg.e_score_bias_f32 = cfg.e_score_correction_bias.float()
    assert gate.project(cfg, x) is not None
    unaligned = half(x.numel() + 1)[1:].view_as(x)
    for other in (x[:1], half(6, 3072), x[:, :-1], x.float(), x.cpu(), x[None],
                  half(3072, 3).T, unaligned):
        assert gate.project(cfg, other) is None
    for other in (replace(cfg, gate_tensor=half(512, 3072).T), replace(cfg, gate_tensor=half(3072, 256)),
                  replace(cfg, gate_tensor=cfg.gate_tensor.float()), replace(cfg, num_experts=256),
                  replace(cfg, num_experts_per_tok=8)):
        assert gate.project(other, x) is None
    for name, value in (("_nova_router", True), ("_kernel", None), ("_fp32", lambda: False)):
        with patch.object(gate, name, value):
            assert gate.project(cfg, x) is None
    with torch.autocast("cuda"):
        assert gate.project(cfg, x) is None
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert gate.project(cfg, x) is None


def check_replay(rows, groups, bias):
    cfg = config(groups, bias)
    x = half(rows, 3072)
    routing.routing_ds3(rows, cfg, x, {})  # Populate the ordinary FP32 gate and bias caches.
    selected = torch.empty(rows, 10, device="cuda", dtype=torch.long)
    weights = torch.empty_like(selected, dtype=torch.half)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        logits = gate.project(cfg, x)
        assert logits is not None
        routing._ds3_group(cfg, logits, selected, weights)
    for index in range(32):
        x.normal_().mul_((0., 2**-22, .1, 1., 16.)[index] if index < 5 else 1.)
        w = cfg.gate_tensor.normal_(std=.02)
        if index == 5:
            w[:, 1::2].copy_(w[:, ::2])  # Adjacent ties
        if index == 6:
            w.zero_()
            w[95::96].normal_()  # Last element in every partition
        cfg.gate_tensor_f32.copy_(w)
        reference = x.float() @ cfg.gate_tensor_f32
        ids, scores = routing.routing_ds3(rows, cfg, x, {})
        graph.replay()
        where = (rows, groups, index)
        assert torch.equal(logits.view(torch.int32), reference.view(torch.int32)), ("logits", where)
        assert torch.equal(selected, ids), ("expert IDs", where)
        assert torch.equal(weights.view(torch.int16), scores.view(torch.int16)), ("weights", where)


def benchmark(rows, writer):
    # Rotate 16 distinct gates to exceed the 3090's L2 on either path.
    configs = [config(1, None) for _ in range(16)]
    inputs = [half(rows, 3072) for _ in configs]
    for cfg in configs:
        cfg.gate_tensor.mul_(.02)
        cfg.gate_tensor_f32 = cfg.gate_tensor.float()
        cfg.gate_tensor_t = cfg.gate_tensor.T.contiguous()

    def project(method, cfg, x):
        if method == 0:
            return x.float() @ cfg.gate_tensor_f32
        if method == 1:
            return gate.project(cfg, x)
        # The older EXL3_NOVA_ROUTER path uses the single-row summation order.
        out = torch.empty((rows, 512), device=x.device, dtype=torch.float32)
        routing.ext.routing_gemv_f32(x, cfg.gate_tensor_t, out)
        return out

    graphs, outputs = [], []
    for method in range(3):
        project(method, configs[0], inputs[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = [project(method, cfg, x)
                   for cfg, x in zip(configs, inputs)]
        graphs.append(graph)
        outputs.append(out)
        for _ in range(5):
            graph.replay()
    different = 0
    for original, candidate, router in zip(*outputs):
        assert torch.equal(original.view(torch.int32), candidate.view(torch.int32))
        different += (original.view(torch.int32) != router.view(torch.int32)).sum().item()
    print("Router score differences", rows, different, len(configs) * rows * 512, file=sys.stderr)
    samples = []
    for order in list(permutations(range(3))) * 4:
        pair = [None] * 3
        for method in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(6):
                graphs[method].replay()
            end.record()
            pair[method] = start, end
        samples.append(pair)
    torch.cuda.synchronize()
    for i, pair in enumerate(samples):
        writer.writerow([rows, i, *(a.elapsed_time(b) * 1000 / (6 * len(configs)) for a, b in pair)])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    assert gate._kernel is not None, "Build the companion kernels and set EXL3_NOVA_GATE=1"
    assert torch.cuda.get_device_capability() == (8, 6)
    torch.manual_seed(3090)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), contextlib.redirect_stdout(sys.stderr):
        check_guards()
        for rows in range(2, 6):
            for groups, bias in ((1, None), (8, half(512)), (8, None)):
                check_replay(rows, groups, bias)
        print("384 gate comparisons passed including expert IDs and weights")
    if args.benchmark:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["width", "sample", "original_us", "gate_us", "router_us"])
        with torch.cuda.stream(stream):
            for rows in range(2, 6):
                benchmark(rows, writer)


if __name__ == "__main__":
    main()
