"""Time just the NemoChonk index scoring kernels on SM86, without any weights."""

import json
from statistics import median

import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn.dsa_triton import (
    _dsa_append_i8_kernel,
    _dsa_indexer_fewq_kernel,
    _dsa_indexer_verify_kernel,
    fewq_grid_y,
)


CAPACITY = 270336
REPEATS = 8


def capture(launch):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(REPEATS):
            launch()
    return graph


def measure(graphs):
    # Alternate order to avoid timing one format only at the highest boost clock.
    samples = {name: [] for name in graphs}
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for i in range(22):
        for name in (reversed(graphs) if i % 2 else graphs):
            start.record()
            graphs[name].replay()
            stop.record()
            stop.synchronize()
            if i >= 2:
                samples[name].append(start.elapsed_time(stop) * 1000 / REPEATS)
    return {name: round(median(times), 2) for name, times in samples.items()}


def run(q, w, pools, pages, count, rows):
    scores = torch.empty((rows, CAPACITY), device=q.device, dtype=torch.float)
    grid = (rows, fewq_grid_y(q.device, rows, CAPACITY // 128))
    kw = dict(S_stride=CAPACITY, scale=512 ** -0.5, BLOCK_N=128, SEQ=rows, EPP=PAGE_SIZE, num_stages=2)
    graphs = {}
    for name, pool in pools.items():
        args = (q, w, pool, scores, count, rows, count - rows, count, pages, pages.numel())

        def original():
            _dsa_indexer_fewq_kernel[grid](
                *args, **kw, H_i=4, H_pad=16, D_i=128, compress_rate=1, num_warps=8,
            )

        def shared():
            _dsa_indexer_verify_kernel[grid](
                *args, **kw, GROUP=4 if rows <= 4 else 8, num_warps=4 if pool.dtype == torch.int8 else 8,
            )

        graphs[name] = capture(original)
        if rows > 1:
            graphs[name].replay()
            ref = scores[:, :count].clone()
            graphs[name + "_shared"] = capture(shared)
            scores.fill_(torch.nan)
            graphs[name + "_shared"].replay()
            if not torch.equal(scores[:, :count], ref):
                raise RuntimeError(f"Shared key scores differ for {name}, {count} tokens, {rows} queries")
    return measure(graphs)


@torch.inference_mode()
def main():
    if torch.version.hip or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6):
        raise SystemExit("Select an SM86 CUDA device")
    torch.manual_seed(193)
    q = torch.randn((5, 4, 128), device="cuda", dtype=torch.half)
    w = torch.randn((5, 4), device="cuda", dtype=torch.half)
    keys = torch.randn((CAPACITY, 128), device="cuda", dtype=torch.half)
    packed = torch.empty((CAPACITY, 144), device="cuda", dtype=torch.int8)
    pages = torch.arange(CAPACITY // PAGE_SIZE, device="cuda", dtype=torch.int32)
    start = torch.zeros(1, device="cuda", dtype=torch.int32)
    _dsa_append_i8_kernel[(CAPACITY,)](
        keys, packed, pages, start, pages.numel(), CAPACITY, PAGE_SIZE, num_warps=1,
    )
    for count in (8191, 32767, 65535, 262143):
        for rows in (1, 2, 4, 5):
            us = run(q, w, {"fp16": keys, "int8": packed}, pages, count, rows)
            print(json.dumps(dict(tokens=count, queries=rows, median_us=us)), flush=True)


if __name__ == "__main__":
    main()
