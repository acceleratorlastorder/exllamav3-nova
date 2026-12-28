# CPU expert computation on a Ryzen 9 3900X

[Build and rollback](README.md#optional-avx2-expert-kernel-on-linux) · [Previous GPU allocation study](HANDOFF.md)

**The AVX2 kernel increased effective split-K throughput by 8.9%.** Generation changed by +0.9% for matched work, +3.1% on ordinary requests and +4.3% on twenty extra prompts. The switch stays off by default.

## How it works

The two routed expert projections in NemoChonk Nano 95B A7B EXL3 2.12 bpw have integer 2-bit weights. On x86-64 Linux, the [native CPU kernel](../exllamav3/exllamav3_ext/cpu/moe_mul1_avx2.cpp) specializes the existing paired AVX2 path for those 768 × 4096 and 4096 × 768 swizzled mul1 projections. It handles one through four activation rows, including wide rows and split-K partial sums. The model file, CPU weight layout, GPU allocation, CUDA kernels and draft policy stay unchanged.

* The tensor-core permutation places two 16-bit states for rows r and r+2 exactly 16 bits apart in the packed stream. One shift across adjacent words extracts the pair. A local byte shuffle places each group of four signed activations in order 2, 0, 3, 1. Only the active K slice is shuffled. Each call reserves up to 32 KiB of stack scratch space.
* A mask, shift and add sum the lower two product bytes. The upper two retain the unsigned-byte multiply-add. Both sums fit exactly in 16 bits and the dot product still accumulates in 32 bits.
* The inner loop handles one 16-column tile at a time. Empty inline assembly constraints guide register allocation without emitting hardware fences. In this GCC 13 build the one-row inner loop uses zero word blends and 16 byte multiply-adds per tile. The regular path uses 16 blends and 32 byte multiply-adds. These are static counts from the disassembly.

## CPU throughput

The built-in tier probe measured effective GB/s for the 768 × 4096 two-bit expert workload using 11 threads. Values are medians of 10 samples per setting in the same locally built extension, collected in groups of five with the switch off, on, on and off. The installed wheel is a separate reference with 20 samples. The rightmost column compares only the two local runs. This metric counts expert weight bytes per second and includes computation.

| Schedule | Wheel, GCC 11 | Rebuilt, off | Rebuilt, on | Kernel gain |
| --- | ---: | ---: | ---: | ---: |
| AVX2 split-K | 17.39 | 18.44 | 20.09 | +8.9% |
| AVX2 | 16.61 | 17.53 | 19.18 | +9.4% |

The rebuilt path with the kernel enabled measured +15.5% relative to the wheel. Compilation and packaging differ between the two builds. Every timed model launch used the same GCC 13 binary and selected split-K. A separate repeat with the supplied check measured 18.241 GB/s off and 19.890 GB/s on (+9.04%).

## Model benchmark

Nova on ExLlamaV3 1.7.6 and TabbyAPI `263a7408` ran one sequence on one RTX 3090. The control used the regular CPU path from revision `d05d711b`. Both sides enabled Nova prefill, eight CPU slots and verification graphs. All 28 routed layers started with 304 GPU and 208 CPU expert slots. Each launch started with the same routing and tuning files. Dynamic MTP proposed up to four tokens with confidence 0.35. Prompt copying could propose 15. Context was 262,144 tokens, KV was Q4/Q4 and recurrent state used FP32.

The measured prompts used greedy sampling with zero prompt reuse. Two warm-ups per launch were excluded. Generation rate divides total output tokens by engine generation seconds. Times in seconds include prefill, generation and streaming. Faster counts requests with lower elapsed time when enabled.

## Ordinary requests

Each setting chose its own drafts and outputs. The two passes used the same 32K Python and SQL prompts and ten shorter coding or writing tasks.

| Group | Pairs | Off t/s | On t/s | Change | Off s | On s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 126.68 | 130.59 | +3.1% | 79.27 | 77.48 | 14 |
| Off first | 12 | 127.95 | 129.70 | +1.4% | 39.36 | 38.90 | 5 |
| On first | 12 | 125.44 | 131.49 | +4.8% | 39.91 | 38.58 | 9 |
| 32K code | 4 | 110.66 | 111.14 | +0.4% | 36.89 | 36.79 | 1 |
| Short tasks | 20 | 132.44 | 137.82 | +4.1% | 42.38 | 40.69 | 13 |

Median prefill for four fresh 32K requests per setting went from 5,825 to 5,841 tokens/s (+0.3%). Leaving out each distinct prompt in turn across both orders produced generation changes between +2.1% and +4.2%. This range measures sensitivity to this prompt set.

The two settings generated 6,656 and 6,656 tokens, with 43.6% and 43.4% draft acceptance. The estimated number of verification rounds rose from 3,485 to 3,538. Generation time per round fell from 15.076 to 14.406 ms.

Full streamed responses matched by hash in 0 of 24 cross-setting pairs. Repeating the same setting across restarts reproduced 0 of 12 responses with the switch off and 0 of 12 with it on. These are speed tests. They do not establish a difference in answer quality.

## Additional prompts

These twenty prompts used up to 384 output tokens each. The accelerated path ran first. Each category has only five observations.

| Group | Pairs | Off t/s | On t/s | Change | Off s | On s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 20 | 130.92 | 136.53 | +4.3% | 62.49 | 59.98 | 16 |
| Coding | 5 | 134.83 | 140.04 | +3.9% | 15.15 | 14.59 | 4 |
| Debugging | 5 | 132.32 | 134.17 | +1.4% | 15.57 | 15.38 | 3 |
| Writing | 5 | 127.15 | 137.14 | +7.9% | 16.03 | 14.86 | 5 |
| Design | 5 | 129.64 | 134.93 | +4.1% | 15.73 | 15.16 | 4 |

Both settings generated 7,680 tokens. The estimate for verification rounds fell from 4,092 to 3,942. Average time per round changed by -0.5%. Most of the throughput improvement in this set came from fewer rounds. We estimate the number of rounds in uninstrumented runs by subtracting accepted draft tokens from total output tokens.

## Matched replay

The private replay harness fixed draft tokens, acceptances and output tokens while the draft and target models ran. Each path completed 6,619 verification rounds and generated 14,336 tokens. The 512-token prompts contain filler that can trigger long copies. One writing request accepted 328 tokens from 15-token proposals. The row without filler excludes the 512-token group.

| Group | Pairs | Off t/s | On t/s | Change | Off s | On s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 145.94 | 147.29 | +0.9% | 133.96 | 132.76 | 36 |
| Off first | 22 | 143.50 | 144.43 | +0.6% | 67.75 | 67.35 | 17 |
| On first | 22 | 148.47 | 150.27 | +1.2% | 66.21 | 65.41 | 19 |
| 32K code | 4 | 110.74 | 111.06 | +0.3% | 36.70 | 36.75 | 2 |
| Short tasks | 20 | 157.44 | 158.32 | +0.6% | 35.66 | 35.41 | 15 |
| 512-token tasks | 20 | 148.15 | 150.12 | +1.3% | 61.60 | 60.60 | 19 |
| Without filler | 24 | 143.48 | 144.16 | +0.5% | 72.36 | 72.15 | 17 |

Median prefill for four fresh 32K requests per setting went from 5,888 to 5,857 tokens/s (-0.5%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.7% and +1.0%. This range measures sensitivity to this prompt set.

### Time per target step in milliseconds

First and last rounds are excluded from this breakdown. Target time includes sampling and bookkeeping. All rounds count toward the throughput totals.

| Proposals | Rounds | Mean off | Mean on | Change | Median off | Median on |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.824 | 11.740 | -0.7% | 11.353 | 11.348 |
| 2 | 2,453 | 12.179 | 12.061 | -1.0% | 11.443 | 11.418 |
| 3 | 1,486 | 13.170 | 13.064 | -0.8% | 12.363 | 12.377 |
| 4 | 826 | 14.332 | 14.215 | -0.8% | 13.508 | 13.495 |
| 15 | 79 | 38.387 | 36.218 | -5.6% | 37.280 | 35.231 |

## CPU and GPU overlap

Four separate Nsight Systems traces each replayed 64 identical rounds with four proposed tokens. Each round has 28 routed layers. The gap runs from the end of the last shared projection to the start of the GPU collector. It includes scheduling and stream overhead. The total gap per round averaged 1.260 ms with the switch off and 1.312 ms with it on (+4.1%). CPU work that completes while the GPU is still busy has little effect on total latency.

| Run | Mean sum of gaps, ms | Median, ms | Gaps ≥ 20 µs | Profiled step, ms |
| --- | ---: | ---: | ---: | ---: |
| Off first | 1.302 | 1.150 | 378 | 14.320 |
| On second | 1.143 | 1.058 | 329 | 14.165 |
| On first | 1.480 | 1.185 | 368 | 14.310 |
| Off second | 1.219 | 1.072 | 364 | 13.950 |

The gap fell in the first comparison and rose in the reverse comparison. These traces do not show a repeatable drop in GPU wait time. In the CPU worker logs at 4,096 jobs, the up phase averaged 19.3 GB/s off and 20.4 GB/s on. The down phase averaged 18.55 and 19.35 GB/s. Those are cumulative worker measurements including warm-up, over a longer interval than the GPU trace.

Profiling runs are excluded from throughput. During the measured requests, the GPU reached 83 °C and 22,576 MiB of VRAM. Thermal slowdown flags were active in 47 of 2,913 samples.

As a sensitivity check, we removed each request pair with a sampled thermal flag in either run. For each request we included the 250 ms before and after the estimated client interval. This post hoc filter changes the prompt mix. It cannot rule out unobserved throttling.

* **Matched replay**  Across 35 remaining pairs, generation changed from 149.40 to 151.03 tokens/s (+1.1%).
* **Ordinary requests**  Across 20 remaining pairs, generation changed from 125.43 to 131.14 tokens/s (+4.6%).

## Validation

* The [standalone check](checks/check_avx2.py) compared 360 complete CPU forwards across AVX2 and AVX2 split-K. All 72 eligible and 288 control cases matched bit for bit within the local build. The disabled path also matched the unmodified source built in the same environment. It covers repeated selections, missing routes, different thread counts, wide rows, other dimensions, other bitrates and native packing.
* Comparing the unchanged local rebuild with the installed wheel showed small floating-point differences in 62,680 of 1,244,160 elements of the synthetic outputs. The maximum absolute difference was 0.000544. The kernel comparison uses one binary for both settings.
* All three markers were retrieved at both 32,768 and 261,888 fresh tokens. The larger test measured 4,888 prefill tokens/s. Vision, 8,192-token prefix reuse, streamed tool arguments and tool follow-up checks passed.
* The focused suite passed 95 tests with the new switch enabled. With the switch unset, 603 generator and CPU tests passed and 99 were skipped. The Nova CUDA checks passed, including 192 routed expert graph replays.
