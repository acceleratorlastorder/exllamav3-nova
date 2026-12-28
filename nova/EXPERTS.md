# Two-bit expert verification on the RTX 3090

[Runtime settings](README.md#optional-verification-graphs-on-sm86) · [Previous verification work](VERIFY.md)

This report covers the first Nova GPU expert implementation. The [follow-up measurements](GPU.md) cover the revised decoder and the smaller down-projection blocks.

**Four-proposal verification averaged 15.30 ms before and 14.43 ms after (-5.7%).** The overall generation rate changed by +3.2% when the draft schedule was fixed and by +2.4% on ordinary requests. The switch stays off by default.

## What changed

Nova uses two new CUDA projection kernels and a reduction kernel inside the existing verification graphs. The scope is one SM86 GPU with a CPU expert split and the 2-bit mul1 expert tensors in NemoChonk Nano 95B A7B EXL3 2.12 bpw. The 2.12 bpw figure applies to the whole checkpoint. The two routed expert projections each have 2-bit weights.

A diagnostic Nsight Systems trace forced four proposed tokens per round. Across 16 rounds, the original up and down expert kernels averaged 1.824 and 1.894 ms respectively. The GPU also spent about 1.108 ms between the last shared projection and the CPU collector across the layers in a round. The gap includes handoff and scheduling costs. It limits how much of a kernel speedup can reach a user. All throughput measurements ran separately without profiling.

The original tensor operation uses eight or fewer activation rows in a 16-row operand. The new kernel puts a full 16-column weight tile there and uses the eight-column operand for the activation rows. Each warp evaluates the tile with one inline PTX matrix multiply instead of two. Both compiled projections contain the Ampere instruction `HMMA.16816.F32`. The kernel retains the four-way reduction over the input dimension, the mul1 correction, the half-precision rounding before the activation, and the eight-warp order for adding expert outputs.

In this first implementation, each block owns 128 columns for a group of slots routed to the same expert. The up projection uses shared memory and runs the activation and rotation within the block. It avoids the old global intermediate and completion counters. The down projection runs before a small reduction kernel. CUDA stream ordering keeps the results visible to that reduction. Routing, the mapping from logical to physical expert slots, CPU submissions, CPU collection and cache updates still run as before.

Only three to five verification rows qualify, corresponding to two to four proposals plus one target token. The one-proposal and 15-token copy paths keep the previous kernels. Fallbacks cover other quantizations, dimensions, bias, activation functions, unsupported tables, explicit native geometry overrides and a missing companion library. The experiment uses the existing `EXL3_NOVA_VERIFY=1` setting. With verification enabled, set `EXL3_NOVA_VERIFY_MOE=0` before import to keep the previous graph implementation alone.

## How the comparison works

* The reference is Nova `260036b8`, already using verification graphs and fused attention-only reads. Both builds use the same ExLlamaV3 1.7.6 native extension and [TabbyAPI 263a7408](https://github.com/theroyallab/tabbyAPI/commit/263a74089a41). The companion kernels unrelated to this change are byte-identical between builds.
* Hardware and settings were one RTX 3090, Ryzen 9 3900X with 11 CPU expert workers, 262,144 context tokens, Q4/Q4 KV, FP32 recurrent state, one sequence, 304 GPU experts and 208 CPU experts per split layer. All runs enabled Nova prefill and eight CPU job slots. Dynamic MTP used up to four proposals, confidence 0.35 and a 15-token prompt-copy path. No long-run placement or adaptive draft controller was enabled.
* Every launch started with copies of the same tuning data and expert counts. Ranked expert swaps between requests remained active. The algorithms can make slightly different placement choices. All scored requests used greedy sampling and zero prompt reuse. Each launch began with 4,096 and 16,384-token warm-ups that are excluded from the scores. The reference ran first for one pass and second for the other.
* Generation throughput divides total output tokens by total engine generation seconds. Client elapsed time includes prefill, streaming and completion. The faster-pair count refers to lower elapsed time. The prefill statistic is the median of per-request throughputs. Repeated prompts and adjacent verification rounds are correlated. The percentages describe these runs on one machine.

## Ordinary generation

The generator made all draft and acceptance decisions. Two 32K code requests and ten short code and prose assignments ran twice per build. All four launches used matching prompts. There was no filler group or replay instrumentation.

| Test | Pairs | Base t/s | New t/s | Rate | Base elapsed (s) | New elapsed (s) | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base first | 12 | 126.25 | 129.54 | +2.6% | 39.72 | 39.08 | 7 |
| New first | 12 | 125.87 | 128.59 | +2.2% | 39.83 | 39.24 | 7 |
| Combined | 24 | 126.06 | 129.07 | +2.4% | 79.55 | 78.32 | 14 |
| 32K code | 4 | 109.25 | 112.86 | +3.3% | 37.11 | 36.62 | 3 |
| Short assignments | 20 | 132.16 | 134.88 | +2.1% | 42.44 | 41.70 | 11 |

Total request time changed by -1.5%. Each build produced 6,656 tokens.

Draft acceptance was 44.2% with the reference and 43.8% with the new kernels. The estimated number of rounds was 3,463 and 3,493, respectively. Median 32K prefill went from 5,815 to 5,820 tokens/s (+0.1%).

Complete streamed output including reasoning matched by hash for 0 of 24 cross-build pairs. Across two restarts of the same version, 0 of 12 replies matched on the reference and 0 of 12 matched on the new code. Greedy generation can diverge even on the same build. Exact equality of isolated expert results cannot establish equality of whole-model outputs or intelligence.

## Sensitivity to individual prompts

We removed one prompt at a time from both builds and both run orders, then recomputed aggregate generation throughput. Across the 12 omissions the ordinary gain ranged from 2.0% to 3.1%. Across 22 omissions in matched replay it ranged from 3.0% to 3.4%. This checks whether a single prompt drove the result. It does not predict the range on other workloads.

## Matched proposals and output tokens

A private harness kept the same proposals, accepted tokens and outputs on both sides. The target and draft models still ran. This isolates the cost of comparable work. The two schedules used the same 22 prompts with different recorded token sequences. Both schedules included ten 512-token assignments with filler. The final row excludes these because the model can copy the filler.

| Test | Pairs | Base t/s | New t/s | Rate | Base elapsed (s) | New elapsed (s) | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base first | 22 | 136.74 | 140.94 | +3.1% | 70.47 | 68.98 | 18 |
| New first | 22 | 143.42 | 148.13 | +3.3% | 68.03 | 66.42 | 21 |
| Combined | 44 | 140.00 | 144.44 | +3.2% | 138.50 | 135.40 | 39 |
| 32K code | 4 | 107.19 | 109.25 | +1.9% | 37.22 | 36.98 | 3 |
| 512-token assignments | 20 | 142.91 | 146.99 | +2.9% | 63.71 | 62.26 | 18 |
| Short assignments | 20 | 149.14 | 155.43 | +4.2% | 37.58 | 36.15 | 18 |
| Excluding filler | 24 | 136.79 | 141.62 | +3.5% | 74.79 | 73.13 | 21 |

Both builds generated 14,336 tokens over 6,619 verification rounds. The output hashes, proposals and acceptances matched in all 44 pairs. The mean target step went from 13.769 to 13.308 ms. Median 32K prefill went from 5,857 to 5,846 tokens/s (-0.2%).

## Verification time by draft length

| Draft tokens | Rounds | Base mean (ms) | New mean (ms) | Base median (ms) | New median (ms) | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1687 | 11.912 | 11.877 | 11.419 | 11.380 | -0.3% |
| 2 | 2453 | 12.834 | 12.237 | 12.145 | 11.488 | -4.7% |
| 3 | 1486 | 13.974 | 13.257 | 13.201 | 12.422 | -5.1% |
| 4 | 826 | 15.296 | 14.430 | 14.469 | 13.588 | -5.7% |
| 15 | 79 | 39.096 | 43.303 | 37.196 | 37.987 | +10.8% |

The timing covers the target forward pass, sampling and generator bookkeeping. It excludes drafting and the first and last round of each reply to limit setup and cleanup effects. The 15-token route bypasses the short decoder. Its timing includes a small number of slow calls, including a 205 ms round in the first candidate replay. All rounds remain in the throughput and elapsed-time tables.

## Sampled GPU conditions

| Launch | Build | Peak MiB | Median MHz | Peak °C | Thermal flags / samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| b1 | Base | 22576 | 1890.0 | 77 | 2 / 376 |
| d1 | New | 22576 | 1890 | 79 | 3 / 367 |
| d2 | New | 22574 | 1875.0 | 80 | 6 / 356 |
| b2 | Base | 22574 | 1860 | 81 | 9 / 363 |
| natural0 | Base | 22572 | 1875 | 80 | 2 / 217 |
| natural1 | New | 22572 | 1860 | 80 | 7 / 213 |
| natural2 | New | 22572 | 1875 | 80 | 2 / 215 |
| natural3 | Base | 22572 | 1875.0 | 80 | 5 / 218 |

Telemetry was sampled about every 200 ms during measured requests. Peak memory is the largest observed sample. GPU clocks and CPU scheduling vary. Launches b1 through b2 are replays. Launches starting with natural are ordinary generations.

## Numerical checks and limitations

We tested two designs. Both matched the native wide kernels exactly across 141 synthetic cases per design. These included repeated and unique experts, masked slots, negative sentinels and rows with no active GPU experts. In an isolated five-row case with 35 active expert groups, the original kernels took 163.7 microseconds and the selected weight-first kernels took 121.2 microseconds. This is the median of six batches of 90 calls, distinct from end-to-end performance.

An instrumented model compared both implementations on identical inputs after the physical expert map had been applied. We checked the first prototype on 756 layer calls and the selected version on 644 layer calls, including 23,733 active picks across 28 layers and all three supported widths. All selected activation elements and GPU routed sums matched bit for bit. The comparison runs are excluded from throughput.

Another 192 graph replays varied the input, routing, masked picks and rows with no GPU experts. Active intermediate activations, down projections and the final routed sums matched the native extension bit for bit. The Nova companion suite passed.

Under NVIDIA Compute Sanitizer with the usual allocator, the first PyTorch allocation produced a `cuMemCreate` permission error (800). This also occurred after importing the original build and allocating a tensor without running expert kernels. The full graph check finished with no invalid access reported. With `EXL3_EXPANDABLE_SEGMENTS=0` for diagnostics, a full memory check and a synchronization check of the expert kernels each reported zero errors. All speed tests retained the original allocator.

The attention-only kernel and residual write matched the PyTorch and RMSNorm reference bit for bit across 2,000 tests, including positive and negative zero. A separate synthetic check replayed 128 layer calls while changing inputs, routing offsets and simulated CPU results. All matched. With the feature enabled, 87 focused tests passed. With the switch unset, the generator and CPU MoE suites reported 595 passed and 99 skipped.

A clean launch with the new code enabled returned all three markers exactly from both 32,768 and 261,888 fresh tokens. The long prompt measured 4,890 prefill tokens/s on one run. Text, vision, two-turn reuse of 8,192 cached tokens, streamed tool-call arguments and recall of the tool result passed. These are functional checks. No general intelligence score was measured.
