# Overlapping NemoChonk CPU expert projections

This optional [scheduler](../exllamav3/exllamav3_ext/cpu/moe_mul1.cpp) removes one pool dispatch from eligible decode jobs. On a Ryzen 9 3900X it reduced median CPU pass time by 1.84% in the same binary. Generation on an RTX 3090 changed by +0.04% in fixed replay and −1.27% on ordinary requests. The switch defaults to off. See [build, activation and rollback](README.md#optional-overlap-of-cpu-expert-projections).

## What runs concurrently

Each CPU expert chunk has 32 blocks of 128 intermediate values per row. A down projection needs all 32 transformed blocks from its own chunk. Previously it also waited for every other chunk to finish the up projection.

With `EXL3_NOVA_PIPELINE=1`, each worker finishes its up tasks, looks for unclaimed up tasks on the other workers and then takes down tasks in the same pool dispatch. Each phase keeps its own work queues. A worker can reach the down queue only after every up task has an owner. It holds no unfinished up task while waiting for data.

An ungated, unsplit up block has one producer. It folds wide rows, transforms the block and increments the chunk's first block counter with release ordering. Before quantizing the intermediate row, a consumer waits for the count to reach 32 using acquire loads. The read-modify-write increments form a release sequence, so the consumer sees the writes from every producer. A slow producer can still delay consumers. The last down block contributions use the existing counters and accumulate experts in the same order.

## Eligibility

* Both `EXL3_NOVA_AVX2=1` and `EXL3_NOVA_WORKERS=1` are required on x86-64 Linux with the `avx2-splitk` tier, 11 participating workers, ten routes per row and two to five rows.
* Both projections must use swizzled integer two-bit weights. The layer must be ungated with hidden size 768 and intermediate size 4,096.
* The job must have at least two chunks. The up projection must use a single K slice because the two stages share a partial-sum buffer. Distinct experts keep the existing choice of down slices. Repeated experts retain [32-column bands](WORKERS.md) where applicable.
* Per-phase CPU profiling keeps the separate dispatches. Jobs outside these conditions retain their previous scheduling.

## CPU timings

The reference was Nova at `ac91efcb` on a Ryzen 9 3900X. Rebuilding the original CPU object with GCC 13 reproduced the previous extension byte for byte. Only the scheduler object changed in the new build. Measuring that same binary with the switch disabled separates the effect of enabling the feature from other effects of recompiling the scheduler.

The CPU test replayed 1,978 nonempty routing patterns with 128 seeded synthetic experts. Each of six launch blocks included all three conditions in a different order. Each process warmed up and ran three measured passes. All 54 output digests matched. Times include the call into the native extension. A pass sums the 1,978 individual durations.

| Metric | Previous build | New build, off | New build, on |
|---|---:|---:|---:|
| Median pass | 377.63 ms | 371.70 ms | 364.85 ms |
| Median job | 157.63 µs | 156.13 µs | 150.97 µs |
| P95 job | 398.77 µs | 396.05 µs | 387.70 µs |
| P99 job | 524.02 µs | 520.62 µs | 510.46 µs |
| Longest job | 0.82 ms | 1.00 ms | 7.14 ms |

Enabling overlap reduced the median pass by 1.84% in the same binary and by 3.38% relative to the previous build. It won five of six launch blocks against the disabled setting and all six against the previous build. Three calls exceeded 1 ms with overlap enabled. All three used four distinct CPU experts.

## Checking for stalls

The first run had no interruption counters. Two follow-ups sampled process-wide context switch counts around each call. The first rotated through 103 patterns with four distinct experts, including all three that produced stalls. Each setting ran 39,000 calls. No call reached 1 ms. Median duration was 284.11 → 270.22 µs and P99 was 315.29 → 307.38 µs from the previous build to overlap. The worst observed call took 526.13 µs before and 469.43 µs with overlap. The earlier 7.14 ms delay remains unexplained.

The second follow-up repeated all 1,978 patterns in 18 passes per setting. Median pass times were 380.04 ms on the previous build, 372.85 ms with the switch off and 367.36 ms with it on. Of 106,812 calls, two exceeded 1 ms. One took 2.17 ms with overlap off and one took 2.96 ms with overlap on. Both coincided with an involuntary context switch in the process. The counters cannot identify the affected thread or establish causality.

To separate timing variability from changes in workload, each call was compared with the median duration for its own job in that setting. The table gives percentiles of the absolute deviations. Typical deviations improved in both runs. The P95 effect changed direction relative to the previous build.

| Variation by job | Previous | Off | On |
|---|---:|---:|---:|
| Median, first run | 1.649 µs | 2.030 µs | 1.548 µs |
| P95, first run | 11.497 µs | 18.498 µs | 14.078 µs |
| Median, repeat | 1.629 µs | 1.813 µs | 1.453 µs |
| P95, repeat | 14.788 µs | 16.299 µs | 12.524 µs |

## Generation on the RTX 3090

NemoChonk Nano 95B A7B EXL3 2.12 bpw ran with Q4/Q4 KV, a 262,144-token window, one sequence, 28 CPU offload layers, MTP and 15-token prompt copy. Each launch started with the same expert placement. Each request used temperature zero and zero prompt reuse. The comparison used the previous build and the new build with overlap enabled. Each condition ran first once. Rates divide total output tokens by total generation seconds.

| Generation | Pairs | Previous, tokens/s | On, tokens/s | Change |
|---|---:|---:|---:|---:|
| Ordinary requests | 20 | 168.01 | 165.87 | −1.27% |
| Previous build first | 10 | 167.59 | 169.41 | +1.08% |
| Overlap first | 10 | 168.42 | 162.49 | −3.52% |
| Fixed replay | 16 | 189.86 | 189.94 | +0.04% |
| Previous build first | 8 | 189.58 | 189.58 | +0.00% |
| Overlap first | 8 | 190.15 | 190.30 | +0.08% |

Each ordinary run covered two 32K prompts and eight 512-token prompts. No ordinary pair produced exactly matching response text across builds. Mean generation time per verification round fell from 13.82 to 13.63 ms. The previous build used 2,465 rounds for 5,724 tokens. With overlap the model needed 2,498 rounds for 5,648 tokens.

Draft acceptance also varied between launches of the same binary. With overlap enabled, one 32K review prompt produced identical 264-token response text in both orders. One launch accepted 178 draft tokens and used 86 rounds at 202.37 tokens/s. The other accepted 120 and used 144 rounds at 128.01 tokens/s. The timing data alone cannot explain why the proposals differed.

Fixed replay forced the same draft and output sequences and verified acceptance counts for 5,020 tokens over 1,950 rounds per build. Host timings from drafting through target verification changed as follows.

| Time per round | Previous | On |
|---|---:|---:|
| Median | 12.383 ms | 12.316 ms |
| P95 | 18.099 ms | 17.985 ms |
| P99 | 33.658 ms | 32.868 ms |
| P99 excluding the first round of each request | 30.640 ms | 31.333 ms |

For each of 975 fixed steps we also measured the absolute time difference between the two runs of the same build. The median fell from 0.231 to 0.185 ms, while P95 rose from 2.175 to 2.369 ms. Two repetitions are insufficient to establish a consistent reduction in long delays.

Median fresh prefill on eight 32K requests per build was 6,136.33 → 6,124.86 tokens/s. The scheduler targets decode. GPU software thermal slowdown appeared in 15 of 631 samples before and 7 of 627 with overlap. Both builds reached 81 °C. Changes in generation rate this small are within the variation observed across launches.

## GPU wait between kernels

Separate Nsight Systems traces measured the same 80 interior verification rounds twice per build, reversing the order for the second pair. The measurement sums 28 gaps per round, each from the end of the preceding shared-expert kernel to the start of CPU result collection on the same CUDA stream. Other GPU work can overlap that interval. The model rates above were measured separately without the profiler.

| Launch order | Paired rounds | Previous mean | On mean | Previous median | On median |
|---|---:|---:|---:|---:|---:|
| Both | 160 | 1.592 ms | 1.450 ms | 1.315 ms | 1.248 ms |
| Overlap first | 80 | 1.732 ms | 1.551 ms | 1.362 ms | 1.279 ms |
| Previous first | 80 | 1.452 ms | 1.350 ms | 1.230 ms | 1.226 ms |
| Both, shorter calls only | 157 | 1.508 ms | 1.428 ms | 1.300 ms | 1.243 ms |

The first three rows retain every call. The last row shows sensitivity to long pauses by removing 3 whole pairs of rounds where a CPU call reached 1 ms in either build. The estimated part of the gap preceding CPU completion averaged 1.453 → 1.312 ms per round across all pairs. The widest clock alignment interval was 3.789 µs.

Expert placement changes during inference. At the same layer and verification step, 1,495 multi-chunk pairs also had matching counts of rows and assignments per expert. The median paired change in CPU time on this subset was -3.62 µs. Shapes can match even when expert identities differ.

## Correctness

* [Worker checks](checks/check_workers.py) passed 1,201 bitwise comparisons with `--pipeline`, including distinct and repeated routes, wide rows, both activation layouts, empty jobs and fallback conditions. The existing 898 worker comparisons also passed with overlap requested.
* A standalone build with AddressSanitizer and UndefinedBehaviorSanitizer matched a single-thread reference on 768 shuffled jobs. A separate instrumented copy delayed one up block by 2.1 ms in each of 768 jobs, mixing distinct and repeated routes. Consumers encountered incomplete data 2,525 times and waited. All final outputs matched the reference. No artificial delays or timing probes are included in the scheduler.
* With the option enabled, `tests/moe_cpu` passed 240 tests. The suite skipped 22 Windows-only cases, 21 slow tests and eight requiring another model checkpoint. Clang 19 also accepted the scheduler source in a syntax-only check.
