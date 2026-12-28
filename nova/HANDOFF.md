# GPU expert allocation and CPU waits on the RTX 3090

[Settings and rollback](README.md#optional-gpu-expert-allocation-by-layer) · [Previous verification kernels](EXPERTS.md)

**The balanced split changed generation throughput by +0.9% in the primary ordinary comparison and +1.8% under matched replay.** Peak sampled memory went up by 80 MiB in the matched runs. Keep this option disabled unless you have measured the tradeoff on your own workload.

## Why change the split?

On one diagnostic trace of the original build, 124 of 448 CPU handoffs accounted for 94% of the total gap between the last shared projection and collection. Several layers usually completed their CPU work under the GPU work. Other layers frequently ran out of time. A uniform allocation gave each of them 304 GPU slots.

The experiment moves capacity between layers at load time. Its goal is to give the layers where more experts are frequently selected a larger GPU share. It leaves CPU worker scheduling, CUDA kernels and stream synchronization intact.

## How Nova allocates the slots

* Nova reads the existing expert history once. For each routed layer, it ranks experts by count and divides the counts by the layer total. This prevents layers with more observations from dominating solely because they have a larger sample.
* Each layer starts 128 slots below its uniform allocation. Nova scores successive groups of eight slots by their combined share of selections. It gives the available slots to the highest scoring groups up to 128 above the uniform allocation. For ties it prefers the earlier group, then the layer key. A uniform history preserves a uniform split.
* The score estimates how many selections could stay on the GPU. It cannot predict CPU execution times, overlap, the mix of future prompts, or draft acceptance. The bounds limit the effect of a stale history.
* All 28 layers must have a complete history of 512 finite, nonnegative counts with total mass of at least 512 per layer. Nova also checks every routed projection’s tensor metadata before applying any change. The 768 → 4096 → 768 expert weights must use matching 2-bit mul1 encodings and half-precision scales.
* The same snapshot supplies the expert ordering and slot allocation throughout the load. The temporary plan is removed even if loading is interrupted. Dynamic exchanges between requests can change which experts occupy these slots. Slot counts change only on a new load.

With the saved history in this comparison, 688 slots moved between layers. The GPU held 8,512 slots and the CPU held 5,824 in both layouts. The balanced GPU counts ranged from 200 to 432. Other histories can give different allocations.

## Test conditions

The reference is Nova `2974e305`, with verification graphs and the SM86 mul1 kernels enabled on both sides. A single RTX 3090 and Ryzen 9 3900X ran NemoChonk Nano 95B A7B EXL3 2.12 bpw, ExLlamaV3 1.7.6 and TabbyAPI `263a7408`. The CPU worker used 11 threads and AVX2 split-K. The context was 262,144 tokens with Q4/Q4 KV and FP32 recurrent state. Each launch used Nova prefill and eight CPU job slots. Drafting used up to four proposals, a confidence threshold of 0.35 and a 15-token prompt-copy path.

The matched benchmark used the initial eligibility checks. The final version adds fallback checks for disabled graphs, overlap or fused decode, and for small budgets. It produced the same 28 slot counts on every balanced launch. All ordinary and diagnostic launches used the final checks.

Each server started from a copy of the same earlier routing and tuning data. It ran one sequence at a time, with 4,096 and 16,384-token warm-ups excluded. The measured prompts used greedy sampling and zero prompt reuse. The allocation was chosen before the comparisons. Each primary experiment ran in both orders. Throughput divides total generated tokens by engine generation seconds. Client elapsed time includes prompt processing, generation and streaming. Wins count requests with lower elapsed time.

## Ordinary requests

Both builds chose their own drafts, acceptances and outputs. Each pass used two 32K code prompts and ten shorter coding or writing assignments.

| Group | Pairs | Uniform t/s | Balanced t/s | Rate change | Uniform s | Balanced s | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform first | 12 | 127.51 | 126.11 | -1.1% | 39.43 | 39.73 | 5 |
| Balanced first | 12 | 128.15 | 132.01 | +3.0% | 39.30 | 38.59 | 9 |
| Combined | 24 | 127.83 | 128.99 | +0.9% | 78.73 | 78.32 | 14 |
| 32K code | 4 | 108.09 | 108.09 | +0.0% | 37.23 | 37.30 | 2 |
| Short tasks | 20 | 135.24 | 136.94 | +1.3% | 41.49 | 41.02 | 12 |

The builds generated 6,656 and 6,656 tokens. Median prefill on the four 32K requests per build went from 5,815 to 5,800 tokens/s (-0.3%). Leaving out each prompt in turn from both passes gave aggregate generation changes ranging from +0.4% to +1.7%. This measures sensitivity to individual prompts in these runs.

Draft acceptance was 43.4% and 43.6%, respectively. Subtracting accepted draft tokens from generated tokens gives an estimated 3,569 and 3,530 verification rounds. A change in the number of rounds can outweigh a lower processing time per round.

Complete streamed responses, including reasoning, matched by hash in 0 of 24 cross-build pairs. Across two restarts of the same build, 0 of 12 matched with uniform placement and 0 of 12 matched with balanced placement. Even greedy outputs varied between launches.

## Twenty additional prompts

After the first ordinary comparison, we added five new tasks each for coding, debugging, writing and design. The two remaining launches served these after the ordinary prompts with zero prompt reuse and a 384-token output cap. The balanced build ran first. The GPU reached 83°C across the extra runs, with no thermal slowdown flags in 628 samples. This warm extension has one run order and does not contribute to either headline rate.

| Group | Pairs | Uniform t/s | Balanced t/s | Rate change | Uniform s | Balanced s | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All extra prompts | 20 | 133.19 | 135.14 | +1.5% | 61.59 | 60.79 | 12 |
| Coding | 5 | 132.96 | 137.83 | +3.7% | 15.37 | 14.88 | 3 |
| Debugging | 5 | 131.42 | 133.61 | +1.7% | 15.68 | 15.44 | 2 |
| Writing | 5 | 136.66 | 135.02 | -1.2% | 15.02 | 15.16 | 3 |
| Design | 5 | 131.87 | 134.17 | +1.7% | 15.52 | 15.32 | 4 |

Output totals were 7,680 tokens with the uniform split and 7,680 with the balanced split. Each task category has only five observations.

## Matched replay

A private test harness replayed two recorded schedules while the target and draft models ran. Both sides used the same proposals, accepted tokens and output tokens in all 44 pairs. Matching is enforced here to isolate time spent on comparable work. Ten additional padded assignments per schedule can trigger prompt copying, so the final row removes them.

| Group | Pairs | Uniform t/s | Balanced t/s | Rate change | Uniform s | Balanced s | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform first | 22 | 142.56 | 144.98 | +1.7% | 68.28 | 67.33 | 19 |
| Balanced first | 22 | 148.13 | 151.06 | +2.0% | 66.42 | 65.23 | 21 |
| Combined | 44 | 145.29 | 147.96 | +1.8% | 134.70 | 132.57 | 40 |
| 32K code | 4 | 110.03 | 110.82 | +0.7% | 36.89 | 36.93 | 1 |
| 512-token tasks | 20 | 147.55 | 150.47 | +2.0% | 61.97 | 60.53 | 20 |
| Short tasks | 20 | 156.77 | 160.05 | +2.1% | 35.84 | 35.11 | 19 |
| Without filler | 24 | 142.77 | 145.17 | +1.7% | 72.73 | 72.03 | 20 |

The builds generated 14,336 and 14,336 tokens. Median prefill on the four 32K requests per build went from 5,841 to 5,810 tokens/s (-0.5%). Leaving out each prompt in turn from both passes gave aggregate generation changes ranging from +1.7% to +2.0%. This measures sensitivity to individual prompts in these runs.

### Verification time by draft length

Timing covers the target forward pass, sampling and bookkeeping. It excludes drafting. The first and last round of each request are excluded only from this breakdown. The 15-token prompt-copy path has relatively few observations.

| Draft length | Rounds | Uniform mean ms | Balanced mean ms | Uniform median ms | Balanced median ms | Mean change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1687 | 11.869 | 11.783 | 11.372 | 11.257 | -0.7% |
| 2 | 2453 | 12.231 | 12.079 | 11.485 | 11.184 | -1.2% |
| 3 | 1486 | 13.241 | 12.864 | 12.394 | 11.927 | -2.8% |
| 4 | 826 | 14.406 | 13.871 | 13.517 | 12.867 | -3.7% |
| 15 | 79 | 39.047 | 36.429 | 37.818 | 34.836 | -6.7% |

## CPU work and the exposed gap

Three independent diagnostic launches ran in uniform, balanced, uniform order. Timing from these sessions is excluded from throughput. In each launch, Nsight Systems recorded the same 64 middle rounds of one code request, with four fixed proposals per round. The interval starts when the last shared projection finishes on the GPU and ends when the collector kernel starts. It includes stream operations, scheduling and any remaining CPU work.

The average combined gap across 28 layers changed from 1.26 to 0.75 ms per target step (-40.6%). Each Nsight Systems trace covered the same 64 four-token rounds. The gap includes scheduling and stream overhead. CPU picks changed from 8.40% to 8.07% of 1,422,120 selections per run (-3.8% relative). These counts cover 1,571 rounds with complete routing records for all 28 layers.

In these traces layer 4 went from 304 to 432 GPU slots. Its mean gap fell from 279 to 11 microseconds. Layer 10 gave up 16 slots and its gap rose from 27 to 130 microseconds. The measured gap is only one part of a step. Whole target-step time under the profiler averaged 14.17 ms on the two uniform runs and 14.35 ms with balancing. For the whole-step comparison without profiler overhead, use the 826 four-token rounds in the matched replay table.

The CPU counts come from the later 32K and short requests in those sessions. We read the physical expert IDs after routing, then counted IDs at or above the CPU boundary for their layer. Only rounds with all 28 verification graphs available in all three runs count. The table averages the two uniform runs.

| Layer | Uniform slots | Balanced slots | Uniform gap µs | Balanced gap µs | Uniform CPU picks | Balanced CPU picks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 304 | 408 | 104.5 | 10.1 | 7,946.0 | 2,963.0 |
| 4 | 304 | 432 | 278.6 | 10.7 | 7,745.0 | 1,994.0 |
| 5 | 304 | 416 | 186.3 | 26.7 | 7,589.5 | 2,381.0 |
| 7 | 304 | 360 | 48.8 | 13.5 | 5,115.0 | 3,090.0 |
| 8 | 304 | 432 | 232.5 | 4.4 | 8,535.0 | 1,783.0 |
| 9 | 304 | 368 | 23.7 | 7.5 | 5,152.0 | 2,698.0 |
| 10 | 304 | 288 | 27.5 | 129.9 | 5,035.5 | 5,504.0 |
| 12 | 304 | 288 | 16.7 | 19.1 | 3,108.0 | 3,747.0 |
| 13 | 304 | 352 | 79.4 | 35.0 | 6,200.5 | 3,874.0 |
| 14 | 304 | 272 | 27.2 | 82.9 | 4,422.5 | 5,782.0 |
| 15 | 304 | 280 | 5.2 | 9.2 | 3,712.0 | 4,495.0 |
| 17 | 304 | 256 | 4.9 | 5.9 | 3,619.5 | 5,332.0 |
| 18 | 304 | 272 | 4.9 | 9.1 | 2,031.0 | 3,282.0 |
| 19 | 304 | 272 | 5.8 | 11.8 | 3,762.5 | 5,228.0 |
| 20 | 304 | 280 | 4.5 | 4.5 | 1,676.0 | 2,253.0 |
| 22 | 304 | 200 | 4.5 | 12.7 | 2,209.5 | 6,266.0 |
| 23 | 304 | 288 | 9.2 | 13.9 | 2,272.5 | 3,173.0 |
| 24 | 304 | 240 | 4.5 | 12.4 | 2,625.5 | 5,256.0 |
| 25 | 304 | 312 | 4.5 | 4.9 | 2,299.5 | 2,133.0 |
| 27 | 304 | 280 | 4.5 | 6.1 | 2,050.0 | 2,880.0 |
| 28 | 304 | 296 | 6.6 | 8.6 | 2,860.5 | 3,157.0 |
| 29 | 304 | 216 | 8.1 | 67.7 | 2,735.5 | 5,370.0 |
| 30 | 304 | 264 | 32.7 | 71.0 | 4,301.5 | 6,383.0 |
| 32 | 304 | 256 | 48.0 | 77.6 | 4,194.5 | 5,993.0 |
| 33 | 304 | 280 | 8.1 | 21.9 | 5,109.5 | 5,778.0 |
| 34 | 304 | 288 | 10.5 | 25.2 | 3,954.0 | 4,662.0 |
| 36 | 304 | 272 | 5.9 | 8.7 | 4,065.0 | 5,437.0 |
| 37 | 304 | 344 | 63.6 | 38.0 | 5,061.0 | 3,919.0 |

The first attempt to record per-layer CPU picks detected shared routing storage and was discarded. The three completed launches copied each layer’s physical IDs immediately after submission during the prediction check. This recording was off during the Nsight trace and throughput runs.

## Numerical checks

On 3,328 identical token prefixes, two uniform runs chose the same top token 97.27% of the time. Balanced matched the two reference runs 97.46% of the time on average. CPU and GPU arithmetic can differ. We examined the target logits before substituting the recorded token. All three launches replayed identical token histories on two code prompts of 32K tokens and ten shorter prompts. The negative log probability below is the average assigned to the previously generated tokens, in nats. This comparison cannot establish model quality.

| Run | CPU selections | Gap per round ms | Mean negative log probability | Top token matches vs first |
| --- | ---: | ---: | ---: | ---: |
| Uniform first | 119,134 | 1.304 | 0.3159 | 3,328 / 3,328 |
| Balanced | 114,813 | 0.749 | 0.3124 | 3,239 / 3,328 |
| Uniform repeat | 119,643 | 1.219 | 0.3142 | 3,237 / 3,328 |

## GPU conditions

| Launch | Split | Ready s | Peak MiB | Median MHz | Peak °C | Thermal flags / samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| b1 | Uniform | 25.95 | 22576 | 1875 | 79 | 5 / 365 |
| d1 | Balanced | 24.69 | 22656 | 1875 | 80 | 2 / 359 |
| d2 | Balanced | 24.41 | 22654 | 1860 | 81 | 0 / 348 |
| b2 | Uniform | 24.98 | 22574 | 1860 | 81 | 6 / 354 |
| natural0 | Uniform | 25.60 | 22572 | 1875 | 80 | 2 / 216 |
| natural1 | Balanced | 24.08 | 22652 | 1860 | 80 | 5 / 217 |
| natural2 | Balanced | 24.10 | 22652 | 1875 | 80 | 0 / 211 |
| natural3 | Uniform | 24.85 | 22572 | 1860 | 80 | 3 / 215 |

Time to ready uses the server log interval from configuration selection to serving the local API. GPU samples were taken about every 200 ms on scored requests. These are observed peaks. The first four launches ran matched replay and the final four ran ordinary requests. Warm-ups, additional prompts, functional checks and traces are excluded. Clock changes, routing differences and repeated prompts limit generalization.

## Regression tests

All eight new allocation tests passed. They cover budget conservation, block ranking, incompatible tensor layouts, invalid history, fallback modes and cleanup on a failed load. Nova checks passed, including the 192 synthetic expert graph comparisons. With balancing enabled 95 focused tests passed. With the switch unset 603 generator and CPU MoE tests passed and 99 were skipped.

A clean launch with the new code enabled returned all three markers exactly from both 32,768 and 261,888 fresh tokens. The long prompt measured 4,871 prefill tokens/s on one run. Text, vision, two-turn reuse of 8,192 cached tokens, streamed tool-call arguments and recall of the tool result passed. These are functional checks. No general intelligence score was measured.
