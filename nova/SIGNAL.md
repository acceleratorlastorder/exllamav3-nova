# CPU and GPU signaling for split experts on SM86

[Build and settings](README.md#optional-cpu-and-gpu-handoff-on-sm86) · [GPU expert kernels](GPU.md) · [CPU expert kernels](AVX2.md)

**The handoff used 73.6% fewer CUDA stream flag operations** over 3,584 profiled jobs per setting. Matched generation changed by +0.29% across 44 pairs. Running the control first gave +0.20% and the reverse order gave +0.38%. Ordinary generation changed by +1.80% across 24 pairs and by +1.93% on 20 additional prompts. The feature stays off by default. Across 44 matched requests per setting, the total elapsed time changed by -0.19 seconds. For these prompts the improvement is too small to justify a rebuild on its own.

## What changed

* For a small expert job, one CUDA block writes the routes, weights and activations for the CPU worker. After a system fence and a block barrier, one thread publishes the ready sequence with a system-scope release store. The worker can begin while the GPU computes its own experts.
* The stream still waits for the CPU to finish. A single block adds the CPU contribution and signals that the slot is reusable after all threads finish reading it. An empty job still publishes both signals.
* When a slot comes up for reuse, the host reads its completion flag once. Only an exact match with the previous 32-bit sequence at the expected mapped address allows it to omit the stream wait. Other addresses, earlier values and outstanding work retain the cyclic stream wait and the existing worker watchdog.
* The new code targets Linux, SM86, enabled CUDA stream memory operations and aligned buffers with two to five rows of width 768. Submission uses ten routes per row and half-precision activations. Collection uses FP32. These checks run separately. Other cases use the regular operations. An independent fix checks alignment before vectorizing the regular activation copy. A contiguous half tensor can start two bytes past an aligned address.
* The control uses the signaling path of Nova `742009ac`. Both settings use the same rebuilt native extension, including the alignment fix. Only `EXL3_NOVA_HANDOFF` changes between 0 and 1. The companion kernels, CPU arithmetic, model weights, expert placement policy and generation settings are identical.

## Model traces

| Stream operations | Off | On |
| --- | ---: | ---: |
| Ready and consumed writes | 7,168 | 0 |
| Waits for CPU results | 3,584 | 3,584 |
| Waits before reusing slots | 3,584 | 198 |
| Total | 14,336 | 3,782 |

The writes moved into the two kernels. The host confirmed 3,386 prior completions. These counts describe CUDA driver calls. They do not measure how long the GPU stalled.

| Mean ms per round | Off | On | Change |
| --- | ---: | ---: | ---: |
| Before submission | 0.127 | 0.053 | -58.59% |
| Submission kernel | 0.136 | 0.191 | +39.75% |
| Immediately after submission | 0.203 | 0.140 | -31.11% |
| Collection kernel | 0.125 | 0.168 | +34.93% |
| Immediately after collection | 0.114 | 0.052 | -54.62% |
| These five intervals combined | 0.706 | 0.603 | -14.47% |
| Gap before collection | 1.186 | 1.249 | +5.29% |
| Both GPU expert projections | 2.345 | 2.344 | -0.05% |
| Host time in CUDA flag calls | 0.329 | 0.113 | -65.64% |
| Host time launching the two kernels | 0.354 | 0.365 | +3.00% |
| Full target step under profiling | 13.660 | 13.679 | +0.13% |

Nsight Systems recorded the same 64 four-proposal verification rounds in each of four captures, in on, off, off, on order. Times sum 28 routed layers before averaging 128 rounds per setting. The first five intervals include the two handoff kernels and the gaps between those kernels and their immediate neighbors, excluding the gap before collection. Together they averaged 0.735 and 0.676 ms with the switch off and 0.573 and 0.634 ms with it on.

Both kernels took longer because they now perform the notifications themselves. The three neighboring intervals shrank enough to save 102 µs per round in total across all five intervals. The gap before collection grew by 63 µs, leaving a net saving of 39 µs across the six intervals. The full profiled step varied by +0.13%.

The gap before collection runs from the end of the shared projection to the start of the kernel reading the CPU output. It includes scheduling delays. The shift in this gap was +42 µs in one order and +84 µs in the other. The sum of the five intervals and this gap changed by -2.08%. The host rows include time inside the traced CUDA calls and can overlap the GPU rows. They exclude the host sequence check and include profiler overhead. All throughput measurements below ran with profiling disabled.

### Where collection time accumulates

| Collection gap | Jobs | Median µs | P95 µs | At least 100 µs | Share of gap time from those jobs | Queued early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 3,584 | 4.45 | 275.69 | 465 (13.0%) | 81.2% | 3,584 |
| On | 3,584 | 4.48 | 294.49 | 488 (13.6%) | 82.6% | 3,584 |

Here “queued early” means the collection launch returned on the host by the time the preceding GPU projection finished. For these jobs the delay comes after the host has submitted the kernel. The gap can include the wait for the CPU result, stream ordering and device scheduling. It cannot isolate the CPU computation time. The 100 µs cutoff describes the tail of this workload.

## Generation with fixed work

| Group | Pairs | Off t/s | On t/s | Change | Off s | On s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 147.96 | 148.39 | +0.29% | 132.24 | 132.06 | 29 |
| Off first | 22 | 145.40 | 145.69 | +0.20% | 66.95 | 66.97 | 14 |
| On first | 22 | 150.62 | 151.19 | +0.38% | 65.30 | 65.09 | 15 |
| 32K code | 4 | 111.30 | 112.03 | +0.66% | 36.70 | 36.67 | 3 |
| Short tasks | 20 | 159.10 | 159.55 | +0.28% | 35.22 | 35.09 | 13 |
| 512-token tasks | 20 | 150.85 | 151.15 | +0.20% | 60.32 | 60.29 | 13 |
| Without filler | 24 | 144.76 | 145.33 | +0.39% | 71.92 | 71.76 | 16 |

Median prefill for four fresh 32K requests per setting went from 5,862 to 5,846 tokens/s (-0.27%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.21% and +0.33%. This range measures sensitivity to this prompt set.

Both settings ran the draft and target models. The replay harness fixed the draft proposals, accepted tokens and output tokens, covering 6,619 verification rounds and 14,336 output tokens per setting. Each pass used the same 22 prompts with a different saved token sequence. Ten 512-token prompts include filler that can trigger prompt copying. The final row omits these prompts.

| Proposals | Rounds | Off mean | On mean | Change | Off median | On median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.742 | 11.741 | -0.01% | 11.337 | 11.338 |
| 2 | 2,453 | 11.941 | 11.898 | -0.35% | 11.307 | 11.266 |
| 3 | 1,486 | 12.898 | 12.895 | -0.03% | 12.187 | 12.157 |
| 4 | 826 | 14.067 | 14.006 | -0.43% | 13.272 | 13.252 |
| 15 | 79 | 36.852 | 36.348 | -1.37% | 35.818 | 35.670 |

These target times are milliseconds. Each row shows a proposal count. Times include sampling and bookkeeping and omit the first and last round of each request. For the 6,452 rounds with one to four proposals combined, mean time changed from 12.381 to 12.356 ms (-0.20%). Full generation rates include every round. The 15-token prompt copies use the original path.

## Ordinary requests

| Group | Pairs | Off t/s | On t/s | Change | Off s | On s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 129.37 | 131.70 | +1.80% | 78.03 | 77.20 | 16 |
| Off first | 12 | 129.59 | 130.87 | +0.98% | 38.96 | 38.72 | 7 |
| On first | 12 | 129.14 | 132.54 | +2.63% | 39.07 | 38.48 | 9 |
| 32K code | 4 | 110.42 | 116.72 | +5.70% | 36.88 | 36.18 | 4 |
| Short tasks | 20 | 136.39 | 136.97 | +0.43% | 41.15 | 41.02 | 12 |

Median prefill for four fresh 32K requests per setting went from 5,841 to 5,836 tokens/s (-0.09%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.79% and +2.77%. This range measures sensitivity to this prompt set.

The engine chose drafts and outputs independently. These launches used two 32K code prompts and ten short code or prose tasks, without replay instrumentation. Mean time per verification round changed from 14.54 to 14.73 ms. The estimated round counts were 3,539 and 3,430. That is 109 fewer rounds with the switch on, even though the average round took longer. The change in the amount of work is large enough to explain the higher aggregate rate. Full streamed replies, including reasoning, matched in 0 of 24 pairs. Repeating each setting across two launches reproduced 1 of 12 replies with the switch off and 0 of 12 with it on. This benchmark measures speed and checks individual operations for numerical agreement. It gives no intelligence score.

### Additional prompts

| Group | Pairs | Off t/s | On t/s | Change | Off s | On s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 20 | 133.61 | 136.19 | +1.93% | 61.40 | 60.15 | 14 |
| Coding | 5 | 137.04 | 139.53 | +1.82% | 14.89 | 14.64 | 4 |
| Debugging | 5 | 135.21 | 132.78 | -1.80% | 15.27 | 15.50 | 4 |
| Writing | 5 | 133.15 | 135.12 | +1.48% | 15.38 | 15.12 | 2 |
| Design | 5 | 129.29 | 137.54 | +6.38% | 15.86 | 14.89 | 4 |

These 20 additional requests followed the second ordinary pass, with the new path first and a cap of 384 output tokens per prompt. Time per round changed from 14.16 to 14.19 ms. The estimated number of rounds changed from 4,059 to 3,974. The single run order and five prompts per category limit interpretation. The middle 95% of resampled rate changes spanned -0.74% to +4.24%.

## Setup and variation

Both sides enabled Nova verification graphs and the AVX2 split-K kernel. Settings were ExLlamaV3 1.7.6, TabbyAPI `263a7408`, NemoChonk Nano 95B A7B EXL3 2.12 bpw, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 304 GPU and 208 CPU experts per routed layer, 262,144 context tokens, Q4/Q4 KV, FP32 recurrent state, one sequence, Nova prefill and eight CPU job slots. Dynamic MTP used up to four proposals, 0.35 confidence and prompt copies of 15 tokens. Ranked swaps between requests remained active. Each launch started with identical placement statistics and tuning data.

All scored requests used greedy decoding with zero prompt reuse. Two warm-ups per launch were excluded. Generation throughput divides total output tokens by summed generation time. The elapsed columns include prefill and streaming. The last column counts pairs that finished sooner with the switch on.

Resampling distinct prompts with replacement 20,000 times, keeping both settings and both orders together, gave a central 95% range of +0.08% to +0.52% for the change in matched generation and -2.15% to +5.59% for ordinary generation. The corresponding range for total matched request time was -0.31% to +0.03%. These ranges describe this prompt mix and do not account for drift between launches.

GPU temperature reached 83°C and peak sampled VRAM was 22,576 MiB. Thermal slowdown flags appeared in 43 of 2,886 samples during the measured requests. Excluding a pair when a flag appeared within 250 ms of either request gave the following secondary checks.

* **Matched requests**  Across 42 remaining pairs, generation changed from 150.72 to 151.19 tokens/s (+0.31%).
* **Ordinary requests**  Across 17 remaining pairs, generation changed from 136.77 to 135.87 tokens/s (-0.66%).
* **Extra prompts**  Across 17 remaining pairs, generation changed from 135.80 to 136.94 tokens/s (+0.84%).

Filtering changes the prompt mix. In particular, ordinary generation was slower on the filtered subset. These differences do not isolate the effect of temperature.

## Kernel checks and compatibility

Each setting passed 1,692 jobs using the first, middle and last slots of a mapped host buffer and two alternating CUDA streams. These checks cover empty and mixed routing, remapped IDs, routing counts, ring pressure, delayed readbacks, sequence rollover through zero, misaligned slices, separate flag storage, alternate widths and disabled stream memory operations. All output bits matched the reference. NVIDIA Compute Sanitizer reported zero errors in the memory and synchronization checks of the handoff kernels with the switch enabled. Only these diagnostics used `EXL3_EXPANDABLE_SEGMENTS=0`.

The Nova suite passed, including 216 expert graph replays and 128 graph ordering checks. All 360 CPU comparisons matched. The focused suite had 95 passes. With the experiment switches unset, the generator and CPU MoE suites had 603 passes and 99 skips.

The model with the switch on recovered all three requested markers at both 32,768 and 261,888 fresh tokens. Long prefill measured 4,891 tokens/s in that single functional run. Image input, a streamed tool call with typed arguments, tool result recall and two-turn reuse of 8,192 tokens also passed.
