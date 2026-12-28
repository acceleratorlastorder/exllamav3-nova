# Revising the two-bit GPU expert kernels on SM86

[Build, switches and fallback](README.md#optional-verification-graphs-on-sm86) · [First GPU implementation](EXPERTS.md) · [CPU baseline](AVX2.md)

**The two GPU projections took 10.7% less time in four-proposal traces.** Matched generation changed by +0.34% across 44 pairs. Running the previous kernel first gave +0.75% and the reverse order gave -0.08%. These tests establish a local kernel improvement. The end-to-end effect is small relative to variation between runs. Ordinary generation changed by +1.51% across 24 pairs and by +0.50% across 20 extra prompts.

## What changed

* The decoder reuses four shifted words for the eight 16-bit windows of the two-bit mul1 trellis. For each word, byte permutation selects bytes one and two followed by two zero bytes. The low half of the same word supplies the window eight bits earlier. Both projections still use the same codebook and tensor-core instructions.
* The up projection keeps a 128-column block so a warp can complete each row's Hadamard transform. The down projection uses 32 columns per block with four warps, one for each K partition. This gives 24 blocks of 128 threads per active expert run in place of six blocks of 256. Each warp can store four rows of down-projection results. Both projections now prefetch four tiles.
* This changes the companion library built by `bash nova/build.sh`. It keeps the existing `EXL3_NOVA_VERIFY=1` opt-in and eligibility checks. The one-proposal path, 15-token prompt copies, prefill, CPU code, expert assignment policy, cache formats, checkpoint and sampling settings are unchanged. The previous Nova library comes from `f562ca08`. Setting `EXL3_NOVA_VERIFY_MOE=0` selects the native ExLlamaV3 expert implementation.

## Model traces

| Mean ms per round | Previous | Revised | Change |
| --- | ---: | ---: | ---: |
| Up projection | 1.258 | 1.166 | -7.3% |
| Down projection | 1.365 | 1.177 | -13.8% |
| Both projections | 2.623 | 2.343 | -10.7% |
| Both plus rotation and reduction | 2.845 | 2.565 | -9.8% |
| Gap before collection | 1.132 | 1.373 | +21.2% |
| Full target step under profiling | 13.974 | 14.135 | +1.2% |

Separate Nsight Systems captures ran in previous, revised, revised, previous order. Each capture used the same 64 verification rounds with four proposals per round. The table sums each operation across 28 routed layers before averaging across 128 rounds per build. The combined projection times averaged 2.623 and 2.623 ms on the previous build and 2.342 and 2.343 ms on the revision. The gap measures time from the final shared projection to the start of CPU result collection on the GPU. It includes stream scheduling. GPU work can overlap CPU computation, so shortening a GPU kernel can increase the time left to wait.

The projection time decreased in every routed layer. Averaged across both orders, the projections saved 280 µs per round while the gap increased by 241 µs. The increase in the gap varied from +449 µs in one order to +32 µs in the other. The complete step took 1.2% longer on average under profiling. All throughput measurements below were made separately with profiling disabled.

## Generation with fixed work

| Group | Pairs | Prev t/s | New t/s | Change | Prev s | New s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 146.75 | 147.25 | +0.3% | 133.13 | 133.02 | 25 |
| Previous first | 22 | 144.17 | 145.25 | +0.8% | 67.44 | 67.15 | 14 |
| New first | 22 | 149.43 | 149.30 | -0.1% | 65.69 | 65.87 | 11 |
| 32K code | 4 | 111.30 | 111.39 | +0.1% | 36.62 | 36.73 | 1 |
| Short tasks | 20 | 157.49 | 157.88 | +0.2% | 35.58 | 35.58 | 11 |
| 512-token tasks | 20 | 149.47 | 150.18 | +0.5% | 60.93 | 60.71 | 13 |
| Without filler | 24 | 143.73 | 144.01 | +0.2% | 72.20 | 72.31 | 12 |

Median prefill for four fresh 32K requests per setting went from 5,878 to 5,841 tokens/s (-0.6%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.2% and +0.4%. This range measures sensitivity to this prompt set.

Both builds ran the draft and target models. The replay harness fixed the draft proposals, accepted tokens and output tokens, covering 6,619 verification rounds and 14,336 output tokens per build. Each pass used the same 22 prompts with a different saved token sequence. Ten 512-token prompts include filler that can trigger prompt copying. The final row omits these prompts.

| Proposals | Rounds | Prev mean | New mean | Change | Prev median | New median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.741 | 11.772 | +0.3% | 11.331 | 11.370 |
| 2 | 2,453 | 12.066 | 11.994 | -0.6% | 11.434 | 11.360 |
| 3 | 1,486 | 13.078 | 12.973 | -0.8% | 12.368 | 12.231 |
| 4 | 826 | 14.240 | 14.125 | -0.8% | 13.541 | 13.325 |
| 15 | 79 | 37.127 | 36.422 | -1.9% | 36.470 | 35.626 |

These target times are milliseconds. Each row shows a proposal count. Times include sampling and bookkeeping and omit the first and last round of each request. For the 4,765 eligible rounds with two to four proposals combined, mean time changed from 12.759 to 12.669 ms (-0.70%). Full generation rates include every round. The one-proposal and 15-token rows give an indication of variability in unchanged paths.

## Ordinary requests

| Group | Pairs | Prev t/s | New t/s | Change | Prev s | New s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 128.22 | 130.15 | +1.5% | 78.48 | 77.62 | 16 |
| Previous first | 12 | 129.09 | 130.10 | +0.8% | 39.06 | 38.80 | 7 |
| New first | 12 | 127.36 | 130.20 | +2.2% | 39.42 | 38.82 | 9 |
| 32K code | 4 | 108.94 | 111.06 | +2.0% | 37.08 | 36.78 | 2 |
| Short tasks | 20 | 135.41 | 137.23 | +1.3% | 41.40 | 40.83 | 14 |

Median prefill for four fresh 32K requests per setting went from 5,836 to 5,841 tokens/s (+0.1%). Leaving out each distinct prompt in turn across both orders produced generation changes between +1.2% and +1.8%. This range measures sensitivity to this prompt set.

The engine chose drafts and outputs independently. These launches used two 32K code prompts and ten short code or prose tasks, without replay instrumentation. Mean time per verification round changed from 14.50 to 14.43 ms. The estimated round counts were 3,580 and 3,545. Full streamed replies, including reasoning, matched in 0 of 24 cross-build pairs. Repeating each build across two launches reproduced 0 of 12 replies on the previous version and 1 of 12 on the revision. This benchmark measures speed and checks individual operations for numerical agreement. It gives no intelligence score.

### Additional prompts

| Group | Pairs | Prev t/s | New t/s | Change | Prev s | New s | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 20 | 132.53 | 133.19 | +0.5% | 61.81 | 61.42 | 10 |
| Coding | 5 | 132.96 | 133.99 | +0.8% | 15.35 | 15.20 | 3 |
| Debugging | 5 | 131.69 | 132.50 | +0.6% | 15.65 | 15.53 | 2 |
| Writing | 5 | 132.05 | 130.52 | -1.2% | 15.47 | 15.63 | 2 |
| Design | 5 | 133.43 | 135.88 | +1.8% | 15.34 | 15.06 | 3 |

These 20 additional requests followed the second ordinary pass, with the revision first and a cap of 384 output tokens per prompt. Time per round changed from 14.34 to 13.92 ms. The estimated number of rounds changed from 4,042 to 4,141. The single run order and five prompts per category limit interpretation.

## Setup and variation

The control is Nova `f562ca08`, including the AVX2 split-K extension enabled on both sides. Each comparison uses identical libraries except for `verify_moe.so`. Settings were ExLlamaV3 1.7.6, TabbyAPI `263a7408`, NemoChonk Nano 95B A7B EXL3 2.12 bpw, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 304 GPU and 208 CPU experts per routed layer, 262,144 context tokens, Q4/Q4 KV, FP32 recurrent state, one sequence, Nova prefill and eight CPU job slots. Dynamic MTP used up to four proposals, 0.35 confidence and prompt copies of 15 tokens. Ranked swaps between requests remained active. Each launch started with identical placement statistics and tuning data.

All scored requests used greedy decoding with zero prompt reuse. Two warm-ups per launch were excluded. Generation throughput divides total output tokens by summed generation time. The elapsed columns include prefill and streaming. The last column counts pairs that finished sooner with the revision.

Resampling distinct prompts with replacement 20,000 times, keeping both builds and both orders together, gave a central 95% range of -0.23% to +0.97% for the change in matched generation and +0.34% to +2.64% for ordinary generation. These ranges describe this prompt mix and do not account for drift between launches.

GPU temperature reached 83°C and peak sampled VRAM was 22,576 MiB. Thermal slowdown flags appeared in 34 of 2,911 samples during the measured requests. Excluding a pair when a flag appeared within 250 ms of either request gave the following secondary checks.

* Matched requests. Across 39 remaining pairs, generation changed from 147.13 to 147.72 tokens/s (+0.4%).
* Ordinary requests. Across 21 remaining pairs, generation changed from 133.37 to 135.23 tokens/s (+1.4%).
* Extra prompts. Across 20 remaining pairs, generation changed from 132.53 to 133.19 tokens/s (+0.5%).

## Kernel checks and compatibility

Synthetic timings cover all three row counts and five routing patterns. CUDA events timed the rotation, both projections and the reduction with 304 GPU experts. Each version used 15 shuffled batches of 88 graph calls per case after warm-up. The median time change across the 15 cases was -12.8% on the first pass and -12.7% in a repeat. These isolated tests reuse expert weights.

To check which changes helped, we reverted one part at a time in three additional builds. In this comparison each batch contained 56 calls, and the median used nine measured batches per case. Negative percentages mean the complete revision took less time.

| Reference variant | Median time change | Cases faster |
| --- | ---: | ---: |
| 128-column down blocks | -5.26% | 10 / 15 |
| Original 2-bit window extraction | -3.10% | 15 / 15 |
| Two-step prefetch | -5.05% | 15 / 15 |
| Full previous kernel | -12.71% | 15 / 15 |

All 216 graph replays matched the native activations, down projections and routed sums bit for bit. The new checks exercise one to eight slots per expert, including writes by a partial second warp. NVIDIA Compute Sanitizer reported zero errors in a memory check and a synchronization check. Only these diagnostics used `EXL3_EXPANDABLE_SEGMENTS=0`. The Nova suite, 360 CPU forward comparisons and 95 focused tests passed. The default suites had 603 passes and 99 skips.

The revised model recovered all three requested markers at both 32,768 and 261,888 fresh tokens. Long prefill measured 4,888 tokens/s in that single functional run. Image input, a streamed tool call with typed arguments, tool result recall and two-turn reuse of 8,192 tokens also passed.
