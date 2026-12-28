# CUDA graphs for NemoChonk drafting on the RTX 3090

With NemoChonk Nano 95B A7B EXL3 2.12 bpw, replaying the GPU work around draft attention changed ordinary generation from **141.30 to 142.57 tokens/s** (+0.90%). With the same proposals and outputs, generation rose from **159.08 to 161.73 tokens/s** (+1.67%). Total elapsed time on those matched requests fell from 125.12 to 123.79 seconds. They finished sooner in 40 of 44 pairs.

The [switch](README.md#optional-cuda-graphs-for-mtp-drafting) defaults to off. The speedup repeated on fixed work. With ordinary requests the middle 95% of resampled changes spanned -0.45% to +2.31%, so the observed gain depends on the prompt mix. This experiment covers one checkpoint layout and GPU. Both settings used the same [CPU workers](WORKERS.md) and [verification graphs](VERIFY.md). The draft policy and number of proposals are independent of this switch.

For 32K code reviews the outcome varied by task. On the follow-up, the two original tasks changed -5.15% and six other tasks changed +3.17%. The original tasks used repetitive inventory and database definitions. Benchmark the intended workload before enabling the switch. This change targets generation and leaves prefill unchanged.

## What the graphs capture

Each multi-token prediction (MTP) step needs the latest token embedding and target hidden state. The [first graph](../exllamav3/modules/nova_mtp.py) normalizes both, concatenates them, projects to the residual stream and prepares the attention input. The embedding lookup still happens on each call. The live attention call uses current positions, page tables, cache and indexer choices. It runs exactly once.

The second graph records both residual paths, expert selection, routed and shared computations, the residual update and final normalization. It records the three operations of the shared MLP directly because its normal fast path already launches a CUDA graph. The kernels and arithmetic stay the same. The final state is copied so later replays cannot overwrite earlier outputs. Verification, prompt processing and the sampler stay outside these two graphs.

The [entry point](../exllamav3/architecture/nemochonk_mtp.py) tries the graphs on a single stream with one token, one sequence and a 3,072-wide FP16 hidden state. The tested layout has one SM86 draft block with all 512 experts on the GPU, 10 routes per token, a 768-wide latent projection and a 4,096-wide shared expert. The target model can offload experts. The ordinary forward path handles other layouts, LoRA calls, tensor parallelism, unsupported parameters and calls on other streams. The first eight eligible calls warm up the kernels. A capture failure requires a restart with the switch unset. An error after attention is allowed to propagate to avoid writing the draft cache twice. Changes to the LoRA epoch, tensor cache generation or matmul precision start a new warm-up. Reattaching or unloading clears the plan.

## GPU launch counts

Two separate Nsight Systems runs traced a fixed coding request with 96 verification ranges. The table covers 217 matched draft steps between adjacent ranges. Both runs issued the same ordered kernels in each selected region. Distinct CUDA correlation IDs count the launches that submit those kernels.

| Graph region | Kernels | Launches | Median span, µs | Median kernel sum, µs |
| --- | ---: | ---: | ---: | ---: |
| Before attention | 5 | 5 → 1 | 129.02 → 24.13 | 25.22 → 23.84 |
| After attention | 15 | 13 → 1 | 224.61 → 107.46 | 109.54 → 106.40 |

The two regions use 20 kernels per proposal. Graphs reduce the submissions for these regions from 18 to two. The span runs from the first kernel start through the last kernel end in each region. The sum measures just those kernel durations. The first span can include a live embedding lookup in between. Input staging, live attention and copying the returned state also cost time. The unprofiled request timings below include these costs.

### Target verification

In the same code trace with draft graphs enabled, 96 target verification ranges averaged 13.04 ms. EXL3 split-K matrix kernels accounted for 2.33 ms per range. The direct QKVZ kernels took 1.66 ms and the two-bit expert projections took 1.49 ms. The gaps immediately before the 28 CPU result collection kernels summed to 1.01 ms per range. These gaps measure the time since the previous GPU kernel ended. They can also contain memory operations and host submission delays. Profiling adds overhead. These times identify work to investigate and do not predict achievable savings.

## Ordinary generation

| Group | Pairs | Orig. t/s | Graphs t/s | Change | Orig. s | Graphs s | Graphs faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ordinary | 64 | 141.30 | 142.57 | +0.90% | 190.13 | 188.82 | 36 |
| Original first | 32 | 141.62 | 142.13 | +0.36% | 94.90 | 94.73 | 17 |
| Graphs first | 32 | 140.98 | 143.02 | +1.44% | 95.23 | 94.10 | 19 |
| Original 12 prompts | 24 | 139.98 | 139.60 | -0.27% | 74.11 | 74.27 | 13 |
| Extra 20 prompts | 40 | 141.88 | 143.90 | +1.42% | 116.02 | 114.55 | 23 |

The engine generated every draft and output freely. Each of 32 distinct prompts ran in both orders. Estimated verification rounds went from 11,598 to 11,669. Output per round changed from 1.898 to 1.887 tokens. Mean generation time per round went from 13.43 to 13.23 ms. Each setting generated 22,016 tokens. The share of draft tokens accepted went from 43.66% to 43.29%. In this comparison the rate combines all output tokens and divides by summed generation time. The elapsed columns include prompt processing and streaming. In the request tables the last column counts pairs that finished sooner with draft graphs.

Generation rate equals the average tokens per round divided by average seconds per round. The estimated round time changed -1.50% (middle 95% across prompts from -2.46% to -0.62%). Tokens per round changed -0.61% (from -2.20% to +0.88%). Draft acceptance changed -0.38 percentage points (from -1.23 to +0.47 points).

The two 32K code prompts varied between runs. With the original first, the estimated round count went from 439 to 475 and generation changed -5.82%. With draft graphs first, the same comparison in original-to-graphs order gave 428 to 485 rounds and -6.43%. Each comparison has just two long prompts.

### Original 12 prompts

| Group | Pairs | Orig. t/s | Graphs t/s | Change | Orig. s | Graphs s | Graphs faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 139.98 | 139.60 | -0.27% | 74.11 | 74.27 | 13 |
| Original first | 12 | 140.36 | 140.07 | -0.21% | 36.99 | 37.05 | 6 |
| Graphs first | 12 | 139.60 | 139.13 | -0.33% | 37.12 | 37.22 | 7 |
| 32K code | 4 | 123.77 | 116.19 | -6.13% | 35.38 | 36.24 | 0 |
| Short tasks | 20 | 145.70 | 148.58 | +1.97% | 38.73 | 38.04 | 13 |

Median prefill for four fresh 32K requests per setting went from 5,831 to 5,820 tokens/s (-0.18%). Leaving out each distinct prompt in turn across both orders produced generation changes between -1.24% and +0.71%. This range measures sensitivity to this prompt set.

### Additional 20 prompts

| Group | Pairs | Orig. t/s | Graphs t/s | Change | Orig. s | Graphs s | Graphs faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40 | 141.88 | 143.90 | +1.42% | 116.02 | 114.55 | 23 |
| Coding | 10 | 148.43 | 150.41 | +1.33% | 27.68 | 27.35 | 5 |
| Debugging | 10 | 138.08 | 141.80 | +2.70% | 29.95 | 29.24 | 7 |
| Writing | 10 | 140.40 | 142.01 | +1.15% | 29.20 | 28.91 | 7 |
| Design | 10 | 141.02 | 141.75 | +0.52% | 29.19 | 29.05 | 4 |

Each task category has five prompts. Each run processed the original 12 prompts and then the 20 additional prompts in one server process, with no reused prompt tokens. Estimated verification rounds went from 8,169 to 8,119. Output per round changed from 1.880 to 1.892 tokens. Mean generation time per round went from 13.25 to 13.15 ms.

## Additional 32K check

The two long prompts slowed down in both primary comparisons. A separate follow-up kept them and added six different coding and review prompts. All eight inputs had 32,768 uncached tokens, greedy decoding and a 384-token output limit. Four fresh workers ran in order graphs, original, original, graphs. The second pair also reversed the task order. The results below are separate from the 108 primary pairs and energy measurements.

| 32K inputs | Pairs | Original t/s | Graphs t/s | Change | Output tokens | Original round ms | Graphs round ms | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 16 | 166.19 | 166.78 | +0.35% | 5,255 → 5,417 | 15.470 | 15.114 | 125.20 → 126.01 |
| Graphs first | 8 | 166.79 | 164.42 | -1.42% | 2,772 → 2,583 | 15.460 | 15.120 | 63.38 → 62.38 |
| Original first | 8 | 165.53 | 168.99 | +2.09% | 2,483 → 2,834 | 15.480 | 15.108 | 61.82 → 63.63 |
| Two original tasks | 4 | 132.30 | 125.49 | -5.15% | 1,536 → 1,536 | 15.117 | 14.366 | 34.72 → 35.34 |
| Six other tasks | 12 | 185.86 | 191.75 | +3.17% | 3,719 → 3,881 | 15.682 | 15.605 | 90.48 → 90.67 |
| code32-1 | 2 | 166.47 | 180.71 | +8.55% | 556 → 768 | 15.755 | 15.918 | 15.09 → 16.00 |
| code32-2 | 2 | 200.00 | 200.31 | +0.16% | 636 → 639 | 15.588 | 15.190 | 14.91 → 14.89 |
| code32-3 | 2 | 193.68 | 198.14 | +2.30% | 521 → 533 | 16.303 | 16.205 | 14.49 → 14.49 |
| code32-4 | 2 | 178.42 | 175.51 | -1.63% | 653 → 516 | 15.508 | 15.638 | 15.40 → 14.70 |
| inventory32 | 2 | 129.73 | 124.07 | -4.36% | 768 → 768 | 14.874 | 14.463 | 17.45 → 17.69 |
| review32-1 | 2 | 186.09 | 194.38 | +4.46% | 642 → 657 | 15.611 | 15.364 | 15.20 → 15.10 |
| review32-2 | 2 | 192.68 | 202.64 | +5.17% | 711 → 768 | 15.504 | 15.406 | 15.40 → 15.50 |
| sensors32 | 2 | 134.97 | 126.94 | -5.95% | 768 → 768 | 15.378 | 14.269 | 17.27 → 17.65 |

Arrows show the original path first and draft graphs second. Early stops affect the elapsed times. Across these 16 pairs, generation changed +0.35% (middle 95% from -3.31% to +4.01%). Giving every pair equal weight, the mean of the individual rate changes was +1.14% and the median was +2.41%. Generation was faster in 9 pairs. Estimated round time changed -2.30% and output per round changed -1.95%. Median prefill measured 5,679 and 5,679 tokens/s. With graphs enabled, 7 requests finished sooner. The peak sampled temperature was 81°C. The GPU indicated thermal slowdown in 13 of 1257 samples during requests.

## Matched replay

| Group | Pairs | Orig. t/s | Graphs t/s | Change | Orig. s | Graphs s | Graphs faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 159.08 | 161.73 | +1.67% | 125.12 | 123.79 | 40 |
| Original first | 22 | 155.96 | 158.62 | +1.70% | 63.47 | 62.81 | 18 |
| Graphs first | 22 | 162.32 | 164.97 | +1.63% | 61.65 | 60.98 | 22 |
| 32K code | 4 | 118.61 | 119.25 | +0.54% | 35.89 | 35.84 | 3 |
| Short tasks | 20 | 172.62 | 175.88 | +1.89% | 32.69 | 32.24 | 17 |
| 512-token tasks | 20 | 161.65 | 164.63 | +1.84% | 56.54 | 55.70 | 20 |
| Without filler | 24 | 156.21 | 158.51 | +1.48% | 68.58 | 68.09 | 20 |

Median prefill for four fresh 32K requests per setting went from 5,846 to 5,836 tokens/s (-0.18%). Leaving out each distinct prompt in turn across both orders produced generation changes between +1.61% and +1.79%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass with the same recorded proposals, acceptances and outputs in each pair. Each order used a different saved sequence per prompt. Both settings processed 6,619 rounds and 14,336 output tokens. Ten 512-token inputs included filler that can trigger copying from the prompt.

| Proposals | Rounds | Orig. mean | Graphs mean | Change | Orig. median | Graphs median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 0.913 | 0.772 | -15.38% | 0.884 | 0.763 |
| 2 | 2,453 | 1.405 | 1.179 | -16.08% | 1.358 | 1.119 |
| 3 | 1,486 | 1.888 | 1.562 | -17.27% | 1.814 | 1.492 |
| 4 | 826 | 2.349 | 1.929 | -17.88% | 2.279 | 1.871 |
| 15 | 79 | 0.857 | 0.678 | -20.82% | 0.825 | 0.662 |

Times are in milliseconds per draft phase, grouped by proposal count. The table excludes the first and last rounds in each request. The 15-token group uses prompt copying. The throughput measurements include every round.

### Where the time went

| All 6,619 rounds | Original s | Graphs s | Change in ms | Change | Middle 95% across prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft and setup | 10.020 | 8.353 | -1666.8 | -16.64% | -18.15% to -14.90% |
| Target and sampling | 79.363 | 79.597 | +233.6 | +0.29% | +0.12% to +0.48% |

Time spent drafting fell on 22 of 22 distinct prompts across both orders. The change was -16.67% with the original first and -16.60% with graphs first. The timer splits each round at the verification call. The draft timer includes setup and replay bookkeeping. Both timers exclude gaps between rounds. The target and sampling still took 90.5% of the total measured round time with the graphs enabled.

### Four-draft workload

| Order | Pairs | Original t/s | Graphs t/s | Change | Original draft ms | Graphs draft ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached repeats | 12 | 118.19 | 120.92 | +2.31% | 2.424 | 1.980 |
| Original first | 6 | 117.87 | 119.83 | +1.66% | 2.465 | 2.035 |
| Graphs first | 6 | 118.52 | 122.03 | +2.97% | 2.383 | 1.924 |
| Initial uncached | 2 | 115.20 | 120.00 | +4.17% | 2.397 | 1.930 |

Each launch processed a 512-token code request once uncached and six more times with 256 cached tokens. Each request had 85 fixed four-draft rounds and 144 output tokens. The draft times average rounds 9 through 72. These pairs are separate from the primary results.

## Estimated GPU energy

| Workload | GPU watts | GPU J per output token | Change | Original first | Graphs first | Middle 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 317.0 → 317.7 | 2.7664 → 2.7437 | -0.82% | -0.47% | -1.18% | -1.22% to -0.54% |
| Ordinary | 320.9 → 321.1 | 2.7709 → 2.7535 | -0.62% | -0.10% | -1.14% | -2.01% to +0.53% |

GPU board power was sampled every 200 ms. The estimate integrates linearly between samples from request start to the end of streaming, including prefill. It holds the nearest reading at edges without samples. Moving the readings by half a sample interval in either direction gave -0.83% and -0.83% on replay. The prompt resampling range omits sensor error, timing alignment error and differences between launches. The figures exclude CPU and other system power. Ordinary requests may generate different outputs.

## Correctness and consistency

On a separate live replay, the captured and ordinary paths received the same inputs and shared one attention call. All 9,890 steps matched bit for bit at four boundaries, covering the input residual, normalized query, updated residual and final draft state. The [standalone check](checks/check_mtp_graph.py) also compared 256 replays with changing inputs, cache positions, retained outputs and a synthetic router.

In two separate diagnostic launches at 3,328 identical prefixes, the top token matched at 3,262 positions (98.02%). The mean negative log probability of the recorded token was 0.31792 and 0.31799 nats. For each pair, take the larger gap between the two highest logits. The median was 2.719 across all positions and 0.180 where the two predictions differed. These launches include differences from independent restarts.

Full streamed replies including reasoning matched in 0 of 64 ordinary pairs. Repeating the same setting produced 0 of 32 identical replies with the original and 1 of 32 with graphs. An early token difference can change the rest of a response. These checks measure consistency. They give no general intelligence score.

## Test conditions and variation

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV cache, FP32 recurrent state and one sequence. Both settings used the same rebuilt native extension, tuning data, initial routing counts, 8,512 GPU and 5,824 CPU expert slots, frequency-based placement, ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots, in-kernel handoff, compact scan and direct QKVZ projection. The five-row projection stayed off. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens. Both ran with `EXL3_NOVA_WORKERS=1`. Only `EXL3_NOVA_DRAFT_GRAPH` changed within each comparison.

All 108 primary pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. The engine reports generation time to 0.01 s. Ordinary rounds are estimated by subtracting accepted drafts from output tokens. The 32K figures track prefill variation.

Resampling distinct prompts with replacement 20,000 times kept both settings and both run orders together. The middle 95% of changes in generation ranged from +1.33% to +2.02% on replay and -0.45% to +2.31% on ordinary requests. Changes in total elapsed time ranged from -1.56% to -0.68% on replay and -2.01% to +0.42% on ordinary requests. Omitting each ordinary prompt in turn gave +0.65% to +1.23% for generation. These intervals reflect prompt mix and omit drift between launches.

Peak sampled memory was 22,654 MiB with the original path and 22,658 MiB with draft graphs. In the timed comparisons the GPU temperature peaked at 82°C. Thermal slowdown appeared in 55 of 3,337 samples. A secondary comparison excludes pairs with a thermal flag in or within 250 ms of either request and requires median GPU clocks within 15 MHz. On replay, 25 pairs remained with a rate change of +1.51%. On ordinary generation, 44 pairs remained with a rate change of +0.83%.

## Validation

Separate processes confirmed the default, enabled and `EXL3_GRAPHS=0` behavior. The Nova checks passed, including 216 expert graph replays, 128 ordered replays, 2,000 attention-only checks and 2,400 QKVZ comparisons. The focused Nova suite had 102 passes. With the experimental switches unset the generator and CPU MoE suites had 610 passes and 99 skips. These suites overlap.

With the graphs enabled, the model retrieved three markers exactly from both 32,768 and 261,888 fresh tokens. The longer prompt measured 4,856 prefill tokens/s in a single functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls and tool result recall passed.
