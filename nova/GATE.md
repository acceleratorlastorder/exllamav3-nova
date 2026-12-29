# FP32 expert routing during NemoChonk verification

The [optional verification gate](README.md#optional-fp32-verification-gate-on-sm86) speeds up the decision about which experts handle each token. On an RTX 3090 with NemoChonk Nano 95B A7B EXL3 2.12 bpw, the projections across 28 layers took **464.0 → 199.9 µs** per profiled round (-56.92%). In separate runs with identical drafts and outputs, the time for verification and sampling changed -2.16%. The two launch orders gave -2.14% and -2.19%.


| Paired requests | Original tokens/s | Gate tokens/s | Change | Middle 95% across prompts |
| --- | ---: | ---: | ---: | ---: |
| 44 fixed replays | 162.74 | 166.10 | +2.06% | +1.52% to +2.62% |
| 64 ordinary requests | 145.56 | 148.68 | +2.14% | +0.55% to +3.66% |

For ordinary requests, output length and which proposals the model accepts can vary. The interval stays above zero. Use matched replay to estimate the effect at a fixed amount of work. The switch defaults to off. Large prompt batches keep the original implementation.

## What runs on the GPU

Each of 28 mixture-of-experts layers scores 512 experts from 3,072 features per token. For two to five tokens, the original path casts the inputs to float and multiplies by a cached FP32 matrix. The [CUDA kernel](kernels/verify_gate.cu) reads the half-precision activations and weights directly and reuses each weight across the active rows. This halves the weight bytes read by the projection. The original FP32 cache remains available for the ordinary path.

A warp handles 32 neighboring experts and 96 features. Each thread multiplies and adds in FP32, following the observed order of the 32 partitions in the reference matmul on this machine. A second kernel sums the partials in order and writes FP32 scores. The original DS3 kernel applies the selection bias, selects the experts and computes their weights. The new projection uses two GPU kernels in place of three at each layer. The temporary partials occupy 128 to 320 KiB in the shared graph pool. There is no extra packed weight matrix.

The SM86 disassembly contains 192, 288, 384 and 480 FP32 `FFMA` instructions in the four projection kernels. The respective numbers of 128-bit `LDG` instructions are 24, 36, 48 and 60. The compiler reported zero spill loads and stores. These are static counts for the tested build.

The [Python dispatcher](../exllamav3/modules/nova_verify_gate.py) runs during graph capture. It checks the tensor layouts, alignment, CUDA architecture, precision and bias cache. Missing companion libraries, deterministic execution, autocast and the earlier `EXL3_NOVA_ROUTER` experiment leave the existing path in control. The [verification planner](../exllamav3/modules/nova_verify.py) also checks the model, layer, stream, adapters and cache generation. The gate is off by default.

## GPU measurements

Two extra Nsight Systems launches used the same fixed request and 96 matched verification rounds. Times below sum the 28 gate spans from the start of the first projection operation to the end of the reduction, including gaps within a span. They exclude top-k selection. The last three columns give the median time for **one** isolated projection using CUDA events. Each row size had 24 matched samples covering all six run orders four times. Each sample used six graph replays with 16 different matrices per path. Throughput comes from separate runs with profiling disabled.

| Rows | Rounds | Paired gates | Original µs | New µs | Time change | Isolated original µs | Isolated new µs | Older router µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 96 | 2,688 | 463.97 | 199.86 | -56.92% | — | — | — |
| 2 | 21 | 588 | 456.21 | 194.07 | -57.46% | 16.65 | 6.74 | 6.38 |
| 3 | 40 | 1,120 | 461.87 | 193.12 | -58.19% | 15.61 | 6.45 | 6.93 |
| 4 | 20 | 560 | 468.16 | 206.84 | -55.82% | 15.74 | 7.02 | 7.35 |
| 5 | 15 | 420 | 474.86 | 216.64 | -54.38% | 15.92 | 7.05 | 7.30 |

The older `EXL3_NOVA_ROUTER` projection also reads FP16 weights but follows the single-token summation order. Across the synthetic matrices, 100,178 of 114,688 scores differed in their low bits from the multi-row reference. The new gate matched every score. Tiny differences can leave expert choices unchanged. All full-model comparisons use the multi-row reference as the baseline.

Including selection, the 28 spans per round totaled 606.08 → 343.10 µs. Summed projection kernel durations alone were 459.93 → 197.86 µs. Adjacent kernel timestamps in the same stream overlap by up to 192 ns in the trace. The span uses the outer timestamps directly. Host work and CPU expert overlap affect how much of these savings reaches the user.


## Ordinary generation

| Group | Pairs | Orig. t/s | Gate t/s | Change | Orig. s | Gate s | Gate faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ordinary | 64 | 145.56 | 148.68 | +2.14% | 185.69 | 182.32 | 40 |
| Original first | 32 | 146.15 | 147.05 | +0.61% | 92.51 | 92.02 | 18 |
| Gate first | 32 | 144.98 | 150.34 | +3.70% | 93.18 | 90.30 | 22 |
| Original 12 prompts | 24 | 143.60 | 145.30 | +1.18% | 72.94 | 72.35 | 14 |
| Extra 20 prompts | 40 | 146.43 | 150.19 | +2.57% | 112.74 | 109.97 | 26 |

The engine generated every draft and output freely. Each of 32 distinct prompts ran in both orders. Estimated verification rounds went from 11,517 to 11,534. Output per round changed from 1.912 to 1.909 tokens. Mean generation time per round went from 13.13 to 12.84 ms. Each setting generated 22,016 tokens. The share of draft tokens accepted went from 43.77% to 43.65%. In this comparison the rate combines all output tokens and divides by summed generation time. The elapsed columns include prompt processing and streaming. In the request tables the last column counts pairs that finished sooner with the new gate.

Generation rate equals the average tokens per round divided by average seconds per round. The estimated round time changed -2.24% (middle 95% across prompts from -2.92% to -1.54%). Tokens per round changed -0.15% (from -1.69% to +1.38%). Draft acceptance changed -0.12 percentage points (from -0.95 to +0.79 points).

The two 32K code prompts varied between runs. With the original first, the estimated round count went from 425 to 428 and generation changed +0.49%. With the new gate first, the same comparison in original-to-gate order gave 469 to 432 rounds and +6.57%. Each comparison has just two long prompts.

### Original 12 prompts

| Group | Pairs | Orig. t/s | Gate t/s | Change | Orig. s | Gate s | Gate faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 143.60 | 145.30 | +1.18% | 72.94 | 72.35 | 14 |
| Original first | 12 | 145.52 | 144.44 | -0.74% | 36.16 | 36.31 | 5 |
| Gate first | 12 | 141.74 | 146.16 | +3.12% | 36.78 | 36.04 | 9 |
| 32K code | 4 | 121.71 | 126.00 | +3.53% | 35.62 | 35.20 | 3 |
| Short tasks | 20 | 151.79 | 152.29 | +0.33% | 37.33 | 37.15 | 11 |

Median prefill for four fresh 32K requests per setting went from 5,825 to 5,825 tokens/s (+0.00%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.28% and +1.80%. This range measures sensitivity to this prompt set.

### Additional 20 prompts

| Group | Pairs | Orig. t/s | Gate t/s | Change | Orig. s | Gate s | Gate faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40 | 146.43 | 150.19 | +2.57% | 112.74 | 109.97 | 26 |
| Coding | 10 | 147.52 | 155.72 | +5.56% | 27.94 | 26.51 | 8 |
| Debugging | 10 | 145.90 | 148.43 | +1.74% | 28.44 | 28.00 | 7 |
| Writing | 10 | 145.90 | 146.85 | +0.65% | 28.21 | 27.97 | 6 |
| Design | 10 | 146.40 | 150.06 | +2.50% | 28.16 | 27.50 | 5 |

Each task category has five prompts. Each run processed the original 12 prompts and then the 20 additional prompts in one server process, with no reused prompt tokens. Estimated verification rounds went from 8,051 to 8,047. Output per round changed from 1.908 to 1.909 tokens. Mean generation time per round went from 13.03 to 12.71 ms.

## Matched replay

| Group | Pairs | Orig. t/s | Gate t/s | Change | Orig. s | Gate s | Gate faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 162.74 | 166.10 | +2.06% | 123.20 | 121.42 | 41 |
| Original first | 22 | 158.58 | 162.03 | +2.17% | 62.82 | 61.93 | 19 |
| Gate first | 22 | 167.13 | 170.38 | +1.95% | 60.38 | 59.49 | 22 |
| 32K code | 4 | 121.23 | 122.10 | +0.72% | 35.44 | 35.55 | 2 |
| Short tasks | 20 | 177.59 | 182.01 | +2.49% | 31.92 | 31.16 | 20 |
| 512-token tasks | 20 | 164.84 | 168.42 | +2.17% | 55.83 | 54.71 | 19 |
| Without filler | 24 | 160.39 | 163.50 | +1.94% | 67.36 | 66.71 | 22 |

Median prefill for four fresh 32K requests per setting went from 5,888 to 5,841 tokens/s (-0.80%). Leaving out each distinct prompt in turn across both orders produced generation changes between +1.97% and +2.26%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass with the same recorded proposals, acceptances and outputs in each pair. Each order used a different saved sequence per prompt. Both settings processed 6,619 rounds and 14,336 output tokens. Ten 512-token inputs included filler that can trigger copying from the prompt.

| Proposals | Rounds | Orig. mean | Gate mean | Change | Orig. median | Gate median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.029 | 10.808 | -2.00% | 10.598 | 10.349 |
| 2 | 2,453 | 10.951 | 10.705 | -2.24% | 10.193 | 9.898 |
| 3 | 1,486 | 11.545 | 11.304 | -2.09% | 10.716 | 10.453 |
| 4 | 826 | 12.608 | 12.374 | -1.86% | 11.745 | 11.454 |
| 15 | 79 | 35.045 | 33.261 | -5.09% | 32.732 | 32.702 |

Times are in milliseconds for target verification and sampling per round, grouped by proposal count. The table excludes the first and last rounds in each request. The 6,452 rounds with one to four proposals had a mean target time of 11.320 → 11.084 ms (-2.09%). The 15-token group uses prompt copying and exceeds the new kernel’s row limit. Its timing change illustrates variation elsewhere in the system. The throughput measurements include every round.

### Where the time went

| All 6,619 rounds | Original s | Gate s | Change in ms | Change | Middle 95% across prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft and setup | 8.441 | 8.393 | -47.4 | -0.56% | -1.41% to +0.21% |
| Target and sampling | 78.869 | 77.163 | -1706.1 | -2.16% | -2.68% to -1.63% |

Target verification and sampling took less time on 21 of 22 distinct prompts after pooling both orders. The target timer also includes host work. The new kernel only changes eligible GPU projections.

### Four-draft workload

| Order | Pairs | Original t/s | Gate t/s | Change | Original target ms | Gate target ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached repeats | 12 | 124.32 | 125.22 | +0.72% | 11.348 | 11.159 |
| Original first | 6 | 124.14 | 127.06 | +2.35% | 11.346 | 11.082 |
| Gate first | 6 | 124.50 | 123.43 | -0.86% | 11.351 | 11.235 |
| Initial uncached | 2 | 121.01 | 123.08 | +1.71% | 11.598 | 11.298 |

Each launch processed a 512-token code request once uncached and six more times with 256 cached tokens. Each request had 85 fixed four-draft rounds and 144 output tokens. The target times average rounds 9 through 72. These pairs are separate from the primary results.

## Estimated GPU energy

| Workload | GPU watts | GPU J per output token | Change | Original first | Gate first | Middle 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 314.7 → 316.2 | 2.7042 → 2.6783 | -0.96% | -0.80% | -1.12% | -1.92% to -0.27% |
| Ordinary | 320.4 → 320.4 | 2.7024 → 2.6529 | -1.83% | -0.83% | -2.83% | -3.14% to -0.48% |

GPU board power was sampled every 200 ms. The estimate integrates linearly between samples from request start to the end of streaming, including prefill. It holds the nearest reading at edges without samples. Moving the readings by half a sample interval in either direction gave -0.95% and -0.97% on replay. The prompt resampling range omits sensor error, timing alignment error and differences between launches. The figures exclude CPU and other system power. Ordinary requests may generate different outputs.

## Correctness and consistency

A separate instrumented server computed both paths on the same live inputs at every eligible layer. Across 17,668 gate calls, all **28,055,552 FP32 scores**, 547,960 selected IDs and 547,960 FP16 routing weights matched bit for bit. This check ran outside all speed measurements.

The [standalone check](checks/check_gate.py) compared 384 replays with changing inputs and weights, including ties, zeros, small values and partition boundaries. It exercised all four widths with and without correction bias. Compute Sanitizer first reported CUDA error 800 on `cuMemCreate` with expandable segments enabled. We reproduced it using PyTorch alone by enabling expandable segments at runtime and allocating a tensor. All 384 comparisons passed in that gate run. A second run with `EXL3_EXPANDABLE_SEGMENTS=0` passed all 384 comparisons and memcheck reported zero errors. The allocator override applied only to that diagnostic. These comparisons establish agreement with the reference matmul on the tested system. A different library or GPU can use a different summation order.

In independent launches, the top prediction agreed at 3,268 of 3,328 fixed prefixes (98.20%). For comparison, two earlier launches of the previous build with short split-K enabled agreed at 3,265 of those same positions (98.11%). This historical repeat uses the same fixed tokens and native extension. Mean negative log probability of the recorded token was 0.32008 and 0.32029 nats. These launches also contain operations such as [split-K](SPLITK.md) whose rounding can vary between runs.


Full replies including reasoning matched in 0 of 64 ordinary pairs. With the same kernel repeated, 0 of 32 replies matched on the original path and 0 on the new path. An early difference can change the rest of a reply. This measures consistency on a small prompt set. Model quality needs a separate evaluation.


## Test conditions and variation

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV cache, FP32 recurrent state and one sequence. Both settings used the same rebuilt native extension, tuning data, initial routing counts, 8,512 GPU and 5,824 CPU expert slots, frequency-based placement, ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots, in-kernel handoff, compact scan and direct QKVZ projection. The five-row projection stayed off. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens. Both ran with `EXL3_NOVA_WORKERS=1`, `EXL3_NOVA_DRAFT_GRAPH=1` and `EXL3_NOVA_SPLITK=1`. Only `EXL3_NOVA_GATE` changed within each comparison.

All 108 primary pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. The engine reports generation time to 0.01 s. Ordinary rounds are estimated by subtracting accepted drafts from output tokens. The 32K figures track prefill variation.

Resampling distinct prompts with replacement 20,000 times kept both settings and both run orders together. The middle 95% of changes in generation ranged from +1.52% to +2.62% on replay and +0.55% to +3.66% on ordinary requests. Changes in total elapsed time ranged from -2.37% to -0.74% on replay and -3.14% to -0.49% on ordinary requests. Omitting each ordinary prompt in turn gave +1.86% to +2.54% for generation. These intervals reflect prompt mix and omit drift between launches.

Peak sampled memory was 22,658 MiB with the original path and 22,640 MiB with the new gate. In the timed comparisons the GPU temperature peaked at 83°C. Thermal slowdown appeared in 26 of 3,262 samples. A secondary comparison excludes pairs with a thermal flag in or within 250 ms of either request and requires median GPU clocks within 15 MHz. On replay, 20 pairs remained with a rate change of +2.17%. On ordinary generation, 47 pairs remained with a rate change of +2.01%.

## Validation

The Nova checks passed, including 216 expert graph replays, 128 ordered replays, 2,000 attention-only checks and 2,400 QKVZ comparisons. The focused Nova suite had 102 passes. With the experimental switches unset the generator and CPU MoE suites had 610 passes and 99 skips. These suites overlap.

With the new gate enabled, the model retrieved three markers exactly from both 32,768 and 261,888 fresh tokens. The longer prompt measured 4,851 prefill tokens/s in a single functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls and tool result recall passed.
