# Short split-K projections on the RTX 3090

This report records the original Nova implementation. The [ordered reduction update](DEVELOPMENT.md) subsequently changed the summation order in both kernels and tightened the CUDA checks. The timings and variation below describe the earlier build.

The [optional CUDA kernel](README.md#optional-short-split-k-kernels-on-sm86) targets generation on NemoChonk Nano 95B A7B EXL3 2.12 bpw. Across 6,619 verification rounds with the same drafts and outputs, target verification and sampling took **79.822 → 78.604 seconds** (-1.53%). The two launch orders gave -1.15% and -1.91%.

| Paired requests | Original tokens/s | Short tokens/s | Change | Middle 95% across prompts |
| --- | ---: | ---: | ---: | ---: |
| 44 fixed replays | 161.15 | 163.50 | +1.46% | +1.06% to +1.87% |
| 64 ordinary requests | 143.11 | 146.00 | +2.02% | +0.34% to +3.76% |

For ordinary requests, output length and which proposals the model accepts can vary. The interval stays above zero. Use matched replay to estimate the effect at a fixed amount of work. The switch defaults to off. Large prompt batches keep the original implementation.

## What runs on the GPU

The [kernel](../exllamav3/exllamav3_ext/quant/nova_splitk.cuh) swaps the operands of the 16 × 8 × 16 tensor-core operation. Sixteen weight columns now fill the long dimension, with the active input rows on the eight-wide side. Each 16-column product takes one matrix instruction where the original uses two. The kernel loads two 8 × 8 input tiles with `ldmatrix`, stages compressed weights through two shared-memory buffers and transposes the result into the original FP32 partial layout. It preserves the Hadamard transforms, the 128-element accumulation groups and the output type.

We checked the compiled SM86 instructions with `cuobjdump`. In all 17 comparisons the static ratio was four `HMMA.16816.F16` instructions per `LDSM.16.M88.4` in the original product loop and two per `LDSM.16.M88.2` with short split-K. The new kernels used 80 to 119 registers per thread versus 96 to 98 for the originals. Both reported zero local and stack bytes. These counts describe the generated code. Overall timing also includes decoding weights, transforming inputs and reducing the partial sums.

The [dispatcher](../exllamav3/exllamav3_ext/quant/exl3_gemm.cu) checks the switch, GPU architecture and exact parameters of the selected launch. The tuner still chooses the split count. The switch covers 17 combinations of 3-, 4- and 6-bit weights, dimensions, split count and tile size. These are projection precisions in a mixed-precision checkpoint. One-row decoding, the 768-column down projection, the 15-token copy path and unsupported layouts continue through the ordinary dispatcher.

## GPU measurements

Four extra Nsight Systems launches used the same fixed request, in original, short, short, original order. Each pair contributed 96 rounds. We matched launches by round, position, width, precision, output type, tile and partition. Each round ends at the target vocabulary projection. Of 161 split-K launches per round, 133 switched kernels. Times below sum GPU kernel durations and divide by the 192 paired rounds. They exclude drafting and time between kernel launches. The unprofiled requests determine throughput.

| Projections | Paired launches | Original µs | Short µs | Change | Saved µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 30,912 | 2320.15 | 2178.01 | -6.13% | +142.14 |
| Changed | 25,536 | 2104.42 | 1962.73 | -6.73% | +141.69 |
| 3-bit vocabulary | 192 | 446.69 | 370.09 | -17.15% | +76.60 |
| 4-bit | 12,288 | 997.66 | 955.90 | -4.19% | +41.76 |
| 6-bit FP32 output | 13,056 | 660.07 | 636.73 | -3.53% | +23.33 |
| 6-bit unchanged | 5,376 | 215.73 | 215.29 | -0.21% | +0.45 |

Across both orders, all split-K durations changed -6.18% and -6.07%. Unchanged launches provide a measure of run-to-run variation.

Separate CUDA event measurements used synthetic inputs and 15 interleaved samples per kernel. The standalone benchmark warms each CUDA graph four times before sampling. It rotates up to 18 weight buffers for smaller projections. The vocabulary matrix spans 288 MiB and uses one buffer. The short kernel took less median time in 68 of 68 combinations of layout and row count. The median change across combinations was -6.43%, ranging from -25.78% to -0.14%. The model calls some layouts far more often than others.


## Ordinary generation

| Group | Pairs | Orig. t/s | Short t/s | Change | Orig. s | Short s | Short faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ordinary | 64 | 143.11 | 146.00 | +2.02% | 188.15 | 185.12 | 42 |
| Original first | 32 | 143.84 | 145.53 | +1.18% | 93.67 | 92.78 | 18 |
| Short first | 32 | 142.39 | 146.48 | +2.87% | 94.48 | 92.35 | 24 |
| Original 12 prompts | 24 | 139.19 | 144.04 | +3.48% | 74.42 | 72.79 | 18 |
| Extra 20 prompts | 40 | 144.88 | 146.87 | +1.38% | 113.72 | 112.33 | 24 |

The engine generated every draft and output freely. Each of 32 distinct prompts ran in both orders. Estimated verification rounds went from 11,627 to 11,512. Output per round changed from 1.893 to 1.912 tokens. Mean generation time per round went from 13.23 to 13.10 ms. Each setting generated 22,016 tokens. The share of draft tokens accepted went from 43.09% to 43.90%. In this comparison the rate combines all output tokens and divides by summed generation time. The elapsed columns include prompt processing and streaming. In the request tables the last column counts pairs that finished sooner with the short kernel.

Generation rate equals the average tokens per round divided by average seconds per round. The estimated round time changed -1.00% (middle 95% across prompts from -2.14% to +0.18%). Tokens per round changed +1.00% (from -0.47% to +2.60%). Draft acceptance changed +0.82 percentage points (from -0.03 to +1.67 points).

The two 32K code prompts varied between runs. With the original first, the estimated round count went from 464 to 480 and generation changed +3.29%. With the short kernel first, the same comparison in original-to-short order gave 454 to 429 rounds and +0.97%. Each comparison has just two long prompts.

### Original 12 prompts

| Group | Pairs | Orig. t/s | Short t/s | Change | Orig. s | Short s | Short faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 139.19 | 144.04 | +3.48% | 74.42 | 72.79 | 18 |
| Original first | 12 | 139.36 | 144.70 | +3.83% | 37.20 | 36.25 | 9 |
| Short first | 12 | 139.01 | 143.39 | +3.15% | 37.23 | 36.54 | 9 |
| 32K code | 4 | 119.53 | 122.10 | +2.15% | 35.84 | 35.59 | 3 |
| Short tasks | 20 | 146.41 | 152.25 | +3.98% | 38.58 | 37.20 | 15 |

Median prefill for four fresh 32K requests per setting went from 5,825 to 5,831 tokens/s (+0.09%). Leaving out each distinct prompt in turn across both orders produced generation changes between +2.25% and +4.58%. This range measures sensitivity to this prompt set.

### Additional 20 prompts

| Group | Pairs | Orig. t/s | Short t/s | Change | Orig. s | Short s | Short faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40 | 144.88 | 146.87 | +1.38% | 113.72 | 112.33 | 24 |
| Coding | 10 | 150.65 | 151.60 | +0.63% | 27.26 | 27.19 | 5 |
| Debugging | 10 | 140.30 | 146.85 | +4.67% | 29.51 | 28.22 | 9 |
| Writing | 10 | 145.45 | 144.31 | -0.79% | 28.25 | 28.48 | 6 |
| Design | 10 | 143.50 | 144.96 | +1.02% | 28.71 | 28.44 | 4 |

Each task category has five prompts. Each run processed the original 12 prompts and then the 20 additional prompts in one server process, with no reused prompt tokens. Estimated verification rounds went from 8,062 to 8,045. Output per round changed from 1.905 to 1.909 tokens. Mean generation time per round went from 13.15 to 13.00 ms.

## Matched replay

| Group | Pairs | Orig. t/s | Short t/s | Change | Orig. s | Short s | Short faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 161.15 | 163.50 | +1.46% | 124.08 | 122.80 | 37 |
| Original first | 22 | 158.51 | 160.18 | +1.05% | 62.73 | 62.37 | 15 |
| Short first | 22 | 163.88 | 166.97 | +1.89% | 61.35 | 60.43 | 22 |
| 32K code | 4 | 118.43 | 119.91 | +1.25% | 35.79 | 35.73 | 3 |
| Short tasks | 20 | 174.80 | 178.27 | +1.98% | 32.48 | 31.85 | 18 |
| 512-token tasks | 20 | 164.45 | 166.41 | +1.19% | 55.82 | 55.22 | 16 |
| Without filler | 24 | 157.50 | 160.27 | +1.76% | 68.26 | 67.58 | 21 |

Median prefill for four fresh 32K requests per setting went from 5,883 to 5,846 tokens/s (-0.63%). Leaving out each distinct prompt in turn across both orders produced generation changes between +1.37% and +1.55%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass with the same recorded proposals, acceptances and outputs in each pair. Each order used a different saved sequence per prompt. Both settings processed 6,619 rounds and 14,336 output tokens. Ten 512-token inputs included filler that can trigger copying from the prompt.

| Proposals | Rounds | Orig. mean | Short mean | Change | Orig. median | Short median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.167 | 11.022 | -1.30% | 10.713 | 10.587 |
| 2 | 2,453 | 11.117 | 10.943 | -1.56% | 10.340 | 10.185 |
| 3 | 1,486 | 11.722 | 11.547 | -1.50% | 10.871 | 10.712 |
| 4 | 826 | 12.817 | 12.609 | -1.62% | 11.934 | 11.729 |
| 15 | 79 | 33.550 | 32.436 | -3.32% | 31.217 | 31.261 |

Times are in milliseconds for target verification and sampling per round, grouped by proposal count. The table excludes the first and last rounds in each request. The 6,452 rounds with one to four proposals had a mean target time of 11.487 → 11.316 ms (-1.49%). The 15-token group uses prompt copying and exceeds the new kernel’s row limit. Its timing change illustrates variation elsewhere in the system. The throughput measurements include every round.

### Where the time went

| All 6,619 rounds | Original s | Short s | Change in ms | Change | Middle 95% across prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft and setup | 8.414 | 8.366 | -47.4 | -0.56% | -1.56% to +0.49% |
| Target and sampling | 79.822 | 78.604 | -1217.6 | -1.53% | -1.86% to -1.21% |

Target verification and sampling took less time on 22 of 22 distinct prompts after pooling both orders. The target timer also includes host work. The new kernel only changes eligible GPU projections.

### Four-draft workload

| Order | Pairs | Original t/s | Short t/s | Change | Original target ms | Short target ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached repeats | 12 | 122.90 | 123.87 | +0.79% | 11.532 | 11.381 |
| Original first | 6 | 123.25 | 123.43 | +0.14% | 11.509 | 11.415 |
| Short first | 6 | 122.55 | 124.32 | +1.44% | 11.555 | 11.347 |
| Initial uncached | 2 | 121.01 | 122.03 | +0.85% | 11.708 | 11.540 |

Each launch processed a 512-token code request once uncached and six more times with 256 cached tokens. Each request had 85 fixed four-draft rounds and 144 output tokens. The target times average rounds 9 through 72. These pairs are separate from the primary results.

## Estimated GPU energy

| Workload | GPU watts | GPU J per output token | Change | Original first | Short first | Middle 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 314.6 → 315.9 | 2.7231 → 2.7062 | -0.62% | +0.24% | -1.49% | -1.19% to -0.15% |
| Ordinary | 321.4 → 320.5 | 2.7467 → 2.6948 | -1.89% | -1.47% | -2.31% | -3.49% to -0.44% |

GPU board power was sampled every 200 ms. The estimate integrates linearly between samples from request start to the end of streaming, including prefill. It holds the nearest reading at edges without samples. Moving the readings by half a sample interval in either direction gave -0.61% and -0.63% on replay. The prompt resampling range omits sensor error, timing alignment error and differences between launches. The figures exclude CPU and other system power. Ordinary requests may generate different outputs.

## Correctness and consistency

The [CUDA check](checks/splitk/check_splitk.cu) exercises all 17 layouts at two through five rows with changing inputs. One ordinary launch and three graph replays per combination gave 272 comparisons. The individual split partials matched bit for bit and every counter returned to zero. The one-split vocabulary output also matched bit for bit.

The block that finishes last starts the FP32 reduction with its own partial, then adds the others in index order. A change in timing can change which block finishes last. The final arrays differed in 84 of 272 comparisons and in 96 on a second pass. For each tile, the check recomputed every possible last-block order and required an exact match for the entire tile from each kernel. Compute Sanitizer reported zero errors for memory access, synchronization and races on a reduced two-tile, five-row case for each layout.

Four diagnostic launches evaluated the same 3,328 prefixes twice per setting. The top prediction agreed in 6,518 of 6,656 paired comparisons (97.93%). The two original runs agreed with each other 98.29% of the time. The two short-kernel runs agreed 98.11% of the time. The mean negative log probability of the recorded token was 0.31994 and 0.31896 nats. Taking the larger gap between the top two logits in each pair, the median gap was 2.719 overall and 0.156 on disagreements.

Full replies including reasoning matched in 1 of 64 ordinary pairs. With the same kernel repeated, 0 of 32 replies matched on the original path and 0 on the short path. An early difference can change the rest of a reply. This measures consistency on a small prompt set. Model quality needs a separate evaluation.


## Test conditions and variation

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV cache, FP32 recurrent state and one sequence. Both settings used the same rebuilt native extension, tuning data, initial routing counts, 8,512 GPU and 5,824 CPU expert slots, frequency-based placement, ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots, in-kernel handoff, compact scan and direct QKVZ projection. The five-row projection stayed off. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens. Both ran with `EXL3_NOVA_WORKERS=1` and `EXL3_NOVA_DRAFT_GRAPH=1`. Only `EXL3_NOVA_SPLITK` changed within each comparison.

All 108 primary pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. The engine reports generation time to 0.01 s. Ordinary rounds are estimated by subtracting accepted drafts from output tokens. The 32K figures track prefill variation.

Resampling distinct prompts with replacement 20,000 times kept both settings and both run orders together. The middle 95% of changes in generation ranged from +1.06% to +1.87% on replay and +0.34% to +3.76% on ordinary requests. Changes in total elapsed time ranged from -1.62% to -0.58% on replay and -3.13% to -0.20% on ordinary requests. Omitting each ordinary prompt in turn gave +1.63% to +2.35% for generation. These intervals reflect prompt mix and omit drift between launches.

Peak sampled memory was 22,658 MiB with the original path and 22,658 MiB with the short kernel. In the timed comparisons the GPU temperature peaked at 82°C. Thermal slowdown appeared in 25 of 3,302 samples. A secondary comparison excludes pairs with a thermal flag in or within 250 ms of either request and requires median GPU clocks within 15 MHz. On replay, 23 pairs remained with a rate change of +1.75%. On ordinary generation, 40 pairs remained with a rate change of +1.97%.

## Validation

The Nova checks passed, including 216 expert graph replays, 128 ordered replays, 2,000 attention-only checks and 2,400 QKVZ comparisons. The focused Nova suite had 102 passes. With the experimental switches unset the generator and CPU MoE suites had 610 passes and 99 skips. These suites overlap.

With short split-K enabled, the model retrieved three markers exactly from both 32,768 and 261,888 fresh tokens. The longer prompt measured 4,859 prefill tokens/s in a single functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls and tool result recall passed.
