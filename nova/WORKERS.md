# Sharing repeated expert work on the Ryzen 9 3900X

NemoChonk Nano 95B A7B EXL3 2.12 bpw generated **140.81 → 140.97 tokens/s** (+0.11%) in 64 ordinary pairs. With drafts, acceptances and outputs held fixed it generated **157.94 → 158.29 tokens/s** (+0.22%) in 44 pairs.

Keep this switch off by default. The mean gap before collecting CPU work fell 13.82% on a code trace, but most of a verification round runs elsewhere. In ordinary generation, average time per round fell 0.72% and the model needed 71 extra rounds for the same number of output tokens. Generation changed −1.02% with the original scheduler first and +1.24% with bands first. The 0.11% combined gain is smaller than the observed variation across prompts and launches.

See [build, activation and rollback](README.md#optional-avx2-scheduling-for-repeated-experts). Both settings used [AVX2](AVX2.md) on the CPU and the same [handoff](SIGNAL.md), [compact scan](SCAN.md) and [QKVZ projection](QKVZ.md) on the RTX 3090. Only the CPU scheduling flag changed.

## What changed

When multiple rows in a verification step use the same CPU expert, the existing implementation cannot always split a dot product across workers. The intermediate buffer for split-K holds only the two rows required by one token with wide activations. A single repeated expert disables that split for the down projection across the job. Each chunk then has six independent 128-column blocks for 11 workers.

The [CPU scheduler](../exllamav3/exllamav3_ext/cpu/moe_mul1.cpp) now divides each such block into four independent 32-column bands. A task owns two consecutive 16-column tiles, runs the existing AVX2 kernel across the full inner dimension and folds any wide activation rows in its own columns. This gives the pool 24 tasks per chunk. Each task increments the existing counter with acquire-release ordering. The final task applies the 128-column Hadamard transform and accumulates the chunks in their original order once all four bands of every chunk have arrived.

The switch requires x86-64 Linux with GCC or Clang, the avx2-splitk tier, 11 participating workers, ten routes per row, two to five rows and a repeated expert within a chunk. The layer must be ungated with hidden size 768 and intermediate size 4096. Every participating down matrix must use swizzled integer two-bit weights. Unique routes keep the old split-K path when eligible. There are no new allocations, CUDA launches or worker threads.

## Where the GPU waited

Four separate instrumented launches replayed the same code task with one to four drafts. Each traced 96 interior verification rounds across 28 layers with CPU experts. This gave 10,752 jobs including empty ones. The first pair used bands first and the second used the original scheduler first. The collection gap runs from the end of the previous GPU projection to the start of the GPU kernel that adds the CPU result. All 10,752 collector launches returned on the host before the preceding projection finished.

| Mean per round | Original ms | Bands ms | Change |
| --- | ---: | ---: | ---: |
| CPU total | 4.375 | 4.171 | -4.66% |
| Up phase | 1.996 | 1.949 | -2.37% |
| Down phase | 2.258 | 2.104 | -6.81% |
| Collection gap | 1.235 | 1.065 | -13.82% |
| Gap before CPU completion, estimate | 1.092 | 0.922 | -15.54% |
| Gap after completion, estimate | 0.143 | 0.142 | -0.69% |

The table sums the 28 layer times in each round and averages the rounds. The GPU works during much of the CPU computation. Adding CPU time to the collection gap would double count some of that time. The gap is measured directly on the GPU timeline. Only its breakdown depends on clock alignment. Matching host timestamps to 96 NVTX ranges bounded the offset within a 3.76–4.27 µs window in each launch. The estimated share of the gap before CPU completion was 87.0–89.8% originally and 85.2–88.1% with bands.

| Comparison | Paired rounds | Original gap ms | Bands gap ms | Change |
| --- | ---: | ---: | ---: | ---: |
| Bands first | 96 | 1.291 | 1.071 | -17.05% |
| Original first | 96 | 1.179 | 1.058 | -10.28% |
| Both orders | 192 | 1.235 | 1.065 | -13.82% |
| Without stalls | 190 | 1.164 | 1.047 | -10.06% |

The primary result includes both orders in full. The last row excludes two entire paired rounds where either launch had a CPU job longer than 1 ms. Tracing changes the timing. All request rates below come from independent launches without the profiler.

### Down projection by number of CPU experts

Of 5,376 pairs matched by step and layer, 4,756 also had the same sorted counts of rows per CPU expert. Expert identities and weights may differ between launches. Among 1,029 matching jobs with a repeated expert, the down phase finished sooner in 983. The median paired saving was 20.19 µs. The control row includes nonempty jobs with no repeats.

| Distinct CPU experts | Pairs | Original down µs | Bands down µs | Change |
| --- | ---: | ---: | ---: | ---: |
| All with repeats | 1,029 | 157.34 | 135.11 | -14.13% |
| 1 | 134 | 73.48 | 60.08 | -18.23% |
| 2 | 256 | 123.07 | 89.58 | -27.21% |
| 3 | 200 | 137.50 | 121.52 | -11.62% |
| 4 | 201 | 184.72 | 159.93 | -13.42% |
| 5 | 127 | 206.10 | 189.32 | -8.14% |
| 6+ | 111 | 267.96 | 248.18 | -7.38% |
| All unique | 2,353 | 82.51 | 82.87 | +0.44% |

With bands enabled, 1,310 of 5,376 jobs involved a repeated expert. They accounted for 65.94% of the remaining collection gap. Across all route patterns, the 751 jobs with four or five distinct CPU experts contributed 48.63% of the gap. These groups overlap. The breakdown comes from one code prompt.

### Isolated CPU timing

| Workload | Jobs per pass | Original ms | Bands ms | Change | Pairs faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 1,978 | 390.75 | 379.78 | -2.81% | 4 of 4 |
| With repeats | 647 | 182.56 | 170.03 | -6.86% | 4 of 4 |
| Unique only | 1,331 | 208.39 | 209.68 | +0.62% | 0 of 4 |

A separate CPU replay used 1,978 nonempty assignment patterns from a pilot run with seeded synthetic inputs, routes and 128 two-bit experts. It preserves row counts and expert multiplicities. The data and expert identities are synthetic. Eight fresh processes ran three timed passes each. The four pairs used the original scheduler first, bands first, bands first and the original scheduler first, respectively. The table shows the median of the four per-process medians per setting. All 24 passes produced the same output digest across 47,472 forwards.


## Ordinary generation

| Group | Pairs | Orig. t/s | Bands t/s | Change | Orig. s | Bands s | Bands faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ordinary | 64 | 140.81 | 140.97 | +0.11% | 190.67 | 190.43 | 34 |
| Original first | 32 | 142.31 | 140.86 | -1.02% | 94.49 | 95.32 | 15 |
| Bands first | 32 | 139.34 | 141.07 | +1.24% | 96.18 | 95.11 | 19 |
| Original 12 prompts | 24 | 137.72 | 136.31 | -1.02% | 74.92 | 75.46 | 11 |
| Extra 20 prompts | 40 | 142.20 | 143.08 | +0.62% | 115.75 | 114.97 | 23 |

The engine generated every draft and output freely. Each of 32 distinct prompts ran in both orders. Estimated verification rounds went from 11,540 to 11,611. Output per round changed from 1.908 to 1.896 tokens. Mean generation time per round went from 13.55 to 13.45 ms. Each setting generated 22,016 tokens. The share of draft tokens accepted went from 43.70% to 43.45%. In this comparison the rate combines all output tokens and divides by summed generation time. The elapsed columns include prompt processing and streaming. In the request tables the last column counts pairs in which the new scheduler finished sooner.

### Original 12 prompts

| Group | Pairs | Orig. t/s | Bands t/s | Change | Orig. s | Bands s | Bands faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 137.72 | 136.31 | -1.02% | 74.92 | 75.46 | 11 |
| Original first | 12 | 141.02 | 135.84 | -3.67% | 36.86 | 37.80 | 3 |
| Bands first | 12 | 134.57 | 136.79 | +1.64% | 38.06 | 37.66 | 8 |
| 32K code | 4 | 116.19 | 116.72 | +0.46% | 36.22 | 36.14 | 2 |
| Short tasks | 20 | 145.83 | 143.54 | -1.57% | 38.70 | 39.32 | 9 |

Median prefill for four fresh 32K requests per setting went from 5,820 to 5,825 tokens/s (+0.09%). Leaving out each distinct prompt in turn across both orders produced generation changes between -1.47% and -0.73%. This range measures sensitivity to this prompt set.

### Additional 20 prompts

| Group | Pairs | Orig. t/s | Bands t/s | Change | Orig. s | Bands s | Bands faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40 | 142.20 | 143.08 | +0.62% | 115.75 | 114.97 | 23 |
| Coding | 10 | 145.23 | 148.09 | +1.97% | 28.26 | 27.80 | 6 |
| Debugging | 10 | 140.15 | 141.12 | +0.70% | 29.53 | 29.24 | 6 |
| Writing | 10 | 142.59 | 144.31 | +1.20% | 28.78 | 28.38 | 6 |
| Design | 10 | 140.92 | 139.13 | -1.27% | 29.18 | 29.54 | 5 |

Each task category has five prompts. Each run processed the original 12 prompts and then the 20 additional prompts in one server process, with no reused prompt tokens. Estimated verification rounds went from 8,028 to 8,068. Output per round changed from 1.913 to 1.904 tokens. Mean generation time per round went from 13.46 to 13.31 ms.

## Matched replay

| Group | Pairs | Orig. t/s | Bands t/s | Change | Orig. s | Bands s | Bands faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 157.94 | 158.29 | +0.22% | 125.86 | 125.76 | 27 |
| Original first | 22 | 155.08 | 155.76 | +0.43% | 63.83 | 63.61 | 17 |
| Bands first | 22 | 160.90 | 160.90 | +0.00% | 62.03 | 62.15 | 10 |
| 32K code | 4 | 117.43 | 118.34 | +0.77% | 36.06 | 35.98 | 3 |
| Short tasks | 20 | 171.64 | 171.99 | +0.20% | 32.86 | 32.87 | 11 |
| 512-token tasks | 20 | 160.47 | 160.60 | +0.08% | 56.93 | 56.91 | 13 |
| Without filler | 24 | 155.12 | 155.70 | +0.37% | 68.92 | 68.84 | 14 |

Median prefill for four fresh 32K requests per setting went from 5,831 to 5,831 tokens/s (+0.00%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.16% and +0.35%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass with the same recorded proposals, acceptances and outputs in each pair. Each order used a different saved sequence per prompt. Both settings processed 6,619 rounds and 14,336 output tokens. Ten 512-token inputs included filler that can trigger copying from the prompt.

| Proposals | Rounds | Orig. mean | Bands mean | Change | Orig. median | Bands median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.209 | 11.180 | -0.26% | 10.764 | 10.771 |
| 2 | 2,453 | 11.165 | 11.109 | -0.50% | 10.377 | 10.331 |
| 3 | 1,486 | 11.758 | 11.691 | -0.57% | 10.908 | 10.889 |
| 4 | 826 | 12.842 | 12.823 | -0.14% | 11.935 | 11.937 |
| 15 | 79 | 33.400 | 32.764 | -1.90% | 31.877 | 30.974 |

The table gives milliseconds per target step including sampling and bookkeeping. It excludes the first and last step of each request. The 15-proposal row covers prompt copies. The generation rates include all rounds.

For the 6,452 interior rounds with one to four proposals, mean target time went from 11.528 to 11.481 ms (-0.41%). With the original first the change was -0.49%. With bands first it was -0.32%. The new scheduler was faster on 17 of 22 prompts across both orders. The middle 95% of changes after resampling whole prompts was -0.69% to -0.07%. A given round can include a mixture of jobs with and without repeated experts. The 79 interior prompt-copy rounds with 15 proposals exceed the scheduler's row limit.

### Where the time went

| All 6,619 rounds | Original s | Bands s | Change in ms | Change | Middle 95% across prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target and sampling | 80.054 | 79.718 | -336.0 | -0.42% | -0.73% to -0.07% |
| Draft and setup | 10.049 | 10.183 | +134.1 | +1.33% | +0.35% to +2.46% |

Both orders recorded a shorter target phase and a longer drafting phase. Host timers divide the round at the call that verifies the proposed tokens. Draft time includes preparation and replay bookkeeping. The two phases exclude work between rounds. The measurements cannot establish which operation caused the extra drafting time. Server-reported generation time went from 90.77 to 90.57 seconds.

### Four-draft workload

| Order | Pairs | Original t/s | Bands t/s | Change | Original target ms | Bands target ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached repeats | 12 | 118.68 | 118.36 | -0.27% | 11.572 | 11.558 |
| Original first | 6 | 118.68 | 118.68 | +0.00% | 11.588 | 11.569 |
| Bands first | 6 | 118.68 | 118.03 | -0.55% | 11.555 | 11.548 |
| Initial uncached | 2 | 115.20 | 116.60 | +1.22% | 11.829 | 11.767 |

Each launch also ran one 512-token code input once uncached and six more times with 256 cached tokens. Each request used 85 fixed four-draft rounds and generated 144 tokens. The five-row input is eligible whenever a CPU expert repeats. Target time averages rounds 9 through 72. The 108 primary pairs exclude this separate workload.


## Prediction consistency

Each diagnostic launch also evaluated the recorded next token at 3,328 identical prefixes from two 32K requests and ten short tasks. The mixed-width trace covers part of one of those tasks. Across all positions the two schedulers chose the same most likely token 98.14% of the time on average. Restarting with the same setting gave 97.96% for the original and 98.26% for the new scheduler. Mean negative log probability of the recorded token was 0.31956 and 0.32005 nats respectively.

| Drafts | Positions | Across settings | Original repeat | Bands repeat | Original loss | Bands loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 498 | 97.24% | 97.39% | 96.99% | 0.48402 | 0.48731 |
| 2 | 1,050 | 97.31% | 97.14% | 97.52% | 0.44273 | 0.44362 |
| 3 | 794 | 98.11% | 97.73% | 98.36% | 0.28777 | 0.28826 |
| 4 | 804 | 99.38% | 99.13% | 99.50% | 0.15829 | 0.15687 |
| 15 | 182 | 100.00% | 100.00% | 100.00% | 0.01012 | 0.00905 |

The four cross-setting comparisons use the same positions. The larger margin between the top two logits in each comparison had a median of 2.703 overall and 0.164 where predictions differed. Full streamed replies including reasoning matched in 0 of 64 ordinary pairs. Repeating an unchanged setting gave 0 of 32 identical replies with the original and 0 of 32 with the new scheduler. An early token difference can change the rest of a response. These are consistency checks, with no intelligence score inferred.

## Test conditions and variation

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV cache, FP32 recurrent state and one sequence. Both settings used the same rebuilt native extension, tuning data, initial routing counts, 8,512 GPU and 5,824 CPU expert slots, frequency-based placement, ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots, in-kernel handoff, compact scan and direct QKVZ projection. The five-row projection stayed off. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens. Only `EXL3_NOVA_WORKERS` changed within each comparison.

All 108 primary pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. One interrupted replay launch was discarded and rerun in full. The engine reports generation time to 0.01 s. Ordinary rounds are estimated by subtracting accepted drafts from output tokens. The 32K figures track prefill variation.

Resampling distinct prompts with replacement 20,000 times kept both settings and both run orders together. The middle 95% of changes in generation ranged from -0.21% to +0.59% on replay and -1.55% to +1.73% on ordinary requests. Changes in total elapsed time ranged from -0.35% to +0.25% on replay and -1.54% to +1.38% on ordinary requests. Omitting each ordinary prompt in turn gave -0.24% to +0.55% for generation. These intervals reflect prompt mix and omit drift between launches.

Peak sampled memory was 22,654 MiB with the original scheduler and 22,654 MiB with the new scheduler. Temperature peaked at 83°C. Thermal slowdown appeared in 32 of 3,362 samples. A secondary comparison excludes pairs with a thermal flag in or within 250 ms of either request and requires median GPU clocks within 15 MHz. On replay, 32 pairs remained with a rate change of +0.05%. On ordinary generation, 46 pairs remained with a rate change of +0.74%.

## Validation

The [worker test](checks/check_workers.py) passed all 898 bitwise comparisons with wide activations enabled and disabled, overlapping routes, repeated selections, bias, padding and fallback cases. It checks the activation message in fresh processes. The existing [AVX2 test](checks/check_avx2.py) passed 360 forwards. Separate comparisons against the previous build, the new build with the switch off and on, and the traced build agreed for 360 jobs. A native harness using AddressSanitizer and UndefinedBehaviorSanitizer on the CPU scheduling and AVX2 code matched a single-thread reference on 192 jobs. Leak checking was disabled for the persistent pool.

The host and GPU handoff check matched 1,692 jobs per mode. The Nova checks passed, including 216 expert graph replays, 128 ordered graph replays, 2,000 attention-only comparisons and 2,400 QKVZ comparisons. The focused Nova suite had 102 passes. The CPU tests with AVX2 had 75 passes and 9 skips. With Nova prefill enabled and the experimental decode switches unset, the generator and CPU MoE suites had 610 passes and 99 skips. These suites overlap.

A launch with bands enabled retrieved three markers exactly from both 32,768 and 261,888 fresh tokens. The longer prompt measured 4,861 prefill tokens/s in a single functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls, typed arguments and tool result recall passed.
