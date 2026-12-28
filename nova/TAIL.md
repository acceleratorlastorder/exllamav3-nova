# Calibrating GPU placement for bursts of CPU expert work

[Setup and rollback](README.md#optional-calibration-for-bursts-of-cpu-work) · [Frequency placement](HANDOFF.md) · [CPU and GPU signaling](SIGNAL.md)

**Matched generation changed by -0.24% compared with frequency placement.** Total time across 44 matched pairs changed from 129.49 to 129.77 seconds. The profiled gap before CPU result collection changed by -1.3% on the four-proposal workload. Frequency placement remains the simpler choice. In ordinary generation the change was +0.42%, while calibration fell behind by 2.61% on the extra 20 prompts. The latter set ran in only one order. Calibration stays off by default.

## How calibration works

Each verification job routes 10 experts per token. In a trace with five rows, six distinct CPU experts took about 446 µs on average while the overlapping GPU work took about 264 µs. A CPU expert chosen by several rows can reuse its weights. Two layouts with similar overall expert hit rates can therefore leave very different amounts of work unfinished when the GPU catches up.

* With `EXL3_NOVA_BALANCE=1`, Nova scores blocks of eight experts by the share of historical selections they cover. This is the frequency control.
* With `EXL3_NOVA_BALANCE=tail`, the first eligible load without calibration uses frequency placement. It records logical expert ranks before slot remapping for up to 2,048 verification jobs per layer. Each job covers two to five rows. The in-memory sample is bounded and separate from the generated text.
* For every possible eight-slot boundary, Nova estimates how many selections would fall on the CPU. A job with U distinct offloaded experts and N total offloaded selections has a cost of `max(0, 2U + N − 10)`. This gives three units to a first selection and one to a repeat, with ten units allowed for work hidden by GPU execution. These are heuristics for this machine. The model omits later expert swaps, memory contention and the extra weight read that can occur at five repeats.
* The normal expert stats save writes one aggregate cost curve per layer after 512 or more complete jobs per layer. The next load adds a penalty of 0.25 per expected CPU selection in a 50-selection job using the latest routing counts. A dynamic program finds the lowest estimated total over all allowed combinations. Each allocation stays within 128 slots of the starting split. Ties prefer smaller squared deviations from the uniform split.
* All three layouts use 8,512 GPU slots and 5,824 CPU slots. Calibration moved 440 slots relative to frequency placement. It changes which experts run on the GPU and which run on the CPU. The CPU and GPU arithmetic can produce different rounding.

## Timing and prediction diagnostics

| Placement | Slots per layer | Gap A ms | Gap B ms | Median µs | P95 µs | Long gaps | Mean loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 304 | 1.311 | 1.171 | 4.45 | 291.50 | 484 / 3,584 | 0.31908 |
| Frequency | 200–432 | 0.660 | 0.519 | 4.45 | 127.76 | 235 / 3,584 | 0.32008 |
| Calibrated | 232–408 | 0.586 | 0.577 | 4.45 | 131.31 | 243 / 3,584 | 0.31911 |
| Alternate calibration | 216–384 | 0.672 | — | 4.48 | 161.56 | 141 / 1,792 | 0.31727 |

Each profiler capture held the same 64 rounds of four proposals fixed. Gaps A and B are mean totals per round over the 28 layers. A single gap runs from the preceding shared GPU projection ending to the CPU collection kernel starting. It includes stream scheduling. Median, P95 and counts of gaps at least 100 µs use individual jobs. The CPU worker had private timing instrumentation during these diagnostics only.

The first comparison favored calibration by 75 µs per round. The reverse order favored frequency placement by 59 µs. This reversal makes the small pooled difference unreliable. The frequency layout averaged 0.589 ms per round and the calibrated layout averaged 0.582 ms. Gaps of at least 100 µs represented 6.8% of calibrated jobs and 64.4% of their total gap time.

Two calibration runs used the same 20 synthetic prompts outside the score sets. Both reached the 2,048-job cap. The alternate experiment ranked experts using three quarters of its sample and scored the remaining quarter, rotating through all four. We chose the simpler recorded ranks after the first diagnostics. Replies could vary across calibrations. The diagnostic code prompt had a different hash from each scored prompt. Its trace was used to choose a policy, so the first capture is exploratory. The second set of captures ran in reverse order. The alternate policy was excluded from the throughput comparison.

### Where the time went

| Layout | Collection gaps | All kernels | Other time | Total span | Expert projections | MGEMM | Split-K GEMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 1.241 | 9.217 | 0.643 | 11.102 | 2.340 | 1.855 | 1.690 |
| Frequency | 0.589 | 9.228 | 0.628 | 10.445 | 2.360 | 1.856 | 1.686 |
| Calibrated | 0.582 | 9.262 | 0.750 | 10.593 | 2.368 | 1.857 | 1.689 |
| Alternate, one run | 0.672 | 9.281 | 0.500 | 10.452 | 2.365 | 1.858 | 1.697 |

All values are mean milliseconds per round from the first issue kernel starting through the last collection kernel finishing. All captures had 887 kernels in this window on a single GPU stream. Collection gaps, all kernel durations and other time sum to the span. Other time includes scheduling, memory operations and small overlaps in profiler timestamps. The three rightmost columns are parts of kernel time. This window excludes drafting and the start and end of the target pass.

Compared with frequency placement, calibrated collection gaps changed by -8 µs per round, kernel time by +34 µs and other time by +122 µs. The combined window changed by +148 µs. Clock differences and profiler overhead can influence these small differences. The unprofiled runs below are the throughput comparison.

### GPU time between CPU jobs

In the frequency traces the 27 intervals between collecting a result and submitting the next job took 2.447 ms per round. The calibrated plan took 2.471 ms. These intervals are part of the span above. No expert computation is pending during them. The following measurements use frequency placement.

| Work in the 27 intervals | Time per round |
| --- | ---: |
| Seven intervening Gated DeltaNet blocks, from input projection through the following residual and normalization | 0.922 ms |
| Input matrix multiplications within those seven blocks | 0.425 ms |
| Recurrent kernels within those seven blocks | 0.200 ms |
| Router input conversion, matrix multiply, split reduction and top-k selection | 0.592 ms |
| Two latent projection kernels per interval | 0.439 ms |

The next useful kernel comparison would target the input projection in the seven intervening blocks. In the five-row trace it dispatched `exl3_mgemm_kernel` followed by separate packing and convolution. The combined CUDA projection and convolution path in `gated_delta_net.cpp` and its launcher in `exl3_gemv_fp32.cu` limit the operation to four rows. The five-row case occurred in 826 of 6,452 interior rounds with one to four draft tokens. The input projection timing is the total budget for that operation in this part of the trace. Only a fraction could be saved, and the unprofiled replay still has to improve.

### Prediction checks

In separate calls after the trace, each launch also evaluated 3,328 identical token prefixes on two 32K inputs and ten short tasks. The ten short prompts also appear in the speed suite. Mean loss is the negative log probability of the recorded next token in natural units. The two frequency runs agreed on their top token 97.84% of the time and the calibrated repeats agreed 97.39%. Agreement between both layouts averaged 97.75%. To see how close the competing tokens were, we measured the difference between the two largest logits for each prediction. Taking the larger gap from the two layouts, the median was 2.734 across all positions and 0.172 where the leaders differed. The four pairings of two runs per layout use the same 3,328 positions. A single early difference can change the rest of a response. These checks do not establish an intelligence score.

## Fixed drafts and outputs

| Group | Pairs | Freq. t/s | Cal. t/s | Change | Freq. s | Cal. s | Cal. faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 151.91 | 151.54 | -0.24% | 129.49 | 129.77 | 20 |
| Frequency first | 22 | 148.90 | 148.41 | -0.33% | 65.78 | 65.95 | 9 |
| Calibrated first | 22 | 155.05 | 154.82 | -0.15% | 63.71 | 63.82 | 11 |
| 32K code | 4 | 113.61 | 113.86 | +0.22% | 36.55 | 36.56 | 3 |
| Short tasks | 20 | 164.47 | 164.00 | -0.29% | 34.18 | 34.20 | 10 |
| 512-token tasks | 20 | 154.47 | 153.94 | -0.34% | 58.77 | 59.02 | 7 |
| Without filler | 24 | 149.07 | 148.87 | -0.14% | 70.72 | 70.75 | 13 |

Median prefill for four fresh 32K requests per setting went from 5,820 to 5,815 tokens/s (-0.09%). Leaving out each distinct prompt in turn across both orders produced generation changes between -0.38% and -0.17%. This range measures sensitivity to this prompt set.

The two launches per setting ran 22 matched prompts each. The draft and target models computed every pass. Both settings used exactly the same recorded proposals, accepted drafts and output tokens over 6,619 rounds and 14,336 output tokens. The two passes used different saved sequences for each prompt. Ten prompts with 512 input tokens contained filler that can trigger prompt copying.

| Proposals | Rounds | Freq. mean | Cal. mean | Change | Freq. median | Cal. median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.603 | 11.597 | -0.05% | 11.176 | 11.189 |
| 2 | 2,453 | 11.673 | 11.649 | -0.21% | 10.888 | 10.914 |
| 3 | 1,486 | 12.446 | 12.458 | +0.10% | 11.618 | 11.708 |
| 4 | 826 | 13.426 | 13.494 | +0.51% | 12.557 | 12.667 |
| 15 | 79 | 34.648 | 35.229 | +1.68% | 33.238 | 33.679 |

Times are milliseconds per target step including sampling and bookkeeping. These rows exclude the first and last round of each request. For the 6,452 interior rounds with one to four proposals, mean target time went from 12.057 to 12.058 ms (+0.01%). The full rates include every round.

## Ordinary generation

| Group | Pairs | Freq. t/s | Cal. t/s | Change | Freq. s | Cal. s | Cal. faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 133.25 | 133.82 | +0.42% | 76.52 | 76.22 | 16 |
| Frequency first | 12 | 133.87 | 135.23 | +1.02% | 38.10 | 37.82 | 9 |
| Calibrated first | 12 | 132.64 | 132.43 | -0.16% | 38.41 | 38.40 | 7 |
| 32K code | 4 | 117.43 | 114.54 | -2.46% | 36.07 | 36.42 | 2 |
| Short tasks | 20 | 138.87 | 140.93 | +1.49% | 40.45 | 39.80 | 14 |

Median prefill for four fresh 32K requests per setting went from 5,826 to 5,820 tokens/s (-0.09%). Leaving out each distinct prompt in turn across both orders produced generation changes between -0.69% and +0.89%. This range measures sensitivity to this prompt set.

The engine chose proposals and outputs independently with no replay instrumentation. Estimated verification rounds went from 3,470 to 3,487. Mean time per round went from 14.39 to 14.26 ms. Full streamed replies including reasoning matched in 0 of 24 cross-layout pairs. Across restarts at the same setting, 0 of 12 replies matched for frequency placement and 0 of 12 for calibration.

## Additional prompts

| Group | Pairs | Freq. t/s | Cal. t/s | Change | Freq. s | Cal. s | Cal. faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 20 | 138.93 | 135.31 | -2.61% | 59.09 | 60.58 | 5 |
| Coding | 5 | 142.86 | 139.74 | -2.18% | 14.34 | 14.62 | 2 |
| Debugging | 5 | 136.17 | 129.73 | -4.73% | 15.14 | 15.88 | 0 |
| Writing | 5 | 137.83 | 136.36 | -1.06% | 14.86 | 15.02 | 2 |
| Design | 5 | 139.03 | 135.78 | -2.33% | 14.75 | 15.06 | 1 |

Twenty extra requests ran after the second ordinary pass with calibrated placement first. Each prompt allowed up to 384 output tokens. Estimated verification rounds went from 3,961 to 4,050. Mean time per round went from 13.96 to 14.01 ms. Five examples per category and a single order limit interpretation.

## Historical reference

| Group | Uniform t/s, earlier run | Frequency t/s | Calibrated t/s |
| --- | ---: | ---: | ---: |
| Matched | 148.39 | 151.91 | 151.54 |
| Ordinary | 131.70 | 133.25 | 133.82 |
| Additional | 136.19 | 138.93 | 135.31 |

Uniform timing is the previously measured handoff-enabled setting from [the preceding comparison](SIGNAL.md). The recorded sequences for the matched work, prompt hashes, model, tuning data, starting counts and native libraries were checked against that run. Different run windows confound direct comparisons with the uniform timing. All percentage changes above compare the two fresh layouts.

## Conditions and uncertainty

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, NemoChonk Nano 95B A7B EXL3 2.12 bpw, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV, FP32 recurrent state, one sequence and eight CPU job slots. Both layouts enabled Nova prefill, verification graphs, AVX2 split-K and the in-kernel handoff. Both used the native extension from `7f86ee9f`. Dynamic MTP used up to four proposals, confidence 0.35 and 15-token prompt copies. Ranked slot exchanges between requests stayed active.

All scored requests used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. Only the placement policy and its calibration file differed. Timed launches started from identical frequency counts. The calibration and startup costs are excluded. Median time to readiness across four launches was 24.7 s for frequency placement and 24.6 s for calibration. The separate calibration workload took 51.08 s of client time to generate 5,120 output tokens over 20 requests. These requests included normal generation work. The aggregate file contained 12,487 bytes. Rates divide total output tokens by summed generation seconds. Elapsed seconds include prefill and streaming. The last column counts pairs in which the calibrated request finished sooner.

Resampling distinct prompts with replacement 20,000 times kept both settings and run orders together. The middle 95% of changes in generation rate ranged from -0.66% to +0.18% for matched work, -1.84% to +3.68% for ordinary generation and -4.75% to -0.39% for the additional prompts. The range for elapsed time on matched work was -0.15% to +0.62%. These intervals reflect the sampled prompt mix and omit launch-to-launch drift.

The GPU reached 83°C. Peak sampled VRAM was 22,656 MiB for frequency placement and 22,556 MiB for calibration. Equal expert counts do not fix total memory used by the allocator and workspaces. Thermal flags appeared in 38 of 2,840 samples. Removing pairs with a flag within 250 ms of either request produced the following secondary results. Filtering also changes the prompt mix.

* **Matched**  Across 41 remaining pairs, generation changed from 153.48 to 153.07 tokens/s (-0.27%).
* **Ordinary**  Across 22 remaining pairs, generation changed from 133.51 to 135.01 tokens/s (+1.12%).
* **Additional**  Across 13 remaining pairs, generation changed from 138.40 to 136.50 tokens/s (-1.37%).

## Per-layer diagnostics

| Layer | Freq. GPU | Cal. GPU | Freq. gap µs | Cal. gap µs | Freq. CPU µs | Cal. CPU µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 408 | 384 | 15.9 | 16.6 | 154.9 | 194.3 |
| 4 | 432 | 376 | 13.0 | 73.8 | 129.7 | 287.4 |
| 5 | 416 | 384 | 22.5 | 39.7 | 167.1 | 220.1 |
| 7 | 360 | 344 | 13.6 | 17.8 | 89.6 | 118.7 |
| 8 | 432 | 408 | 6.3 | 11.6 | 84.6 | 143.9 |
| 9 | 368 | 312 | 7.0 | 19.6 | 90.6 | 156.5 |
| 10 | 288 | 312 | 55.6 | 30.5 | 229.2 | 169.6 |
| 12 | 288 | 328 | 15.1 | 9.9 | 114.9 | 84.9 |
| 13 | 352 | 344 | 29.3 | 31.7 | 163.3 | 169.8 |
| 14 | 272 | 336 | 67.3 | 11.7 | 253.0 | 154.0 |
| 15 | 280 | 320 | 6.9 | 4.5 | 99.9 | 40.1 |
| 17 | 256 | 328 | 5.6 | 4.6 | 53.2 | 25.6 |
| 18 | 272 | 272 | 8.1 | 7.6 | 58.7 | 60.5 |
| 19 | 272 | 320 | 11.4 | 4.7 | 111.6 | 59.6 |
| 20 | 280 | 256 | 7.2 | 6.0 | 80.1 | 105.8 |
| 22 | 200 | 232 | 16.4 | 5.9 | 125.0 | 69.3 |
| 23 | 288 | 280 | 17.1 | 12.8 | 137.5 | 136.6 |
| 24 | 240 | 296 | 7.7 | 4.8 | 71.6 | 36.0 |
| 25 | 312 | 264 | 4.6 | 5.1 | 48.8 | 102.8 |
| 27 | 280 | 264 | 5.1 | 9.2 | 71.6 | 94.1 |
| 28 | 296 | 256 | 10.6 | 14.1 | 85.3 | 116.5 |
| 29 | 216 | 240 | 44.1 | 26.1 | 137.6 | 112.6 |
| 30 | 264 | 296 | 39.9 | 20.9 | 142.5 | 94.5 |
| 32 | 256 | 264 | 69.8 | 55.3 | 179.0 | 162.2 |
| 33 | 280 | 264 | 21.6 | 29.5 | 152.4 | 164.1 |
| 34 | 288 | 272 | 23.0 | 32.0 | 138.2 | 177.4 |
| 36 | 272 | 248 | 8.0 | 19.8 | 82.3 | 124.3 |
| 37 | 344 | 312 | 36.9 | 55.6 | 213.2 | 251.1 |

The gap and CPU columns are mean microseconds per job. CPU time runs from the worker seeing the ready signal through publication of the result. These intervals can overlap.

## Tests

The focused suite passed 102 tests, including exact budget and exhaustive small allocation comparisons, rank capture before remapping, duplicate routes, incomplete calibrations and failed writes. With Nova prefill enabled and the balance, verification, AVX2, long-run and handoff switches unset, the generator and CPU MoE suites had 610 passes and 99 skips. The independent Nova checks, 360 CPU forward comparisons and 1,692 handoff jobs per setting passed. Compute Sanitizer returned no errors on the handoff checks.

The calibrated model retrieved all three markers from both 32,768 and 261,888 fresh tokens. Long prefill reached 4,876 tokens/s in one functional run. Vision, streamed tools, typed arguments, tool result recall and reuse of 8,192 cached tokens passed. A separate restart using the actual updated frequency counts from the calibration session also passed the short functional and tool checks.
