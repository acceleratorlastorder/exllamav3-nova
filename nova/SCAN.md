# Compact recurrent scan on the RTX 3090

NemoChonk Nano 95B A7B EXL3 2.12 bpw generated **135.54 → 138.60 tokens/s** (+2.25%) on 64 ordinary requests per setting. With identical work on 44 more pairs the change was **+2.56%**. Combining both run orders, verification of interior steps with one to four proposals was faster for 22 of 22 matched prompts.

The switch defaults to off. See [build, enable and rollback](README.md#optional-compact-recurrent-scan). This measures the recurrent scan independently of the earlier [five-row projection and convolution kernel](GDN5.md), which stayed off for both settings.

## What changed

NemoChonk uses three Householder steps per token. Each updates the recurrent state with its own key, value and gates. The model keeps the third output and discards the first two. The original implementation calculates and stores all three, then copies the third into a contiguous tensor for multi-row calls.

The [compact kernel](../exllamav3/exllamav3_ext/nova_gdp_scan.cu) performs all three updates and directly stores the retained output. Each block owns 32 value columns of one head. Four warps normalize the three keys and the final query. Each lane holds 32 elements of the FP32 state in registers. The three state updates and the retained output each reduce four partial sums in the original order. State is read once and written once per pass, including when the input and destination slots differ. CUDA graph replay patches the state, destination slot and speculative base slot.

Preserving the order of the FP32 multiplication and addition mattered in the isolated test. An alternate order changed the state by small amounts and occasionally changed BF16 outputs. The retained version rounds the correction before the fused decay and addition. On SM86 the compiler used 96 registers per thread and reported zero spills. Existing scratch allocations and accepted-prefix replay stay intact.

## Ordinary generation

| Group | Pairs | Orig. t/s | Compact t/s | Change | Orig. s | Compact s | Compact faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ordinary | 64 | 135.54 | 138.60 | +2.25% | 196.64 | 193.17 | 42 |
| Original first | 32 | 135.57 | 137.57 | +1.47% | 98.32 | 97.16 | 18 |
| Compact first | 32 | 135.52 | 139.64 | +3.04% | 98.32 | 96.00 | 24 |
| Original 12 prompts | 24 | 133.74 | 134.57 | +0.63% | 76.33 | 76.06 | 12 |
| Extra 20 prompts | 40 | 136.34 | 140.42 | +2.99% | 120.31 | 117.11 | 30 |

The engine generated every draft and output freely. Each of 32 distinct prompts ran in both orders. Estimated verification rounds went from 11,598 to 11,563. Output per round changed from 1.898 to 1.904 tokens. Mean generation time per round went from 14.01 to 13.74 ms. Each setting generated 22,016 tokens. The share of draft tokens accepted went from 43.41% to 43.91%. In this comparison the rate combines all output tokens and divides by summed generation time. The elapsed columns include prompt processing and streaming. The last column counts pairs in which the compact version finished sooner.

### Original 12 prompts

| Group | Pairs | Orig. t/s | Compact t/s | Change | Orig. s | Compact s | Compact faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 133.74 | 134.57 | +0.63% | 76.33 | 76.06 | 12 |
| Original first | 12 | 135.06 | 134.74 | -0.24% | 37.90 | 37.96 | 4 |
| Compact first | 12 | 132.43 | 134.41 | +1.49% | 38.43 | 38.10 | 8 |
| 32K code | 4 | 114.29 | 117.34 | +2.67% | 36.43 | 36.09 | 3 |
| Short tasks | 20 | 140.93 | 140.78 | -0.11% | 39.90 | 39.96 | 9 |

Median prefill for four fresh 32K requests per setting went from 5,826 to 5,826 tokens/s (+0.00%). Leaving out each distinct prompt in turn across both orders produced generation changes between -0.32% and +1.29%. This range measures sensitivity to this prompt set.

### Additional 20 prompts

| Group | Pairs | Orig. t/s | Compact t/s | Change | Orig. s | Compact s | Compact faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40 | 136.34 | 140.42 | +2.99% | 120.31 | 117.11 | 30 |
| Coding | 10 | 139.69 | 143.71 | +2.88% | 29.35 | 28.61 | 9 |
| Debugging | 10 | 133.66 | 136.65 | +2.24% | 30.78 | 30.22 | 6 |
| Writing | 10 | 135.45 | 142.86 | +5.47% | 30.17 | 28.68 | 8 |
| Design | 10 | 136.70 | 138.68 | +1.44% | 30.01 | 29.60 | 7 |

Each task category has five prompts. Each run processed the original 12 prompts and then the 20 additional prompts in one server process, with no reused prompt tokens. Estimated verification rounds went from 8,106 to 8,003. Output per round changed from 1.895 to 1.919 tokens. Mean generation time per round went from 13.90 to 13.67 ms.

## Matched replay

| Group | Pairs | Orig. t/s | Compact t/s | Change | Orig. s | Compact s | Compact faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 152.28 | 156.18 | +2.56% | 129.14 | 126.94 | 38 |
| Original first | 22 | 149.65 | 153.06 | +2.28% | 65.38 | 64.45 | 16 |
| Compact first | 22 | 155.02 | 159.43 | +2.85% | 63.76 | 62.49 | 22 |
| 32K code | 4 | 114.54 | 116.28 | +1.51% | 36.28 | 36.23 | 2 |
| Short tasks | 20 | 164.58 | 168.87 | +2.61% | 34.16 | 33.42 | 16 |
| 512-token tasks | 20 | 154.78 | 159.14 | +2.82% | 58.70 | 57.29 | 20 |
| Without filler | 24 | 149.51 | 152.91 | +2.27% | 70.44 | 69.65 | 18 |

Median prefill for four fresh 32K requests per setting went from 5,867 to 5,825 tokens/s (-0.71%). Leaving out each distinct prompt in turn across both orders produced generation changes between +2.45% and +2.65%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass with the same recorded proposals, acceptances and outputs in each pair. Each order used a different saved sequence per prompt. Both settings processed 6,619 rounds and 14,336 output tokens. Ten 512-token inputs included filler that can trigger copying from the prompt.

| Proposals | Rounds | Orig. mean | Compact mean | Change | Orig. median | Compact median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.533 | 11.334 | -1.73% | 11.091 | 10.919 |
| 2 | 2,453 | 11.621 | 11.315 | -2.63% | 10.846 | 10.530 |
| 3 | 1,486 | 12.397 | 11.959 | -3.53% | 11.574 | 11.120 |
| 4 | 826 | 13.371 | 12.839 | -3.98% | 12.502 | 11.947 |
| 15 | 79 | 35.081 | 32.880 | -6.27% | 34.157 | 32.309 |

The table gives milliseconds per target step including sampling and bookkeeping. It excludes the first and last step of each request. The 15-proposal row covers prompt copies. The generation rates include all rounds.

For the 6,452 interior rounds with one to four proposals, mean target time went from 12.001 to 11.664 ms (-2.81%). With the original first the change was -2.48%. With the compact version first it was -3.16%. The middle 95% of changes after resampling whole prompts was -3.14% to -2.50%.

### Repeating four-draft steps

| Order | Pairs | Original t/s | Compact t/s | Change | Original target ms | Compact target ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All repeats | 12 | 113.53 | 118.60 | +4.46% | 12.171 | 11.575 |
| Original first | 6 | 113.09 | 118.19 | +4.51% | 12.152 | 11.594 |
| Compact first | 6 | 113.98 | 119.01 | +4.41% | 12.191 | 11.556 |
| Initial uncached | 2 | 112.06 | 116.13 | +3.63% | 12.316 | 11.807 |

Each launch also ran one 512-token code input once uncached and six more times with 256 cached tokens. Each run used 85 fixed four-draft rounds and generated 144 tokens. Target time averages rounds 9 through 72. The 108 primary pairs exclude this separate test.

## GPU traces

| Drafts | Rounds per setting | Original scan µs | Final copy µs | Compact scan µs | GPU time saved | Original ms per round | Compact ms per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 192 | 20.21 | 1.15 | 6.84 | 67.97% | 0.683 | 0.219 |
| 1 | 42 | 13.62 | 1.15 | 5.25 | 64.43% | 0.472 | 0.168 |
| 2 | 80 | 18.67 | 1.15 | 6.46 | 67.42% | 0.634 | 0.207 |
| 3 | 40 | 23.78 | 1.15 | 7.72 | 69.04% | 0.798 | 0.247 |
| 4 | 30 | 28.80 | 1.14 | 8.93 | 70.19% | 0.958 | 0.286 |

Four Nsight Systems captures each covered the same 96 mixed-width interior rounds of one short coding request, with 32 Gated DeltaNet calls per round. That gives 12,288 calls. The table sums the original scan and final copy kernel durations when calculating time saved. The microsecond columns are means per layer. The last two columns sum across the 32 layers, averaged over rounds. With the compact path first, GPU time measured 21.37 → 6.84 µs per layer (-67.98%). With the original first it measured 21.35 → 6.84 µs per layer (-67.95%).

Across these traces the scan and copy used 0.683 → 0.219 ms per round. CPU expert work can overlap GPU execution. The profiler and prediction checks add overhead, so the target timings and generation rates above come from separate runs without profiling.

### Where the remaining GPU time goes

| GPU operation | Original µs | Compact µs | Share after change |
| --- | ---: | ---: | ---: |
| Q, K, V and Z projection | 64.07 | 64.11 | 70.5% |
| Gates, expansion and separate input preparation | 8.04 | 8.05 | 8.9% |
| Recurrent scan and final copy | 21.36 | 6.84 | 7.5% |
| Gated normalization | 1.93 | 1.93 | 2.1% |
| Output projection kernel | 9.98 | 9.97 | 11.0% |
| Total measured work | 105.38 | 90.90 | 100.0% |

These means cover the kernels from the input projection through the split-K output projection in the same 12,288 calls. They exclude scheduling gaps and subsequent work, including expert execution. The input projection includes the convolution for one to three proposals. For four proposals, packing and convolution run separately and count toward preparation.

This part of the recurrent layer used 13.7% less GPU time. The input projection now takes 2.05 ms across 32 layers per round. It is the largest remaining cost in this part of the model.

## Prediction consistency

Each diagnostic launch also evaluated the recorded next token at 3,328 identical prefixes from two 32K requests and ten short tasks. The mixed-width trace covers part of one of those tasks. Across all positions the compact and original paths chose the same most likely token 97.93% of the time on average. Restarting with the same setting gave 98.08% for the original and 98.14% for the compact scan. Mean negative log probability of the recorded token was 0.31940 and 0.31952 nats respectively.

| Drafts | Positions | Across settings | Original repeat | Compact repeat | Original loss | Compact loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 498 | 96.84% | 97.79% | 97.39% | 0.48605 | 0.48782 |
| 2 | 1,050 | 97.05% | 97.05% | 97.24% | 0.44212 | 0.44159 |
| 3 | 794 | 97.95% | 97.86% | 97.98% | 0.28853 | 0.28792 |
| 4 | 804 | 99.25% | 99.38% | 99.50% | 0.15627 | 0.15732 |
| 15 | 182 | 100.00% | 100.00% | 100.00% | 0.01066 | 0.00920 |

The four cross-setting comparisons use the same positions. The larger margin between the top two logits in each comparison had a median of 2.719 overall and 0.141 where predictions differed. Full streamed replies including reasoning matched in 2 of 64 ordinary pairs. Repeating an unchanged setting gave 0 of 32 identical replies with the original and 0 of 32 with the compact scan. An early token difference can change the rest of a response. These are consistency checks, with no intelligence score inferred.

## Test conditions and variation

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV cache, FP32 recurrent state and one sequence. Both settings used the same rebuilt native extension, tuning data, initial routing counts, 8,512 GPU and 5,824 CPU expert slots, frequency-based placement, ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots and in-kernel handoff. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens. Only `EXL3_NOVA_SCAN` changed within each comparison.

All 108 primary pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. The engine reports generation time to 0.01 s. Ordinary rounds are estimated by subtracting accepted drafts from output tokens. The 32K figures track prefill variation.

Resampling distinct prompts with replacement 20,000 times kept both settings and both run orders together. The middle 95% of changes in generation ranged from +2.13% to +3.05% on replay and +0.45% to +4.18% on ordinary requests. Changes in total elapsed time ranged from -2.52% to -1.08% on replay and -3.43% to -0.25% on ordinary requests. Omitting each ordinary prompt in turn gave +1.69% to +2.51% for generation. These intervals reflect prompt mix and omit drift between launches.

Peak sampled memory was 22,656 MiB with the original scan and 22,654 MiB with the compact scan. Temperature peaked at 83°C. Thermal slowdown appeared in 38 of 3,428 samples. A secondary comparison excludes pairs with a thermal flag in or within 250 ms of either request and requires median GPU clocks within 15 MHz. On replay, 24 pairs remained with a rate change of +2.44%. On ordinary generation, 53 pairs remained with a rate change of +2.07%.

## Validation

The [graph check](checks/check_scan.py) ran with both switches off, with the compact scan alone and with the five-row projection kernel also enabled. Each configuration passed 224 bitwise comparisons of the retained BF16 output and every state slot against the original scan. The cases cover 1–16 rows, in-place and speculative updates, changing input and state addresses, switching slots, a changed state stride, FP16 fallback, graph replay and storage guards. Compute Sanitizer reported no memory, synchronization or shared-memory race errors on the compact kernel.

The independent Nova checks passed, including 216 expert graph replays, 128 ordered graph replays and 2,000 attention-only comparisons. The focused Nova suite had 102 passes. The recurrent, rewind, convolution and sliced matrix multiplication tests had 829 passes. With Nova prefill enabled and the experimental decode switches unset, the generator and CPU MoE suites had 610 passes and 99 skips.

Three rewind cases initially failed on the exception text with both the previous native build and this build. Upstream commit `14cd1207` for SoloSpec allows discarding the entire speculative pass. Rewinding four tokens with three recorded draft tokens is valid if the convolution ring has room. The [updated test](../tests/kernels/recurrent/test_recurrent_rewind_batched.py) checks insufficient ring capacity and excessive history separately. It also checks that a valid full discard restores the selected convolution window and leaves every recurrent slot unchanged. All 84 rewind tests passed on the previous build. Rewind behavior is unchanged.

The compact launch retrieved all three markers exactly from 32,768 and 261,888 fresh tokens. The longer prompt measured 4,852 prefill tokens/s in one functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls, typed arguments and tool result recall passed.
