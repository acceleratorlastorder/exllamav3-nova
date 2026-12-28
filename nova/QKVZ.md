# Direct QKVZ projection on the RTX 3090

NemoChonk Nano 95B A7B EXL3 2.12 bpw generated **138.11 → 138.84 tokens/s** (+0.53%) on 64 ordinary requests per setting. With identical drafts, accepted tokens and outputs on another 44 pairs the change was **+0.99%**. Combining both orders, the target model processed eligible steps faster on 21 of 22 matched prompts.

The ordinary results depended on which version ran first and which prompts were included. The direct version finished sooner in 32 of 64 pairs. Estimated time per round fell by 0.87%, while the model needed 40 more rounds. The matched replay shows a repeatable saving for identical work. The ordinary runs leave the size and direction of the benefit in everyday use uncertain.

The kernel defaults to off. See [build, activation and rollback](README.md#optional-direct-qkvz-projection). Both sides used the [compact recurrent scan](SCAN.md). The separate [five-row projection](GDN5.md) stayed off. To isolate this change, all comparisons ran against the same rebuilt extension.

## What changed

The input projection calculates Q, K, V and Z for each Gated DeltaProduct layer. With one to three draft tokens plus the current token, the existing six-bit kernel projects and convolves Q, K and V into an intermediate tensor. A second kernel rearranges it for the three Householder updates. Z feeds gated normalization separately.

The [SM86 kernel](../exllamav3/exllamav3_ext/quant/nova_qkvz.cuh) specializes 2, 3 and 4 rows. A block handles 128 output channels in one K partition. The 2- and 3-row kernels put the partitions for a tile next to one another in the grid. The 4-row kernel traverses the output columns first. Each uses the native six-bit decoder with four iterations of the inner loop unrolled. All three retain the existing FP32 arithmetic and sum completed partitions in ascending order.

The last block for a tile applies the output Hadamard transform. The [shared filter](../exllamav3/exllamav3_ext/quant/nova_gdp_filter.cuh) writes the convolution history and sends Q, K and V directly to the existing scan layout. Z keeps its own output. This saves one expansion launch per layer, or 32 launches per eligible verification round. The original scratch allocations and the gate operation stay in place. The graph patches the input, convolution state and slot pointers on replay.

The dispatcher checks the shape, slice table, adapter state, device and native partition choice. The RTX 3090 used 3, 2 and 5 partitions respectively. The compiled kernels used 56, 64 and 72 registers per thread with zero spills. In this SM86 build the generated instructions matched the previous build for all 108 existing kernels in the FP32 GEMV file and the separate five-row kernel.

## Ordinary generation

| Group | Pairs | Orig. t/s | Direct t/s | Change | Orig. s | Direct s | Direct faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ordinary | 64 | 138.11 | 138.84 | +0.53% | 193.74 | 192.92 | 32 |
| Original first | 32 | 139.25 | 138.92 | -0.24% | 96.13 | 96.38 | 14 |
| Direct first | 32 | 136.98 | 138.76 | +1.30% | 97.61 | 96.54 | 18 |
| Original 12 prompts | 24 | 135.42 | 138.23 | +2.08% | 75.66 | 74.68 | 13 |
| Extra 20 prompts | 40 | 139.31 | 139.11 | -0.14% | 118.08 | 118.24 | 19 |

The engine generated every draft and output freely. Each of 32 distinct prompts ran in both orders. Estimated verification rounds went from 11,551 to 11,591. Output per round changed from 1.906 to 1.899 tokens. Mean generation time per round went from 13.80 to 13.68 ms. Each setting generated 22,016 tokens. The share of draft tokens accepted went from 43.52% to 43.34%. In this comparison the rate combines all output tokens and divides by summed generation time. The elapsed columns include prompt processing and streaming. The last column counts pairs in which the direct version finished sooner.

### Original 12 prompts

| Group | Pairs | Orig. t/s | Direct t/s | Change | Orig. s | Direct s | Direct faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 135.42 | 138.23 | +2.08% | 75.66 | 74.68 | 13 |
| Original first | 12 | 136.17 | 137.52 | +0.99% | 37.71 | 37.46 | 5 |
| Direct first | 12 | 134.68 | 138.96 | +3.17% | 37.95 | 37.22 | 8 |
| 32K code | 4 | 116.01 | 119.44 | +2.95% | 36.22 | 35.85 | 3 |
| Short tasks | 20 | 142.58 | 145.08 | +1.76% | 39.44 | 38.83 | 10 |

Median prefill for four fresh 32K requests per setting went from 5,825 to 5,825 tokens/s (+0.00%). Leaving out each distinct prompt in turn across both orders produced generation changes between +1.35% and +3.01%. This range measures sensitivity to this prompt set.

### Additional 20 prompts

| Group | Pairs | Orig. t/s | Direct t/s | Change | Orig. s | Direct s | Direct faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 40 | 139.31 | 139.11 | -0.14% | 118.08 | 118.24 | 19 |
| Coding | 10 | 140.81 | 141.38 | +0.41% | 29.20 | 29.01 | 5 |
| Debugging | 10 | 136.22 | 135.69 | -0.39% | 30.29 | 30.43 | 5 |
| Writing | 10 | 142.06 | 140.20 | -1.31% | 28.80 | 29.27 | 4 |
| Design | 10 | 138.28 | 139.28 | +0.73% | 29.80 | 29.54 | 5 |

Each task category has five prompts. Each run processed the original 12 prompts and then the 20 additional prompts in one server process, with no reused prompt tokens. Estimated verification rounds went from 8,022 to 8,093. Output per round changed from 1.915 to 1.898 tokens. Mean generation time per round went from 13.74 to 13.64 ms.

## Matched replay

| Group | Pairs | Orig. t/s | Direct t/s | Change | Orig. s | Direct s | Direct faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 156.01 | 157.56 | +0.99% | 126.91 | 126.11 | 33 |
| Original first | 22 | 153.16 | 155.25 | +1.36% | 64.30 | 63.75 | 18 |
| Direct first | 22 | 158.97 | 159.93 | +0.60% | 62.61 | 62.37 | 15 |
| 32K code | 4 | 116.28 | 117.25 | +0.84% | 36.06 | 36.06 | 3 |
| Short tasks | 20 | 169.54 | 170.61 | +0.63% | 33.24 | 33.10 | 12 |
| 512-token tasks | 20 | 158.42 | 160.40 | +1.25% | 57.61 | 56.95 | 18 |
| Without filler | 24 | 153.33 | 154.40 | +0.70% | 69.30 | 69.16 | 15 |

Median prefill for four fresh 32K requests per setting went from 5,872 to 5,841 tokens/s (-0.54%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.91% and +1.09%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass with the same recorded proposals, acceptances and outputs in each pair. Each order used a different saved sequence per prompt. Both settings processed 6,619 rounds and 14,336 output tokens. Ten 512-token inputs included filler that can trigger copying from the prompt.

| Proposals | Rounds | Orig. mean | Direct mean | Change | Orig. median | Direct median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.327 | 11.210 | -1.04% | 10.869 | 10.761 |
| 2 | 2,453 | 11.306 | 11.169 | -1.21% | 10.495 | 10.380 |
| 3 | 1,486 | 11.956 | 11.747 | -1.75% | 11.098 | 10.906 |
| 4 | 826 | 12.856 | 12.853 | -0.02% | 11.921 | 11.926 |
| 15 | 79 | 33.136 | 32.693 | -1.34% | 31.522 | 30.905 |

The table gives milliseconds per target step including sampling and bookkeeping. It excludes the first and last step of each request. The 15-proposal row covers prompt copies. The generation rates include all rounds.

For the 5,626 eligible interior rounds with one to three proposals, mean target time went from 11.484 to 11.334 ms (-1.31%). With the original first the change was -1.21%. With the direct version first it was -1.42%. The middle 95% of changes after resampling whole prompts was -1.60% to -1.04%.

### Control with four drafts

| Order | Pairs | Original t/s | Direct t/s | Change | Original target ms | Direct target ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All repeats | 12 | 118.76 | 118.52 | -0.21% | 11.550 | 11.568 |
| Original first | 6 | 119.17 | 118.52 | -0.55% | 11.526 | 11.596 |
| Direct first | 6 | 118.36 | 118.52 | +0.14% | 11.575 | 11.541 |
| Initial uncached | 2 | 117.55 | 114.74 | -2.39% | 11.702 | 11.778 |

The direct kernel never runs on five rows, so four-draft measurements show run-to-run variation. Each launch also ran one 512-token code input once uncached and six more times with 256 cached tokens. Each run used 85 fixed four-draft rounds and generated 144 tokens. Target time averages rounds 9 through 72. The 108 primary pairs exclude this separate test.

## GPU traces

| Drafts | Rounds per setting | Prior projection µs | Prior extra µs | New projection µs | New extra µs | Total change | Prior ms per round | New ms per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–3 | 162 | 64.65 | 2.23 | 61.21 | 0.00 | -8.48% | 2.140 | 1.959 |
| 1 | 42 | 61.18 | 2.23 | 58.41 | 0.00 | -7.88% | 2.029 | 1.869 |
| 2 | 80 | 63.20 | 2.22 | 60.43 | 0.00 | -7.62% | 2.093 | 1.934 |
| 3 | 40 | 71.20 | 2.24 | 65.69 | 0.00 | -10.56% | 2.350 | 2.102 |
| 4 | 30 | 60.45 | 14.81 | 60.48 | 14.81 | +0.03% | 2.408 | 2.409 |
| All | 192 | 63.99 | 4.19 | 61.09 | 2.31 | -7.01% | 2.182 | 2.029 |

Four Nsight Systems captures repeated the same 96 interior rounds of a short coding request, 32 layers each. Of 12,288 layer calls, 10,368 covered one to three draft tokens. Extra time covers packing, convolution and expansion kernels when launched separately. The input projection includes convolution for one to three drafts. The four-draft control used the same longer sequence of kernels on both sides.

The microsecond columns give mean GPU work per layer. The final columns sum projection and extra operations across all 32 layers, averaged over rounds. For eligible shapes, the direct path ran first in one pair of captures (66.85 → 61.24 µs per layer (-8.39%)) and second in the other (66.91 → 61.17 µs per layer (-8.57%)).

Across all draft counts, projection and expansion took 2.182 → 2.029 ms per round. Including the independent gate, recurrent scan, normalization and output projection, the measured kernels took 2.902 → 2.736 ms per round. These sums exclude scheduling gaps and CPU expert work. All generation and target timings above came from separate runs without the profiler.

### GPU work while CPU expert jobs are outstanding

In all 384 traced rounds, 20 of the 32 recurrent layers ran between submission and collection of a CPU expert job. For the eligible draft counts, the projection and its extra operations in those 20 layers took 1.338 → 1.224 ms per round. In the other 12 layers they took 0.802 → 0.734 ms. These measurements show where the GPU worked in the request timeline. They do not measure how long the CPU spent computing.

With direct projection enabled, GPU kernels for routed experts took 2.052 ms per round across 28 expert layers. Shared experts took 0.788 ms, including 0.369 ms for the up projection and 0.385 ms for the down projection. The GPU gaps immediately before collecting CPU results summed to 1.375 ms per round. The gaps include scheduling delays. The CPU and GPU work overlap, so reducing GPU time here could expose additional waiting for CPU results.

Between CPU jobs there are 27 routing stages per round. Input conversion, the router matrix multiplication, its reduction and top-k selection together took 0.579 ms per round with direct projection enabled. The selection kernel accounted for 0.136 ms of this. These measurements include all four draft counts.

## Prediction consistency

Each diagnostic launch also evaluated the recorded next token at 3,328 identical prefixes from two 32K requests and ten short tasks. The mixed-width trace covers part of one of those tasks. Across all positions the direct and original paths chose the same most likely token 98.14% of the time on average. Restarting with the same setting gave 98.05% for the original and 97.99% for the direct projection. Mean negative log probability of the recorded token was 0.31879 and 0.31816 nats respectively.

| Drafts | Positions | Across settings | Original repeat | Direct repeat | Original loss | Direct loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 498 | 97.34% | 96.99% | 96.99% | 0.48101 | 0.48216 |
| 2 | 1,050 | 97.38% | 97.14% | 97.43% | 0.44351 | 0.44142 |
| 3 | 794 | 98.14% | 98.36% | 97.73% | 0.28744 | 0.28679 |
| 4 | 804 | 99.19% | 99.13% | 99.13% | 0.15671 | 0.15666 |
| 15 | 182 | 100.00% | 100.00% | 100.00% | 0.00824 | 0.00855 |

The four cross-setting comparisons use the same positions. The larger margin between the top two logits in each comparison had a median of 2.711 overall and 0.160 where predictions differed. Full streamed replies including reasoning matched in 0 of 64 ordinary pairs. Repeating an unchanged setting gave 0 of 32 identical replies with the original and 0 of 32 with the direct projection. An early token difference can change the rest of a response. These are consistency checks, with no intelligence score inferred.

## Test conditions and variation

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV cache, FP32 recurrent state and one sequence. Both settings used the same rebuilt native extension, tuning data, initial routing counts, 8,512 GPU and 5,824 CPU expert slots, frequency-based placement, ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots and in-kernel handoff. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens. Only `EXL3_NOVA_QKVZ` changed within each comparison.

All 108 primary pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. The engine reports generation time to 0.01 s. Ordinary rounds are estimated by subtracting accepted drafts from output tokens. The 32K figures track prefill variation.

Resampling distinct prompts with replacement 20,000 times kept both settings and both run orders together. The middle 95% of changes in generation ranged from +0.53% to +1.41% on replay and -1.05% to +2.19% on ordinary requests. Changes in total elapsed time ranged from -1.12% to -0.21% on replay and -1.81% to +0.99% on ordinary requests. Omitting each ordinary prompt in turn gave +0.20% to +0.79% for generation. These intervals reflect prompt mix and omit drift between launches.

Peak sampled memory was 22,654 MiB with the previous projection and 22,654 MiB with the direct projection. Temperature peaked at 82°C. Thermal slowdown appeared in 41 of 3,397 samples. A secondary comparison excludes pairs with a thermal flag in or within 250 ms of either request and requires median GPU clocks within 15 MHz. On replay, 27 pairs remained with a rate change of +0.92%. On ordinary generation, 33 pairs remained with a rate change of +0.29%.

## Validation

The [direct projection test](checks/check_qkvz.py) ran 480 cases in separate processes for each setting. It compared the expanded input, Z, convolution ring, recurrent state and normalized activation bit for bit. All 2,400 comparisons passed. The test covers bias, changing pointers, graph replay, different history lengths, active Q adapters and reordered slices. Two further runs with convolution fusion or FP32 GEMV disabled checked 960 fallback cases.

An early trial with reordered slices found a difference of one FP16 step (0.000000477) in the subsequent output matrix multiplication. The original binary reproduced both values at the same position with identical normalized input. The test allows one FP16 step only for that downstream calculation. The final comparison with direct projection enabled saw 0 such differences in 4,792,320 output values. In the separate fallback tests the count was 0 with convolution fusion disabled and 3 with FP32 GEMV disabled, each over another 4,792,320 values. The new kernel was inactive for both sides of the fallback tests.

The [scan test](checks/check_scan.py) passed 224 comparisons in each of three modes with direct projection enabled. Compute Sanitizer found no memory, synchronization or shared-memory race errors in the targeted checks of the three new kernels, including graph replay.

The independent Nova checks passed, including 216 expert graph replays, 128 ordered graph replays and 2,000 attention-only comparisons. The focused Nova suite had 102 passes. The recurrent, rewind, convolution and sliced matrix multiplication tests had 829 passes. With Nova prefill enabled and the experimental decode switches unset, the generator and CPU MoE suites had 610 passes and 99 skips.

The direct launch retrieved all three markers exactly from 32,768 and 261,888 fresh tokens. The longer prompt measured 4,857 prefill tokens/s in one functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls, typed arguments and tool result recall passed.
