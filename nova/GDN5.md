# Five-row Gated DeltaNet on the RTX 3090

The fused kernel reduced the time to verify four proposals from **13.405 to 13.035 ms** (-2.76%) on NemoChonk Nano 95B A7B EXL3 2.12 bpw. It saved time on 21 of 22 distinct prompts when combining both orders. Four proposals accounted for only 12.8% of the interior rounds with one to four proposals. Overall generation changed **+0.49%** on identical work, **+0.02%** on ordinary requests and **-1.05%** on an extra set of 20 prompts.

The switch stays off by default. See [build, enable and rollback](README.md#optional-five-row-gated-deltanet-kernel). Workloads with frequent four-token drafts benefit most. The measurements keep the drafting policy fixed.

## How it works

The [previous trace](TAIL.md#gpu-time-between-cpu-jobs) showed that the input projection, Q/K/V packing, causal convolution and expansion for the recurrent scan dispatched separately at five rows. The existing fused path covers up to four rows. With four drafts and the current token, the [new CUDA kernel](../exllamav3/exllamav3_ext/quant/nova_gdn5.cu) handles all four operations in one cooperative launch. The gate and recurrent scan still run separately.

* A grid of 72 blocks with 256 threads each covers 12 slices of 1,536 columns. The grid first rotates four copies of the input. It reuses the native six-bit mul1 Tensor Core tile and reduction order for Q, K, V and Z. The six-bit figure applies to those projections only.
* After the matrix multiplication, each block finishes two adjacent Hadamard groups for all five tokens. Each thread owns a convolution channel. It computes the four-tap sum in FP32, applies SiLU, writes the BF16 history for speculative rollback and places Q/K/V directly into the three Householder steps. Z bypasses the convolution.
* The graph updates input, state and slot pointers on every replay. Only the supported shape can use the kernel. The SM86 build used Tensor Core instructions (`HMMA.16816.F16`) and the compiler reported zero register spills.

## GPU timeline

| Capture order | Original µs | Fused µs | Change | Original target ms | Fused target ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused first | 75.21 | 63.12 | -16.08% | 12.865 | 12.675 |
| Original first | 75.36 | 63.39 | -15.88% | 13.960 | 12.565 |
| Combined | 75.28 | 63.25 | -15.98% | 13.413 | 12.620 |

Four separate Nsight Systems captures each cover the same 64 fixed rounds of four proposals and 32 Gated DeltaNet calls per round, for 8,192 calls in total. The microseconds columns sum kernel durations per layer. The last two columns measure the entire target step in those profiled runs. The timing comparisons below ran without profiling.

In the original path the average per layer was 60.50 µs for projection, 5.09 µs for packing, 7.46 µs for convolution and 2.23 µs for expansion. Combining them saved 15.98%. Across 32 layers this work took 2.409 → 2.024 ms. Including the gate and intervening gaps gave 2.549 → 2.165 ms. The total gap before collecting 28 CPU expert results varied from 0.679 to 0.529 ms. GPU and CPU execution overlap, so kernel timings alone cannot predict request speed.

The original path had a longer CPU collection gap in the second capture (0.839 ms) than in the first (0.519 ms). The fused captures measured 0.526 and 0.532 ms. This affects whole-step results in the traces. The headline verification comparison uses the separate unprofiled runs.

An earlier prototype extended the FP32 projection kernel to five rows. It took 80.56 µs per layer for projection and convolution before expansion in one capture. That exceeded the original projection, packing and convolution time of 73.05 µs. We discarded that version before the timed comparison.

### Recurrent work that remains

After fusion, each profiled round still used 32 launches each of the recurrent scan (0.914 ms total), final-step extraction (0.037 ms), gated RMS normalization (0.060 ms) and output projection (0.341 ms). These are sums of kernel durations across layers. The scan updates state three times per token. Its first two queries are zero and the next kernel copies only the third output. A separate experiment could keep all three updates and emit only that final output. The full scan time includes required state work, so only a fraction could be saved. This change leaves the scan untouched.

## Matched generation

| Group | Pairs | Orig. t/s | Fused t/s | Change | Orig. s | Fused s | Fused faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 44 | 151.83 | 152.58 | +0.49% | 129.55 | 129.16 | 31 |
| Original first | 22 | 148.56 | 149.43 | +0.58% | 65.86 | 65.60 | 16 |
| Fused first | 22 | 155.25 | 155.86 | +0.39% | 63.68 | 63.56 | 15 |
| 32K code | 4 | 113.86 | 113.19 | -0.59% | 36.48 | 36.62 | 2 |
| Short tasks | 20 | 164.68 | 165.96 | +0.78% | 34.14 | 33.90 | 16 |
| 512-token tasks | 20 | 154.09 | 155.03 | +0.60% | 58.93 | 58.64 | 13 |
| Without filler | 24 | 149.31 | 149.84 | +0.36% | 70.62 | 70.52 | 18 |

Median prefill for four fresh 32K requests per setting went from 5,836 to 5,825 tokens/s (-0.18%). Leaving out each distinct prompt in turn across both orders produced generation changes between +0.35% and +0.65%. This range measures sensitivity to this prompt set.

The draft and target models ran every pass. Both settings replayed the same proposals, acceptances and outputs across 6,619 rounds and 14,336 generated tokens. Each order used a different saved sequence for each prompt. Ten 512-token inputs contained filler that can trigger prompt copying.

| Proposals | Rounds | Orig. mean | Fused mean | Change | Orig. median | Fused median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,687 | 11.576 | 11.590 | +0.13% | 11.163 | 11.134 |
| 2 | 2,453 | 11.646 | 11.670 | +0.20% | 10.892 | 10.893 |
| 3 | 1,486 | 12.423 | 12.430 | +0.06% | 11.622 | 11.611 |
| 4 | 826 | 13.405 | 13.035 | -2.76% | 12.533 | 12.139 |
| 15 | 79 | 35.394 | 34.589 | -2.27% | 34.544 | 33.104 |

Each row gives milliseconds per target step, including sampling and bookkeeping. The table excludes the first and last round of each request. The 15-proposal row covers prompt copies. Overall rates include every round. Across the 826 four-draft steps the change was -2.61% with the original path first and -2.93% with the fused path first. The middle 95% of changes after resampling prompts was -3.12% to -2.36%. The 5,626 shorter steps changed +0.14% (-0.14% to +0.41%).

## Four drafts throughout

| Order | Pairs | Original t/s | Fused t/s | Change | Original target ms | Fused target ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All repeats | 12 | 113.46 | 116.44 | +2.63% | 12.179 | 11.826 |
| Original first | 6 | 113.24 | 116.44 | +2.83% | 12.169 | 11.838 |
| Fused first | 6 | 113.68 | 116.44 | +2.43% | 12.189 | 11.813 |
| Initial uncached | 2 | 112.06 | 113.83 | +1.58% | 12.332 | 12.014 |

This separate test repeated one 512-token code input. The first request per launch was uncached. Each of the six repeats reused 256 cached tokens. Every request computed 85 rounds with four fixed proposals per round and 144 output tokens. Target time averages rounds 9 through 72. The same proposal stream was used for the profiler on a different input. Repeating one workload shows the effect of a high fraction of five-row steps. It does not estimate the frequency of such steps in normal use.

## Ordinary generation

| Group | Pairs | Orig. t/s | Fused t/s | Change | Orig. s | Fused s | Fused faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 24 | 132.88 | 132.91 | +0.02% | 76.72 | 76.75 | 10 |
| Original first | 12 | 132.17 | 131.75 | -0.32% | 38.53 | 38.63 | 4 |
| Fused first | 12 | 133.60 | 134.09 | +0.36% | 38.19 | 38.12 | 6 |
| 32K code | 4 | 116.63 | 112.53 | -3.52% | 36.19 | 36.69 | 1 |
| Short tasks | 20 | 138.68 | 140.54 | +1.35% | 40.53 | 40.06 | 9 |

Median prefill for four fresh 32K requests per setting went from 5,820 to 5,820 tokens/s (+0.00%). Leaving out each distinct prompt in turn across both orders produced generation changes between -0.79% and +0.80%. This range measures sensitivity to this prompt set.

The engine chose its proposals and outputs independently. Estimated verification rounds went from 3,480 to 3,526. Output per round changed from 1.913 to 1.888 tokens. Mean generation time per round went from 14.39 to 14.20 ms. Full streamed replies including reasoning matched in 0 of 24 original versus fused pairs. Across restarts at the same setting, 0 of 12 replies matched for the original kernels and 0 of 12 for the fused kernel.

### Additional prompts

| Group | Pairs | Orig. t/s | Fused t/s | Change | Orig. s | Fused s | Fused faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 20 | 138.10 | 136.66 | -1.05% | 59.44 | 59.98 | 10 |
| Coding | 5 | 143.28 | 139.13 | -2.90% | 14.31 | 14.71 | 2 |
| Debugging | 5 | 134.17 | 135.02 | +0.63% | 15.40 | 15.25 | 2 |
| Writing | 5 | 137.93 | 139.74 | +1.31% | 14.80 | 14.65 | 4 |
| Design | 5 | 137.34 | 132.96 | -3.19% | 14.93 | 15.39 | 2 |

These prompts ran once per setting, fused first, after the second ordinary pass on each server. Estimated verification rounds went from 3,957 to 4,045. Output per round changed from 1.941 to 1.899 tokens. Mean generation time per round went from 14.05 to 13.89 ms. Full responses matched in 0 of 20 pairs. Changes in the generated text, draft acceptance and run order can all affect throughput.

## Prediction checks

Each profiler launch evaluated 3,328 identical token prefixes across two 32K and ten short requests in separate calls. The ten short prompts also appear in the timed suite. Greedy next-token agreement across settings averaged 97.99%, compared with 98.14% across two original launches and 98.02% across two fused launches. Mean negative log probability of the recorded next token was 0.31994 versus 0.31854 nats. Each cross-setting comparison used the same positions. The larger gap between the top two logits had a median of 2.719 overall and 0.156 when the predictions differed. For the 804 output positions verified with four proposals, agreement averaged 99.19% across settings, 99.25% for two original launches and 99.13% for two fused launches. These positions share earlier context with other widths. The end-to-end model can diverge across restarts. These checks do not establish a quality score.

## Test conditions

ExLlamaV3 1.7.6 with Nova, TabbyAPI `263a7408`, RTX 3090, Ryzen 9 3900X, 11 CPU workers, 262,144 tokens, Q4/Q4 KV, FP32 recurrent state and one sequence. Each timed launch used the same rebuilt native extension, tuning data, initial expert counts, frequency placement (8,512 GPU and 5,824 CPU slots), ranked exchanges, Nova prefill, verification graphs, AVX2 split-K, eight CPU job slots and in-kernel handoff. The comparison toggled `EXL3_NOVA_GDN5`. Dynamic MTP allowed up to four proposals with confidence 0.35 and prompt copying up to 15 tokens.

All 88 scored pairs used greedy decoding and zero prompt reuse. Two warm-ups per launch were excluded. Rates divide total output tokens by total generation seconds. The engine reports generation time to 0.01 s. For ordinary requests the round count is estimated by subtracting accepted draft tokens from total output tokens. Elapsed seconds include prompt processing and streaming. The final column counts requests that finished sooner with fusion. The 32K figures track prefill variability. The kernel targets five-row passes.

Resampling distinct prompts with replacement 20,000 times kept each pair and both run orders together where available. The middle 95% of changes in generation ranged from +0.06% to +0.96% on replay, -2.59% to +3.14% on ordinary requests and -3.46% to +1.36% on the extra prompts. The range for elapsed time on replay was -0.78% to +0.07%. These intervals cover this mix of prompts and omit drift between launches.

Peak sampled memory was 22,656 MiB with the original path and 22,656 MiB with fusion. Temperature peaked at 83°C. Thermal slowdown appeared in 20 of 2,839 samples. The secondary replay analysis excludes pairs within 250 ms of a thermal flag. Across 43 remaining pairs, generation changed from 153.27 to 154.03 tokens/s (+0.50%).

## Validation

Both settings passed 60 exact synthetic comparisons each, including changing pointers on CUDA graph replay, bias, state history and the six-row fallback. The fallback path matched the reference in 20 cases with an active Q adapter, 20 with reordered slices and 60 with native convolution fusion disabled. A further 24 direct checks covered projection outputs and guard storage. Compute Sanitizer memcheck and synccheck reported zero errors on the fused kernel. The independent Nova checks passed, including 216 expert graph replays, 128 ordered graph replays and 2,000 attention-only comparisons. The focused Nova tests had 102 passes. The recurrent, convolution and sliced matrix multiplication tests had 658 passes and 0 skips. With Nova prefill enabled and the experimental decode switches unset, the generator and CPU MoE suites had 610 passes and 99 skips.

The fused launch recovered all three markers exactly from both 32,768 and 261,888 fresh tokens. The latter measured 4,864 prefill tokens/s in one functional check. Text, vision, reuse of 8,192 cached tokens, streamed tool calls, typed arguments and tool result recall passed.
