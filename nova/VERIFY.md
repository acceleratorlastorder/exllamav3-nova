# NemoChonk verification on the RTX 3090

[Build and runtime guide](README.md#optional-verification-graphs-on-sm86) · [Previous placement tests](PLACEMENT.md)

**Generation rose from 114.1 to 122.7 tokens/s (+7.6%) across 24 ordinary request pairs.** Total elapsed time fell by 5.0%. The short assignments gained 9.8% in generation speed. The two 32K code prompts gained 1.5% over two passes. With proposals and accepted tokens held fixed across 44 pairs, generation was 6.2% faster and total request time fell by 4.2%.

Verification benefited most from rounds with one or two draft tokens. Median 32K prefill was 0.3% lower during ordinary generation and 0.6% lower during matched replay. The matched runs used an extra 82–86 MiB of peak VRAM. The switch stays off by default.

Nova can replay parts of a speculative verification pass as CUDA graphs. The feature is opt-in with `EXL3_NOVA_VERIFY=1`. It also uses a new CUDA entry point for layers that contain only attention.

## Why this path

A private Nsight Systems trace covered 20 verification passes, including 18 with one proposed token. A typical two-row pass launched 918 device kernels. We saw repeated gaps around routing, the CPU handoff and attention. Tracing itself increases host overhead. All rates below come from separate runs without Nsight.

On 28 CPU-split layers the previous call sequence prepared and submitted each piece of GPU work separately. Nova captures the following three sections after warming each input width.

1. Calculate routing scores, select experts and project the input into the latent space.
2. Run the routed GPU experts and the shared expert.
3. Normalize and project the combined latent output, then add the shared output.

The live CPU submission between sections one and two translates the selected expert IDs using the current placement. Attention still runs while the CPU worker computes. Collection between sections two and three adds the CPU contribution. CPU jobs, slot selection, swaps, recurrent state, cache rewind and sampling remain outside the graphs. This preserves the dependencies that change on every round. The model uses a separate graph workspace per width. Consecutive layers on the owning stream reuse its temporary storage.

Layers without a feed-forward block can combine the three-stream residual read and RMS normalization in one CUDA launch. The native PyTorch reduction starts from positive zero. The new reader explicitly adds positive zero to match that convention even when all three inputs are negative zero. The existing write kernel applies the attention update.

## Test setup

* One RTX 3090, NemoChonk Nano 95B A7B 2.12 bpw, 262144-token context, Q4/Q4 KV, FP32 recurrent state, one sequence, 304 GPU and 208 CPU experts per routed layer. The host used 11 CPU workers. Both builds used ExLlamaV3 1.7.6, the same native extension and [TabbyAPI 263a7408](https://github.com/theroyallab/tabbyAPI/commit/263a74089a41).
* The reference was local Nova `3c77d24e`. Both sides enabled Nova prefill with eight CPU job slots, standard ranked swaps between requests and ordinary dynamic MTP with up to four proposals plus the 15-token prompt-copy path. The additional adaptive draft controller, alternate router and long-run placement stayed off. Each launch started from copies of the same routing counts and tuning data. Two warm-ups of 4096 and 16384 input tokens preceded measurement.
* Each replay measured two fresh 32768-token code requests, ten 512-token assignments and ten short assignments without filler. All used greedy decoding, a fresh cache salt per request and no prompt reuse. The code and padded tasks allowed 384 output tokens each. The plain tasks allowed 256. The second schedule used the same prompts and a different recorded set of proposals and outputs. There were 22 distinct measured requests and two schedules, yielding 44 pairs.
* Both models still ran the draft and target forward passes. A private harness forced the recorded proposals, acceptance and output tokens. We verified each round, the exact prompt and the output hash. This matches the work for timing. It cannot establish generation quality or guarantee identical model outputs in natural use. The capture and replay harness is absent from the fork.
* The first schedule ran the reference before the candidate. The second reversed that order. Each schedule ran once per build. The results describe this machine and workload. Repeated prompts and adjacent verification rounds are correlated.
* Generation rate divides total output tokens by total engine generation time. Time per verification round includes the target forward, sampling and generator bookkeeping. It excludes drafting. Client elapsed time includes prefill, streaming and completion. Engine times have roughly 10 ms resolution. The prefill rate is the median of per-request rates.

## Matched verification work

| Replay | Pairs | Base t/s | New t/s | Rate change | Base time (s) | New time (s) | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference first | 22 | 125.62 | 133.51 | +6.3% | 75.26 | 72.12 | 16 |
| Candidate first | 22 | 130.02 | 137.87 | +6.0% | 73.52 | 70.45 | 19 |
| Combined | 44 | 127.78 | 135.66 | +6.2% | 148.78 | 142.57 | 35 |
| 32K code | 4 | 96.91 | 105.86 | +9.2% | 38.81 | 37.61 | 4 |
| 512-token assignments | 20 | 129.38 | 137.63 | +6.4% | 69.73 | 66.17 | 16 |
| Plain assignments | 20 | 138.45 | 144.75 | +4.6% | 40.24 | 38.79 | 15 |
| 32K and plain assignments | 24 | 125.99 | 133.44 | +5.9% | 79.05 | 76.40 | 19 |

Each policy generated 14,336 tokens over 6,619 rounds. The mean target step changed from 15.187 to 14.161 ms, a 6.8% reduction. Median 32K prefill changed from 5,851 to 5,815 tokens/s. All requests combined took 6.21 seconds less with verification enabled.

The 512-token group includes filler that the prompt-copy path can reproduce. Holding proposals and accepted tokens fixed prevents one policy from receiving more credit for copied text. The plain assignments use the same instructions with filler removed. The final row combines only the 32K requests and those plain assignments.

Graph capture can add work on the first use of each width. The four matched warm-up requests per build took 15.60 seconds in total on the reference and 15.51 seconds with graphs. This small sample includes prefill and generation, and cannot isolate capture latency. Model loading was excluded.

## Time by draft length

| Draft tokens | Rounds | Base target (ms) | New target (ms) | Time change |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1687 | 14.019 | 12.207 | -12.9% |
| 2 | 2453 | 14.334 | 13.208 | -7.9% |
| 3 | 1486 | 14.968 | 14.395 | -3.8% |
| 4 | 826 | 15.841 | 15.718 | -0.8% |
| 15 | 79 | 40.087 | 40.55 | +1.2% |

These rows exclude the first and last round of every reply, which may include setup or queue cleanup. The 15-token path is unchanged. That row provides an indication of the timing variation on a path that the patch leaves alone. First-use graph capture happens during warm-up when the width is encountered often enough.

## GPU observations during replay

| Run | Peak VRAM (MiB) | Median GPU clock (MHz) | Peak °C | Thermal flags / samples |
| --- | ---: | ---: | ---: | ---: |
| b1 | 22490 | 1905.0 | 77 | 7 / 400 |
| d1 | 22576 | 1860.0 | 80 | 5 / 384 |
| d2 | 22574 | 1875.0 | 81 | 3 / 376 |
| b2 | 22492 | 1890.0 | 81 | 3 / 392 |

The first prototype used a separate pool per layer and peaked at 22,788 MiB. The per-width pool brought the highest sample down to 22,576 MiB.

The order was baseline b1, candidate d1, candidate d2, baseline b2. The trace sampled GPU conditions about every 200 ms. Clocks, the CPU execution schedule, and thermal conditions varied. Peak memory is the highest sample in each measured session.

## Ordinary generation

For these runs, Nova chose its own proposals, accepted tokens and replies. Each launch used the same two 32K code prompts and ten short assignments, without the 512-token filler group. The unmodified generator ran with greedy sampling, no replay hooks and zero cached tokens. Each run generated 3,328 tokens and reached the requested output limit on every measured reply.

| Test | Pairs | Base t/s | New t/s | Rate change | Base time (s) | New time (s) | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference first | 12 | 116.73 | 122.80 | +5.2% | 41.89 | 40.48 | 11 |
| Candidate first | 12 | 111.53 | 122.58 | +9.9% | 43.32 | 40.50 | 9 |
| Combined | 24 | 114.07 | 122.69 | +7.6% | 85.21 | 80.97 | 20 |
| 32K code | 4 | 102.54 | 104.06 | +1.5% | 38.06 | 37.84 | 3 |
| Plain assignments | 20 | 118.05 | 129.65 | +9.8% | 47.15 | 43.13 | 17 |

Across both passes, the reference accepted 42.8% of the proposed tokens and Nova with graphs accepted 43.1%. Subtracting accepted tokens from total tokens gives an estimated 3,563 and 3,553 verification rounds. Median prefill on 32K code prompts changed from 5,815 to 5,800 tokens/s. The two passes reuse the same 12 prompts.

During the four ordinary runs, thermal slowdown flags appeared in 24 of 908 samples and the peak temperature reached 80°C. Peak memory was 22,488 MiB in both reference runs and 22,570 and 22,572 MiB with verification enabled. The GPU ran one inference process at a time.

### Repeatability of greedy decoding

We compared the complete streamed text, including any reasoning, by hash. The same prompt can yield different text after a restart. Even small differences between logits can change the selected token, and that changes the rest of the sequence. The comparison below measures exact equality only. It does not assess quality.

| Compared runs | Identical replies |
| --- | ---: |
| Reference, two launches | 0 of 12 |
| Verification enabled, two launches | 1 of 12 |
| Reference versus enabled, order balanced | 0 of 24 |

All timing runs used the standard fused collector. The second ordinary pass used the final revision, which adds a check for a separate worker result buffer. We also tested the alternative collector with fusion explicitly disabled.

## Numerical and functional checks

A separate test ran each component twice in ordinary eager mode, then compared that result with CUDA graph replay on the same input. It covered all 28 routed layers at widths 2–5. The pooled graph build had 952 observations and 31,920 routed selections. The selected expert IDs, routing weights and GPU routed sums matched bit for bit. The latent input projection also matched the graph exactly. It varied by up to 0.00012207 when repeated in eager mode. The largest absolute difference on the shared expert was 0.00000382 for both the eager control and the graph comparison. On the projection and add step it was 0.00000191 between ordinary runs and 0.00000382 with replay. Each comparison held that step's inputs constant. The component checks cannot bound differences in generated text.

The first prototype gave each layer and width a dedicated memory pool. One shared expert output differed by 0.000480 in that early test. We also saw variation on repeated eager calls. Parallel Split-K GEMMs in the existing native extension can change reduction order. This makes rounding a plausible contributor. We did not establish which kernel accounted for every difference. The final build shares scratch space across layers at each width. The change reduces memory use. It does not guarantee deterministic generation.

The profiling run, exploratory prototypes and numerical checks are excluded from the timing tables. Both fixed schedules used the original PyTorch matmul precision getter to detect invalidation. The checked-in version reads the current precision settings via the PyTorch backend API when available to avoid a deprecation warning. Both ordinary passes used the updated precision check. Neither variant changes the configured math precision.

The attention-only kernel and residual write matched the PyTorch and RMSNorm reference bit for bit across 2,000 tests, including positive and negative zero. A separate synthetic check replayed 128 layer calls while changing inputs, routing offsets and simulated CPU results. All matched. With the feature enabled, 82 focused tests passed. With the switch unset, the generator and CPU MoE suites reported 590 passed and 99 skipped.

On each of two clean launches with verification enabled, the model returned all three markers exactly from both 32,768 and 261,888 fresh tokens. Prefill for the long request measured 4,883 and 4,891 tokens/s. Both launches passed text, vision, two-turn reuse of 8,192 cached tokens, streamed tool-call arguments and exact recall of the tool result.

The fused CPU collector adds its result directly to the GPU buffer. We found during review that the fallback can instead return a separate tensor. The final code copies that sum to the buffer read by the projection graph when needed. The synthetic GPU test alternates both return paths. A third launch forced the copy path with `EXL3_MOE_SPLIT_FUSED=0` and passed 32K retrieval, text, vision, cache reuse and streamed tool checks across a session using all four graph widths. These are functional checks. No general intelligence score was measured.
