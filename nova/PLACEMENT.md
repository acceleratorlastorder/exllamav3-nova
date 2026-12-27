# Long-run expert placement on the RTX 3090

**Keep the standard Nova ranking as the default.** The optional change put more of the frequently selected experts in VRAM after a restart. It cut transfers substantially. The first timing trial showed little overall difference. The optional code is part of the Nova branch after the v1.7.6.2 tag.

The [controlled follow-up](#why-fewer-cpu-routes-can-save-so-little-time) found that Nova sometimes copied filler from the writing prompts. With generation work held fixed across 44 pairs, long-run placement saved 1.6% of total request time. The gain in generation speed was negligible on the short assignments without filler.

On the 12 paired fresh 32K requests, expert exchanges fell from 313 to 14. Both sets of requests took 88.47 seconds in total. After a restart, 9 of 12 new requests finished sooner with long-run placement. Across the full restart set, 4,608 generated tokens took 50.58 seconds including prefill with the baseline and 50.84 seconds with the candidate.

## Why fewer swaps had little effect on total time

A swap moves two expert weight sets between GPU and system memory. Nova already performs these exchanges between requests. Across 36 pairs with the same starting profile, the revised ranking saved 228 ms of measured sweep time. Total request time was about 171 seconds per policy.

After the restart, replaying new requests with identical routing counts gave 20.3% fewer CPU selections with long-run placement. Live generation took an estimated 15.93 ms per verification round, down from 16.95 ms. The candidate accepted 47.0% of proposed draft tokens versus 51.5% on baseline. It needed about 2,172 rounds instead of 2,010 to produce the same number of output tokens. Estimated rounds equal generated tokens minus accepted drafts. Changes in accepted drafts depend on the completion text.

Two prose prompts account for much of the difference. The baseline accepted 340 and 344 draft tokens on those replies, versus 233 and 239 with the candidate. Together the two replies took 2.13 seconds longer with the candidate. All prompts remain in the totals. The follow-up below repeats the comparison with identical target tokens, draft proposals and verification schedules. The acceptance difference in these first two runs was sensitive to the text of the replies.

## Implementation

This experiment adapts [upstream change 847](https://github.com/turboderp-org/exllamav3/pull/847) to [Nova v1.7.6.2](https://github.com/acceleratorlastorder/exllamav3-nova/tree/nova-v1.7.6.2). The baseline already ranks exchanges across the whole model. The new policy combines long-run and recent usage, applies a noise threshold, and saves the result for the next session. It uses the same 96-exchange limit and the existing transfer code. Each layer retains 304 GPU and 208 CPU slots. No new CUDA kernel is involved.

Both policies count selections in small forward passes, including speculative verification. Bulk prefill uses a separate path. A selection assigned to a CPU slot is one routed expert choice. Each token can select multiple experts. A swap exchanges a pair of resident and offloaded experts when the job queue drains. The two policies can change numerical rounding and therefore the text and draft acceptance.

## Test design

* One RTX 3090, NemoChonk Nano 95B A7B 2.12 bpw, ExLlamaV3 1.7.6 and [TabbyAPI 263a7408](https://github.com/theroyallab/tabbyAPI/commit/263a74089a41). One sequence, 262144-token context, Q4/Q4 KV, FP32 recurrent state, 11 CPU workers, 4 MTP draft tokens and 15 hybrid tokens. Both sides used Nova prefill, eight CPU job slots and the same native extension.
* Four isolated launches in baseline, candidate, candidate, baseline order. Each started with identical copies of a saved standard routing profile and tuning cache. Warm-ups of 4096 and 16384 tokens preceded each measured run. The first two sessions ran both prompt sets forward and the last two reversed each set. Every launch ran the code set before the mixed set.
* Four code and two review prompts of 32768 tokens each used temperature 1, top-p 1, top-k 0 and min-p 0.005, capped at 256 output tokens. Six code and six prose assignments, alternating, used 512-token inputs and greedy sampling capped at 384 output tokens. The two passes give 12 long and 24 short matched pairs. Prompt hashes, lengths and zero prompt reuse were checked for each pair. Each request used a new cache salt.
* Prefill is the median of per-request engine rates. Generation is total output tokens divided by total engine generation time. Time to first output includes reasoning when present. Wall time covers sending the request through receiving the end of the stream. Measurements include identical instrumentation for recording routing counters and maps on the idle model. Sweep timing excludes writing those records. Engine time resolution is approximately 10 ms.
* The replay uses every captured router choice count, subtracts the retained half of the previous observation and scores placement before moving slots. If a request ends before 48 decode steps, it shares an interval with the next request or contributes through the final saved counters. Warm-ups drive placement but are excluded from scores. Replaying the live policy must reproduce its measured slot maps and swap totals. Both policies then see exactly the same recorded choices. This controls for different generations when measuring placement. It does not predict elapsed time.
* These prompts measure speed and placement. The experiment provides no model-quality score. Most generations differed, prompts were reused across the two orders with fresh caches, and there were only two timed passes per policy. Small wall-time differences are inconclusive.

## Four runs with the same starting profile

| Metric | Baseline | Long-run | Change |
| --- | ---: | ---: | ---: |
| 32K median prefill | 5,719 t/s | 5,679 t/s | -0.7% |
| 32K time to first output | 5.851 s | 5.907 s | +1.0% |
| 32K generation | 163.2 t/s | 165.6 t/s | +1.5% |
| 32K estimated time per verification round | 17.20 ms | 17.14 ms | -0.4% |
| 32K exchanges | 313 | 14 | -95.5% |
| 512 median prefill | 994 t/s | 1,004 t/s | +1.0% |
| 512 time to first output | 0.604 s | 0.601 s | -0.4% |
| 512 generation | 135.2 t/s | 133.6 t/s | -1.1% |
| 512 estimated time per verification round | 17.77 ms | 18.12 ms | +2.0% |
| 512 exchanges | 1,676 | 1,629 | -2.8% |
| Overall exchanges | 1,989 | 1,643 | -17.4% |
| Overall time spent on sweeps | 1,764.1 ms | 1,536.0 ms | -12.9% |
| Overall generation | 141.2 t/s | 140.4 t/s | -0.6% |
| Overall wall time | 170.80 s | 171.56 s | +0.4% |

The candidate finished sooner in 19 of 36 pairs. The number of exact text matches was 1. The baseline produced 12,265 tokens at 2.49 tokens per estimated verification round. The candidate produced 12,278 tokens at 2.51 per round.

The GPU peaked at 81°C on the baseline and 80°C on the candidate. The GPU reported thermal slowdown in 24 of 901 baseline samples and 14 of 906 candidate samples. Peak usage reached 22,666 MiB of GPU memory.

For scale, resampling matched prompt IDs 3,000 times while keeping both passes of each prompt together gave a central 95% range of -1.0% to -0.3% for 32K median prefill, -3.9% to +3.1% for generation, and -1.5% to +2.4% for wall time. Shared history within a session makes these descriptive ranges. They cannot capture all run-to-run variation.

### Fixed routing counts

Both policies were evaluated against the complete set of recorded routing intervals. This table counts each recorded interval once per policy, regardless of which policy produced it. These counts are separate from the live exchange totals.

| Fixed routing counts | Selections | Baseline CPU share | Long-run CPU share | Baseline swaps | Long-run swaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K code | 2,439,640 | 3.42% | 2.23% | 611 | 29 |
| 512 mixed | 7,876,960 | 11.24% | 11.44% | 3,479 | 3,113 |
| Combined | 10,316,600 | 9.39% | 9.26% | 4,090 | 3,142 |

The older session-only Nova prototype from `experiment/expert-history` also ran in replay. Its overall CPU share was 9.51% with 3,711 exchanges. It received no live timing run.

### Replaying a previous session after a restart

Each policy started from its saved counts from the other ordering. The first pass supplied the profile for the reverse pass, and vice versa. Replaying the same recorded expert choices across both policies changed the CPU share from 7.55% to 4.66%, a 38.3% relative reduction. Both sessions used the same prompt set, so this measures how well a policy remembers familiar tasks. A separate live test below uses new assignments.

## Live restart with 12 new prompts

This second comparison used the saved profiles from the two forward runs. Each policy resumed from its own profile. Both launches had the same two warm-ups, followed by a new Python inventory refactor and SQL migration review of 32768 tokens each and ten new 512-token assignments alternating code and prose. All 12 measured requests used greedy decoding with up to 384 output tokens. None of their prompt hashes matched the first set. The baseline ran first, then the candidate. With only one pass per policy, timing is sensitive to the specific completions, run order and GPU conditions.

| Metric | Baseline | Long-run | Change |
| --- | ---: | ---: | ---: |
| 32K median prefill | 5,815 t/s | 5,836 t/s | +0.4% |
| 32K time to first output | 5.765 s | 5.744 s | -0.4% |
| 32K generation | 104.6 t/s | 111.3 t/s | +6.4% |
| 32K estimated time per verification round | 16.42 ms | 16.51 ms | +0.5% |
| 32K exchanges | 192 | 76 | -60.4% |
| 512 median prefill | 1,151 t/s | 1,113 t/s | -3.3% |
| 512 time to first output | 0.530 s | 0.549 s | +3.5% |
| 512 generation | 143.7 t/s | 138.6 t/s | -3.5% |
| 512 estimated time per verification round | 17.10 ms | 15.79 ms | -7.6% |
| 512 exchanges | 418 | 71 | -83.0% |
| Overall exchanges | 610 | 147 | -75.9% |
| Overall time spent on sweeps | 543.3 ms | 186.7 ms | -65.6% |
| Overall generation | 135.3 t/s | 133.2 t/s | -1.6% |
| Overall wall time | 50.58 s | 50.84 s | +0.5% |

The candidate finished sooner in 9 of 12 pairs. The number of exact text matches was 0. The baseline produced 4,608 tokens at 2.29 tokens per estimated verification round. The candidate produced 4,608 tokens at 2.12 per round.

The GPU peaked at 80°C on the baseline and 81°C on the candidate. The GPU reported thermal slowdown in 0 of 271 baseline samples and 3 of 272 candidate samples. Peak usage reached 22,484 MiB of GPU memory.

### Fixed routing counts with separate saved profiles

The test translated both traces back into checkpoint expert IDs, then replayed them from each policy’s own saved ordering. Each policy had to reproduce its live placement maps and swap counts on its own trace. This includes both the benefit of starting in a different placement and any effect from later swaps.

| New tasks | Selections | Baseline CPU share | Long-run CPU share | Relative change in CPU selections |
| --- | ---: | ---: | ---: | ---: |
| 32K code | 723,800 | 10.29% | 9.06% | -12.0% |
| 512 mixed | 3,309,880 | 6.96% | 5.36% | -23.0% |
| Combined | 4,033,680 | 7.56% | 6.03% | -20.3% |

## Validation

All 952,320 measured input tokens were processed with zero prompt reuse. The test compared the ranking with the [upstream implementation](https://github.com/turboderp-org/exllamav3/commit/2ea6920522c6) across 2,856 layer observations. The selected pairs agreed on all 3,920 upstream exchanges in these traces. Nova continues to rank by gain per selection across layers. The measured 28 layers had equal route counts. Other models and splits were outside this test.

A separate launch used the same saved history and clean source without the timing instrumentation. It restored all 28 routed layers and checked 34 exchanges against the checkpoint over 5 sweeps. Text, image, three-marker retrieval at 32K, reuse of 8,192 cached tokens, streamed tool arguments and recall of the tool result passed. The regular saved profile stayed unchanged.

The focused tests passed. The GPU checks passed. The generator and CPU MoE test suite reported 584 passed, 99 skipped. See the [runtime guide](README.md#long-run-expert-placement-experiment) for activation and rollback.

## Why fewer CPU routes can save so little time

The [upstream experiment](https://github.com/turboderp-org/exllamav3/pull/847) used Qwen4-35B-A3B on an RTX 4060 Ti. Upstream changed the promotion floor from eight times the layer mean, added global ranking, and tuned the policy on a 36-prompt workload. Upstream reported about 10% faster generation on that workload and little change on seven other prompts after a restart. Nova already ranked gains globally, used a floor of 1.5 times the mean, and exchanged weights directly between pinned memory and VRAM. Nova therefore had less room to improve by changing the ranking alone.

On Nova, bulk prefill does not feed the placement history. Small passes feed the counters, including speculative verification. The CPU worker can run concurrently with the GPU. Reducing the CPU workload helps most when the GPU would otherwise wait for the worker. Counting CPU selections cannot tell us how much of that work was on the critical path. See [CPU-GPU collaborative expert assignment](https://arxiv.org/abs/2610.23006) for a related scheduling approach.

[Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html) changes how many tokens a round emits. Useful throughput is output tokens per round divided by time per round. With Nova, one verified match can allow a 15-token continuation from the input instead of a sequence of up to four MTP proposals. The variation is highly dependent on prompt content, as discussed in [SPEED-Bench](https://arxiv.org/abs/2604.09557). Execution on a different device can also change rounding. A greedy run can follow a different continuation after a small change in the top logits.

### Follow-up measurement design

The follow-up used six private launches on the same 3090. Both policies used the merged code. The baseline ran with the history flag unset. The candidate ran with `EXL3_NOVA_LONG_RUN=1` and ranked swaps enabled only when the queue was empty. Each launch started with its own policy's saved counts from the forward pass of the earlier test. Both used two warm-ups and 22 fresh measured requests. The 12 restart prompts above were followed by the ten short assignments again with the filler and repeated instructions removed. The plain assignments had a 256-token output cap. The original tasks kept the 384-token cap. Prompt lengths, output limits and earlier interactions differ between these groups, so their absolute speeds are not directly comparable.

Two normal generations supplied the reference traces. Private instrumentation recorded each proposal, the emitted token IDs, accepted count, and when the prompt-copy path ran. A further four launches replayed the recorded schedules in opposite orders. Both policies ran the baseline trace and both ran the history trace. In replay the model still executed the draft and target forwards and sampling. The harness supplied the recorded draft to verification and forced the recorded output at the sampler boundary. This lets us time matched verification work while the routing policy varies. Each replay used a new cache salt. All proposals, outputs, accepted counts and round boundaries were compared in addition to the prompt and output hashes.

The test cannot establish that identical token choices would emerge naturally from either policy. Internal activations, expert routing, and memory placement can differ. Timing instrumentation and forced token handling add overhead to both replay modes. Compare each mode with its paired run. No replay hooks are present in Nova or in the serving installation.

### What actually happened on the prose prompts

One of the short writing tasks is particularly revealing. During the first restart comparison the baseline reached 322.6 tokens/s and the long-run policy reached 165.8. In the follow-up the same assignment reached 126.4 on baseline and 380.3 with history. The two fast replies across opposite policies had identical text hashes.

On the 380.3 tokens/s run, Nova accepted 328 tokens from 23 long prompt-copy proposals. At least 298 of those tokens came from proposal windows that matched the filler notes used to reach 512 input tokens. The run produced 384 tokens including reasoning. The corresponding baseline run used no long copies. The difference on this one request accounted for 2.07 of the 3.06 seconds saved in the new 22-request comparison. The baseline took 200 rounds on this reply and the candidate took 37. This one difference of 163 rounds exceeded the net reduction of 149 rounds across all 22 replies. For the other 21 replies combined, history needed 14 more rounds. With the repeated notes removed, both modes took one 15-token copy on that assignment.

The workload inadvertently rewarded repeating filler. High copy rates can be useful when a task really calls for copying code or source material. Counting copied filler as original writing exaggerates apparent writing speed. For future testing, keep source reuse as its own category, use unpadded prose, and report both end-to-end timings and a separate comparison with the generation work held fixed.

### Observed and fixed generation work

Each row compares the two policies. Generation rates divide the total number of emitted tokens by total engine generation time. Wall time also includes prefill and serving overhead. Normal generation lets each policy choose its own outputs. Each fixed row reuses one or both recorded schedules. The six launches processed 427,062 fresh measured input tokens in total. All measurements below exclude warm-ups.

| Mode | Pairs | Baseline t/s | History t/s | Baseline ms/round | History ms/round | Baseline wall | History wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal generation | 22 | 131.72 | 138.75 | 16.08 | 15.97 | 72.31 s | 69.25 s |
| Fixed baseline trace | 22 | 129.25 | 130.90 | 16.39 | 16.18 | 73.54 s | 72.48 s |
| Fixed history trace | 22 | 136.12 | 138.49 | 16.28 | 16.00 | 70.72 s | 69.46 s |
| Fixed, combined | 44 | 132.59 | 134.59 | 16.33 | 16.09 | 144.25 s | 141.94 s |
| Fixed, 32K code | 4 | 103.30 | 105.13 | 15.99 | 15.71 | 37.89 s | 37.34 s |
| Fixed, 512-token assignments | 20 | 134.22 | 137.36 | 16.58 | 16.20 | 67.17 s | 65.77 s |
| Fixed, plain assignments | 20 | 142.10 | 142.22 | 16.10 | 16.09 | 39.19 s | 38.83 s |

In the fixed comparisons each policy completed 6,619 verification rounds and emitted 14,336 tokens. Generation took 1.48% less time and total request time fell by 1.60%. The candidate finished sooner on 29 of 44 matched requests. Swaps fell from 1,796 to 452. Measured time in placement sweeps went from 1.673 s to 0.620 s.

Placement sweeps consumed just 1.16% of the original wall time. The measured savings in those sweeps were 1.05 s, compared with an overall difference of 2.31 s. Other parts of generation also changed. Excluding the first and last rounds of each request, the target model step including sampling and bookkeeping averaged 14.356 ms on baseline and 14.132 ms with long-run placement, a 1.56% reduction over 6,531 rounds per policy. The final step, which includes queue cleanup, averaged 55.20 ms and 30.68 ms respectively. These timings overlap with the placement measurements and cannot be added to them.

The runs used opposite orders for the two recorded schedules. Each schedule was measured once per policy. The highest GPU temperature across the six launches was 81°C. During fixed replays, thermal slowdown flags appeared in 12 of 1,522 samples. The results are specific to this hardware and workload.
