# Draft vocabulary refresh on the RTX 3090

29 December 2026 · NemoChonk Nano 95B A7B EXL3 2.12 bpw · [50 matched requests](PROMPT_PAIRS.md)

The [follow-up trial](SHORT_VOCAB.md) extends refresh to short prompts on an active sparse head. The results below describe the original long-prompt implementation.

Across 20 fresh requests with 32,768 input tokens, generation increased from **143.94 to 154.70 tokens/s** (+7.48%). End-to-end time fell from 140.36 to 139.06 seconds (−0.93%). The four first requests after warm-up accounted for all of the net time saved. Short code and prose requests lost 2.34% in aggregate. The feature remains opt-in.

## Why the first request changes

Nova's MTP drafter uses a sparse projection with room for 8,192 vocabulary entries. The target model verifies proposals using the full vocabulary. A prompt contributes frequency counts, but only generated tokens advance the normal 128-token rebuild counter. A new subject can therefore arrive and finish a short answer before the drafter gets the identifiers it needs.

The [new code](../exllamav3/generator/nova_draft.py) feeds the current text to the existing frequency tracker once after prefill, before the first MTP proposal. It runs normal shortlist maintenance with any pending observations. The first verification then contributes just the emitted tokens. Target sampling, confidence settings and the vocabulary cap are unchanged. The shortlist stays in memory.

With the standard weight of 0.2 and minimum evidence of 256, a prompt qualifies at 1,280 tokens. The calculation uses the head's actual configuration. The option applies to Nova's single-sequence 4/15 setup. It skips incomplete prefill, images, LoRA, token healing, resumed generation, jobs without an MTP carry and jobs that have already contributed their prompt. Short requests can still inherit the running vocabulary and confidence estimates of earlier requests.

In a private test worker, follow the [branch build instructions](DEVELOPMENT.md#build-and-reproduce), source `nova/sm86.env` and set `EXL3_NOVA_PROMPT_VOCAB=1` before loading the model. The first eligible request logs `refreshed draft vocabulary before the first proposal`. Unset the variable and restart the worker to return to the standard update cadence.

## What was measured

Both builds used the same native library, companion kernels, initial expert placement, tuning cache and TabbyAPI revision `263a7408`. The tests used a 24 GiB RTX 3090, CPU expert offload, one sequence, 262,144 context tokens, Q4/Q4 KV, FP32 recurrent state and temperature zero. Early prompt copying and 512 MiB of pinned checkpoint storage were enabled on both builds. The baseline was `80978f2a` and the candidate used the runtime source committed as `0e93db2d`. The measurements precede the sampler recovery patch.

Each launch warmed up with the same 4K and 16K records prompts. Every timed request had zero prompt reuse. Hashes and token counts matched within each pair. Each suite ran in both prompt orders. The first three suites below used the existing baseline measurements, then a new pair of launches. The final two used four fresh launches in baseline, candidate, candidate, baseline order. Each long set ran before its short follow-ups.

| Suite | Workload | Pairs | Output cap | Before tokens/s | Refresh tokens/s | Change | Identical replies |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fresh | 32K code and review | 8 | 96 | 141.18 | 167.69 | +18.78% | 2 |
| normal | 512-token code and prose | 8 | 192 | 204.80 | 189.16 | −7.64% | 0 |
| edit | Targeted changes to text | 6 | 384 | 273.96 | 287.28 | +4.86% | 1 |
| long | 32K code, invoices, traces, French and Spanish | 12 | 224 | 144.75 | 151.35 | +4.56% | 1 |
| mix | Eight further code and prose prompts | 16 | 256 | 208.45 | 208.13 | −0.15% | 2 |

Rates divide total output tokens, including reasoning, by total engine generation seconds. The paired tables include first-token and elapsed seconds measured by the client. Order 1 is forward and order 2 is reverse. Position 1 is the first request within that suite. Each prompt appears twice. These samples measure throughput under different draft decisions. They do not establish a quality change.

For the four first long requests, generation went from 113.68 to 151.30 tokens/s and elapsed time fell from 29.04 to 27.60 seconds. Across the other 16, generation went from 153.21 to 155.49 tokens/s and elapsed time changed from 111.31 to 111.46 seconds. Median prefill over all 20 changed from 5,689 to 5,684 tokens/s. GPU monitoring at 200 ms intervals recorded software thermal slowdown in 20 of 772 baseline samples and 13 of 767 candidate samples. Both reached 83 °C.

All six capped edits made the requested change on both builds. Each build dropped the leading two spaces in one XML prefix. A separate set of 20 seeded continuations after the mixed suites matched the expected text and each other byte for byte. The rates were 456.74 and 451.50 tokens/s. These use a different warm-up history from the [initial copy benchmark](DEVELOPMENT.md#initial-combined-build).

## Sampler recovery

Commit `7c59c7a8` adapts [upstream PR #746](https://github.com/turboderp-org/exllamav3/pull/746) to Nova's greedy batch, sparse vocabulary, draft cache and prompt copying. A failed request keeps its batch position until the other jobs have settled. Its error reaches its own consumer once. The generator skips any draft repair for the failed row. Shared model-forward failures and device allocation errors still propagate.

The previous code let an injected sampling exception escape and stopped the healthy job in the same batch. Both ordinary and speculative paths passed the [CPU regression checks](../tests/generator/test_failure_containment.py) after the patch. A [model-backed async test](../tests/generator/test_batch_readback_equivalence.py) injected a sampler failure and verified that a concurrent job and a new request both completed. That test used Muse Glimmer 1.5 30B EXL3 4.0 bpw in place of the upstream Llama fixture. The CPU generator suite passed 266 tests. A separate, overlapping targeted suite passed 358 checks.

A final NemoChonk run on `7c59c7a8` with all three performance experiments enabled completed four 32K prompts, four short prompts and three edits. All ten seeded copy continuations matched the reference. A repeated 32K request reused 32,512 tokens and returned the same 96-token response. This was a functional check and is excluded from the paired timings.
