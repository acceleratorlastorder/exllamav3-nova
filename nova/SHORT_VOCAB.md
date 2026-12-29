# Short requests after a long prompt

29 December 2026 · RTX 3090 · NemoChonk Nano 95B A7B EXL3 2.12 bpw · [Paired measurements](SHORT_PAIRS.md)

The [first experiment](PROMPT_VOCAB.md) improved long-prompt generation and lost some throughput on short follow-ups. Refreshing an active draft vocabulary with the short prompt raised throughput from **186.63 to 192.96 tokens/s** across 96 short request pairs (+3.39%). The biggest improvement was on code. The new path stays opt-in because the result depends on the preceding workload.

## Short requests across all runs

The comparison uses long-only refresh on `4f767d8a` and the new refresh on `5764a4d4`. Each pair used the same prompt bytes and token budgets. The 24 distinct prompts comprised twelve 512-token assignments and twelve unpadded questions of 52–71 tokens. Each assignment ran five times per build and each question ran three times. No measured short request reused prompt tokens.

| Workload | Pairs | Before tokens/s | New tokens/s | Change | Faster requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| All short requests | 96 | 186.63 | 192.96 | +3.39% | 59 |
| Code | 48 | 178.32 | 187.43 | +5.11% | 32 |
| Prose | 48 | 195.75 | 198.83 | +1.57% | 27 |
| 512-token assignments | 60 | 203.50 | 208.47 | +2.44% | 37 |
| Unpadded questions | 36 | 159.67 | 167.56 | +4.95% | 22 |

Client time across all short requests fell from 148.06 to 144.15 seconds (−2.64%). Median first-token latency moved from 463 to 459 ms. Resampling the 24 distinct prompts 20,000 times with all repetitions of each prompt kept together gave a middle 95% range of +1.10% to +5.65% for generation. This describes variation across these prompts. It cannot account for machine drift or which workloads a user will send. Just five of 96 complete replies matched byte for byte. These are throughput measurements with fixed response lengths, and they do not measure model quality.

### Effect of request history

* **After 32K requests**, the new version recovered most of the short-prompt loss. The three-way trial below includes a control with prompt refresh disabled.
* **Starting with 512-token requests**, the previous build ran first. Each worker ran the assignments forward then reverse. The new version slowed from 215.04 to 208.82 tokens/s (−2.89%) across 24 requests, then improved from 153.81 to 163.40 (+6.24%) on the twelve unpadded questions. The refresh first ran on the second request.
* **Starting with unpadded questions**, the new build ran first. Each worker ran those questions in reverse then forward. The new version improved from 162.77 to 169.72 tokens/s (+4.27%) across those 24 requests. On the subsequent 512-token assignments in reverse order, it improved from 192.48 to 216.78 (+12.63%). The refresh first ran on the third request.

The improvement on unpadded questions repeated without a preceding long prompt, so eligibility depends on the sparse head being ready. For workloads that frequently restart with short prompts, check the first batch separately.

## What changed

An instrumented run found 293 of 2,816 emitted tokens outside the draft shortlist at the time of the proposal. The head's internal miss estimate measures tokens still missing *after* a rebuild. That estimate can be zero while new identifiers still cost opportunities to draft. A missing token also does not guarantee that a full-vocabulary draft would predict it.

Two pilots used the forward order only. The full projection cost about 395 microseconds per draft step in the diagnostic run, compared with 31 for the shortlist. Forcing the full projection on short requests improved acceptance from 52.8% to 54.7% but generation barely moved, from 192.74 to 192.88 tokens/s. Updating the warm shortlist before drafting and then every 32 generated tokens while space remained reached 205.40. We tested a single refresh before drafting in both orders to avoid the extra rebuilds.

[Nova's prompt hook](../exllamav3/generator/nova_draft.py) now accepts a nonempty short text prompt if the sparse head is ready. A cold or suspended head still requires the prompt alone to meet the evidence threshold, normally 1,280 tokens. The head accounts for the prompt once and resumes its ordinary 128-token update schedule. The target keeps its full vocabulary. The change uses the existing opt-in switch and leaves the native kernels, cache precision and sampler settings alone.

## Comparison after warm-up

Rates divide total generated tokens including reasoning by total engine generation seconds. The off and long-only columns use `4f767d8a` with refresh disabled and enabled respectively. The last column uses the runtime in `5764a4d4` with refresh enabled.

| Workload | Requests per build | Off | Long only | Warm short included |
| --- | ---: | ---: | ---: | ---: |
| 32K code and review | 8 | 136.65 | 164.10 | 164.45 |
| 512-token code | 12 | 194.48 | 185.02 | 194.34 |
| 512-token prose | 12 | 217.62 | 214.14 | 215.13 |
| 512-token combined | 24 | 205.40 | 198.52 | 204.21 |
| Short requests in forward order | 12 | 211.25 | 192.74 | 209.21 |
| Short requests in reverse order | 12 | 199.86 | 204.65 | 199.43 |
| Targeted edits | 6 | 294.25 | 279.27 | 290.54 |
| Exact continuations | 20 | 488.55 | 497.09 | 505.43 |

Against long-only refresh, the new version was faster in 14 of 24 short generation measurements. Total client time for these requests fell from 38.89 to 38.06 seconds. Median time to first token went from 472 to 478 ms. Resampling these twelve prompts with both orders together gave a middle 95% range of −3.39% to +8.34% around the +2.86% result.

The long requests preceded the short ones, so both enabled builds followed the same code there. The first long request after warm-up in each order accounted for most of the gain over refresh off. Across all eight, client time was 52.69, 51.95 and 52.00 seconds respectively. Median prefill was 5,659, 5,630 and 5,630 tokens/s. The new short path provides no evidence of a prefill speedup.

All three settings reproduced all 20 seeded continuations exactly. All six capped edits on each build made the requested change. The first two builds each omitted two leading spaces from one XML prefix. The new build matched all six expected prefixes. The 384-token cap only covers part of each edited document.

## Cache and correctness checks

One extra 32K repeat reused 32,512 tokens and cut first-token latency from 5.99 to 0.37 seconds. Both responses stopped during reasoning at the 96-token cap and differed. We repeated the task with a 1,024-token limit on two other workers, comparing long-only refresh and the new version. Both returned all seven CUDA filenames with the correct review IDs in the requested order, fresh and cached. The four final JSON answers matched byte for byte. Reasoning still differed. On the new worker, first-token latency fell from 6.04 to 0.40 seconds. Cache checks are excluded from throughput comparisons.

The CPU generator suite passed 279 tests. A separate overlapping suite passed 388 checks, including sparse column reconstruction, draft sampling, cancellation, cache handling and sampler failure recovery. Model-backed generator tests used a local Muse Glimmer 1.5 30B EXL3 4.0 bpw fixture in place of the upstream Llama fixture. All reported throughput results used NemoChonk.

## Reproduction

The tests used TabbyAPI `263a7408`, a single sequence, CPU expert offload, 262,144 context tokens, Q4/Q4 KV, FP32 recurrent state and greedy sampling. All workers started with the same expert placement and tuning cache. They shared the native library and companion kernels, 4/15 MTP setup, confidence 0.35, 8,192-entry shortlist, early prompt copying and a 512 MiB checkpoint budget.

Each of six workers ran 4K and 16K warm-ups, four fresh 32K requests capped at 96 tokens, four short prompts capped at 192, eight capped at 256, three edits and ten copies. Prompt order reversed within groups. Excluding pilots, launch order was long-only forward, off forward, off reverse, long-only reverse, new reverse and new forward. This leaves potential drift between builds. GPU monitoring every 200 ms during the non-copy suites recorded software thermal slowdown in 6/546, 17/551 and 4/545 samples in table order. All three peaked at 82 °C.

Follow the [build instructions](DEVELOPMENT.md#build-and-reproduce). For a private worker set `EXL3_NOVA_PROMPT_VOCAB=1` before startup. Unset it and restart the worker to disable both refresh paths. Use the earlier commit for the long-only comparison.

The [short runner](bench_short.py) replays the twelve synthetic 512-token prompts against a loopback TabbyAPI server. Set `TABBY_URL` to its base URL ending in `/v1`, `MODEL` to its model ID and `TOKENIZER` to the matching tokenizer JSON path. Run each order on a worker with the same preceding workload. The runner itself sends only short prompts.

```bash
python3 -m nova.bench_short --url "$TABBY_URL" --model "$MODEL" --tokenizer "$TOKENIZER"
python3 -m nova.bench_short --url "$TABBY_URL" --model "$MODEL" --tokenizer "$TOKENIZER" --reverse
```

The runner emits one JSON line per request with prompt and response hashes, engine generation time, first-token latency and elapsed time, then the pooled rate. It rejects prompt reuse, incorrect prompt or output counts, invalid generation times and incomplete streams. Both orders reproduced all original prompt hashes and token counts.
