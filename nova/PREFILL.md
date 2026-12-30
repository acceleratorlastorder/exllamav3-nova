# Single-pass NemoChonk prefill on the RTX 3090

The faster configuration reached **6,108 tokens/s** median prefill, up 7.5% from 5,679. All eight fresh 32K requests exceeded 6,000. Keeping the original router reached 5,980 and gave the highest generation rate in this comparison. Both changes are optional on `nova-dev`.

## Results

| Measure | Tuned baseline | Inline, eight slots | Inline, eight slots and Tensor Core router |
| --- | ---: | ---: | ---: |
| 32K median prefill, tokens/s | 5,679 | 5,980 | **6,108** |
| 32K prefill range, tokens/s | 5,650–5,699 | 5,958–6,012 | 6,102–6,148 |
| Median engine prefill time | 5.770 s | 5.480 s | 5.365 s |
| Median time to first streamed output | 5.89 s | 5.59 s | 5.48 s |
| Generation after 32K, tokens/s | 173.2 | 174.7 | 168.4 |
| Generation after 512 tokens, tokens/s | 159.8 | 163.8 | 160.0 |
| Total wall time for eight 32K requests | 55.65 s | 53.22 s | 52.58 s |
| Total wall time for all 20 timed requests | 81.45 s | 78.58 s | 78.43 s |

Both optimized configurations finished all eight 32K requests sooner than their matched baseline requests. The fastest prefill saved about 405 ms before generation per 32K request. Its generation rate on those prompts was 2.7% lower than the baseline. Across the twelve short requests, total wall time was within 0.05 s of the baseline. Small generation differences can reflect the generated text, speculative acceptance, expert placement and clocks. Two launches per setting give limited precision for these effects.

Peak VRAM sampled every 200 ms during the timed requests was 22,564, 22,904 and 22,906 MiB respectively. All three configurations reached 82 °C. Each showed intermittent software thermal limiting and no sampled hardware thermal slowdown. Fan and power settings stayed unchanged.

## Cache and answer checks

Each worker also answered a fresh seven-file review question, an identical repeat, a changed final question asking for only the first file's ID and a fresh copy of the changed question. The repeat and changed question each reused exactly 32,512 tokens. All 24 responses returned the requested ordered JSON, with identical answer bytes for each question across settings. Median time to first output for the fastest configuration fell from 5.49 s fresh to 0.36 s on the identical repeat.

Each setting passed 20 of 20 [seeded copy checks](bench_copy.py) with 256 exact continuation tokens per request. The cache and copy checks are separate from the timing table. They exercise retrieval and continuation. We did not rerun the 128-task quality suite for these switches.

All 228 targeted tests passed in each of two environments, first with the new options unset and then with both enabled and eight transfer slots. The [checkpoint tests](../tests/generator/test_nova_checkpoint.py) cover the live scan row, convolution ring, one-token tails, incomplete snapshots and unsupported configurations. The [router tests](../tests/moe_cpu/test_nova_router.py) compare expert IDs and weights on exactly representable inputs.

## Separate check with hybrid drafting

We repeated the tuned baseline and the fastest configuration once each with `hybrid_draft_tokens` set to 15 and four-token dynamic MTP. Each worker received the same six fresh 32K prompts in the same order, followed by the six short prompts. This check added two code prompts. It has no reverse-order run.

| Measure | Tuned baseline | Both options and eight slots |
| --- | ---: | ---: |
| 32K median prefill, tokens/s | 5,669 | **6,113** |
| 32K prefill range, tokens/s | 5,621–5,679 | 6,079–6,125 |
| Generation after 32K, tokens/s | 177.2 | 176.7 |
| Generation after 512 tokens, tokens/s | 161.5 | 165.3 |
| Total wall time for six 32K requests | 41.67 s | 39.11 s |

The optimized hybrid worker also passed 20 retrieval and cache checks spanning 8,194, 16,384, 32,641, 32,768 and 65,536 input tokens. Each length used a fresh request, an identical repeat, a changed final question and a fresh copy of that question. At 8,194 tokens the edit fell inside the saved prefix. Reuse dropped from 8,192 to zero as required. At 65,536 tokens the multi-chunk fallback reused 65,280 tokens for both the repeat and the changed question.

## How it works

For a 32,768-token prompt, generation starts from the last input token. The usual prefill processes 32,512 tokens, saves a recurrent checkpoint on the final full 256-token page, then runs the model again for the remaining 255 tokens.

With `EXL3_NOVA_INLINE_CHECKPOINT=1`, attention, routed experts and MTP each see a single 32,767-token prefill. Each Gated DeltaProduct layer pauses its own chunk loop at token 32,512. It copies the committed scan row and convolution state to the host before processing the tail. The generator publishes the snapshot under the full page's hash only after all layers, the target pass, MTP and the page updates have finished. The live state stays at 32,767.

With only inline checkpointing enabled, this applies to one fresh text sequence in a single chunk on one SM86 GPU with NemoChonk MTP, a target-only GDN recurrent state, 4,096-row GDN blocks and room for a checkpoint. The pass must cover 8,192 through 32,768 rows and end on a partial page. Other models, embeddings, tensor and pipeline parallelism and deterministic mode keep the usual checkpoint path.

Two independent options extend this to resumed prompts. The [edit checkpoint](EDIT_CHECKPOINT.md) can save a second prefix in a long final chunk. The [short follow-up option](FOLLOWUP.md) saves one prefix on smaller cache hits. Both default to off.

Increasing `EXL3_MOE_CPU_WSLOTS` from four to eight lets the CPU stage more expert weights ahead of GPU work. At 40 MiB per slot, the two GPU rings need 320 MiB more VRAM together. This setting is independent of `EXL3_MOE_CPU_SLOTS`, the CPU job queue.

The separate `EXL3_NOVA_PREFILL_GATE=1` option uses the existing cuBLAS-backed `ext.hgemm` for the router projection. It reads the original FP16 inputs and gate weights directly, accumulating and writing logits in FP32. Expert selection and weighting use the same DS3 kernel. The option targets contiguous 4,096–32,768-row inputs on SM86, 3,072 hidden features, 512 experts in one group and ten selections per token. Short verification batches and deterministic mode retain their existing paths.

The projection changes reduction order. In a separate comparison on identical activations from two 32,512-row passes at 28 layers, 134 of 1,820,672 rows differed in the ordered expert list. Of those, 23 changed the expert set. The maximum absolute logit difference was 0.0000954. The largest FP16 weight difference after matching equal sets by expert was 0.001953125. This check used the original projection to advance both prompts. The impact on complete answers can vary.

## Reproducing the settings

Use the tuned environment from [release validation](VALIDATION.md#throughput-method) in a fresh shell. The two new Python options default to off. The SM86 preset still uses four transfer slots. Add the following overrides before starting inference.

```bash
export EXL3_MOE_CPU_WSLOTS=8 EXL3_NOVA_INLINE_CHECKPOINT=1
# Optional Tensor Core router
export EXL3_NOVA_PREFILL_GATE=1
```

To restore the tuned baseline, unset both new variables, set `EXL3_MOE_CPU_WSLOTS=4` and restart the worker. The existing matching native extension and Nova libraries can be reused.

## Measurement method

The baseline used `nova-dev` at `18bfd12c`. All workers used the same TabbyAPI revision `263a7408`, NemoChonk Nano 95B A7B Preview EXL3 2.12 bpw weights, 262,144-token context, Q4/Q4 target and draft caches, FP32 recurrent state, 32,768-token chunks, one sequence, 11 CPU expert threads and the same saved expert placement and tuning data. Dynamic MTP proposed up to four tokens with confidence 0.35. Hybrid prompt matching was disabled in the main comparison.

We started six independent workers sequentially. Order was baseline, inline with eight slots, inline with eight slots and the Tensor Core router, then the same three settings in reverse. The second launch of each setting reversed prompt order. Each worker processed 4K and 16K warm-ups, four fresh 32K code and code review prompts capped at 192 output tokens and six fresh 512-token coding and prose prompts capped at 256. Requests used greedy decoding. We checked prompt hashes, token counts and zero reuse. Prefill is the median engine input rate. Generation is total output tokens divided by total generation time. Time to first output includes the request and streaming overhead.

The [synthetic benchmark](bench.py) supports `--sizes 32768 --engine-rate` to check a local installation. Its generated text differs from the fixed code and review prompts used here.
