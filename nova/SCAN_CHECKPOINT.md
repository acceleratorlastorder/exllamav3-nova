# Saving a prefix inside the NemoChonk scan

The [short follow-up path](FOLLOWUP.md) splits each recurrent layer at the final reusable page. This experiment lets the SM86 scan itself save that prefix. It also moves the wait for GPU-to-host copies out of the layer loop.

## Try it in a test worker

Start from the [short follow-up setup](FOLLOWUP.md#enable-for-one-worker). The following settings enable the tested path on one SM86 GPU.

```bash
export EXL3_NEMO_GDP=1 EXL3_NEMO_PACK=1 EXL3_NOVA_PREFILL=1
export EXL3_PREFILL_SUB_CHUNK=4096 EXL3_NOVA_INLINE_CHECKPOINT=1
export EXL3_NOVA_SHORT_CHECKPOINT=1 EXL3_NOVA_DEFER_CHECKPOINT=1
```

The last switch defaults to off. Unset it and restart to return to the existing short follow-up path. No native extension rebuild is needed for this change. Triton may compile and tune kernels on first use. The timing comparisons use warmed kernels.

## What the kernels save

The input must meet the short follow-up rules, including an actual prefix hit and a last partial page of 33 to 255 prefill rows. Up to 4,096 rows fit in one GDN block. With FP32 recurrent state and supported projections, the layer runs its input and output projections once.

* The convolution kernel rounds the three history values at the start of the partial page to BF16, matching the normal ring reload. The checkpoint stores the four raw projection rows ending at the boundary. The live ring retains the end of the full pass.
* NemoChonk makes three recurrent updates per token. Each 256-token page spans twelve 64-update tiles. The scan writes its FP32 accumulators just before the first tile of the tail. At a 2,048-token scan boundary, the existing final state already holds the desired values.
* Each layer queues its copies into a temporary pinned CPU buffer on the current CUDA stream. Before publishing, Nova waits for the last copy event on every contributing stream, then copies the completed data into ordinary cache-owned buffers. This takes about 28.1 MiB of temporary pinned RAM for the tested model. The allocation limit is 32 MiB per pass, independent of the persistent host pool. If the allocation fails or exceeds that limit, the standard page split and blocking copies remain in effect.

Larger eligible follow-ups and unsupported projection layouts can still use the deferred copies with the ordinary split. Fresh prompts, speculative decoding and the earlier edit checkpoint keep their original behavior.

## RTX 3090 results

The control was Nova development revision `762ffa1d` with the short option on. Each comparison used four-bit keys and values, FP32 recurrent state, 262,144 context and 32,768-token chunks on NemoChonk Nano 95B A7B EXL3 2.12 bpw. Both configurations started from the same expert placement and used greedy sampling with MTP. Each pair reused 24,576 tokens. Two independent comparisons repeated the same 52 timing prompts with opposite worker launch orders.

| Follow-ups | Pairs | Previous mean | New mean | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Eligible, previous worker first | 34 | 632.3 ms | 601.9 ms | 4.8% |
| Eligible, new worker first | 34 | 636.3 ms | 602.1 ms | 5.4% |
| All eligible | 68 | 634.3 ms | 602.0 ms | 5.1% |
| Eligible within one block | 64 | 584.3 ms | 551.2 ms | 5.7% |
| Original path | 36 | 769.2 ms | 769.5 ms | −0.04% |
| Full mix | 104 | 681.0 ms | 660.0 ms | 3.1% |

The new code reduced the wait in 66 of 68 eligible pairs. The median paired saving was 32.7 ms. The largest relative gain was on 299 to 510 fresh tokens, where mean wait fell from 395.5 to 359.7 ms over 20 pairs. This measures warmed time to first output. The first instrumented call in a separate replay took 11.85 seconds during kernel setup and comparison work.

Brief thermal slowdowns occurred on the GPU. Excluding pairs with a thermal flag within 250 ms of either request left 66 eligible pairs and a 5.1% reduction. The table includes all pairs.

## Numerical checks

The [GPU tests](../tests/generator/test_nova_scan_snapshot.py) compare nine cuts and tail sizes with identical projected tensors. They check the convolution outputs, saved ring, saved FP32 recurrence, final recurrence and scan outputs byte for byte. They also exercise overlapping copies from two streams and reuse of the host buffer.

The full layer can produce different values because a larger matrix multiplication can select different arithmetic. A separate replay used identical input activations and starting states for both paths on 15 follow-ups across 32 recurrent layers. The largest relative L2 differences among 480 comparisons were 0.474% for the saved FP32 state and 0.992% for the output after the boundary. These numbers describe individual layer comparisons. They do not establish identical logits or general task quality.

Both configurations passed 48 of 48 final ID checks and reused the expected prefix on all 154 paired requests. The second comparison also included ten seeded copy tasks with 1,105 to 2,922 new tokens. Every continuation matched the reference exactly for 256 output tokens. The two workers returned identical text on all ten.

## Reproduce

Use the same model, expert placement, context, KV precision and draft settings for both workers. Run first with the short option alone, then add the deferred option and repeat. Reverse launch order for the second comparison. Keep the edit option off throughout.

```bash
python -m pytest -q tests/generator/test_nova_checkpoint.py tests/generator/test_nova_scan_snapshot.py
python -m nova.bench_followup --url "$BASE_URL" --model "$MODEL" --tokenizer "$TOKENIZER" --copy
```

Compare `first_ms` on the matched timing rows. Check the prompt hashes and reuse counts before comparing latencies. The first streamed output can be a reasoning fragment. The exact answer and continuation checks are separate from the timing probes.
