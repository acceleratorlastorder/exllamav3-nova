# Short follow-ups on NemoChonk

After a prefix hit, Nova usually stops at the final complete page, saves the recurrent state, then sends the partial page through the whole model. This option splits only the Gated DeltaNet scan there. Attention, experts and the MTP draft model process the new prompt rows in one pass. The saved state still covers exactly the last complete page.

## Enable for one worker

Use the [single-pass prefill settings](PREFILL.md#reproducing-the-settings) and set both options before starting the worker.

```bash
export EXL3_NOVA_INLINE_CHECKPOINT=1
export EXL3_NOVA_SHORT_CHECKPOINT=1
```

The short option defaults to off. Unset it and restart the worker to restore the previous behavior. The [edit option](EDIT_CHECKPOINT.md) is independent. Short turns save one state even when both options are enabled. The optional [scan checkpoint](SCAN_CHECKPOINT.md) also shares the recurrent projections and delays the host wait. It can change rounding.

## When it runs

The worker must have a cached prefix that ends exactly at the start of the final prefill pass. A fresh prompt with a short last chunk takes the original path. The usual inline requirements apply, including one text sequence, NemoChonk with MTP on one SM86 GPU, a settled target state, room for a checkpoint and 4,096-row GDN sub-chunks.

Subtract one from the uncached token count to get the prefill rows. MTP needs that final token for generation. The pass must cover at least one full 256-token page and end with 33 to 255 additional rows. The total must stay below 8,192 rows. Very small tails retain the standard small-row kernels. A trial that also split tails of one and sixteen rows added about one and two seconds respectively on first use.

For example, 756 new tokens after a 24,576-token hit give 755 prefill rows. The scan saves the state at 25,088, then processes the remaining 243 rows. An identical repeat can reuse 25,088 tokens. Changing an earlier token invalidates that state through the normal page hashes.

## Measured latency

An RTX 3090 ran NemoChonk Nano 95B A7B EXL3 2.12 bpw with Q4/Q4 KV, FP32 recurrent state, 262,144 context, 32,768-token chunks and greedy sampling. Each comparison reused the same synthetic 24,576-token prefix, with inline checkpointing on and the earlier edit option off. The two comparisons used opposite worker launch orders. Times are means to the first streamed output, including reasoning.

| Follow-ups | Matched pairs | Standard | Short option | Wait saved |
| --- | ---: | ---: | ---: | ---: |
| Eligible, short option first | 34 | 748.4 ms | 633.8 ms | 15.3% |
| Eligible, standard first | 34 | 751.4 ms | 630.9 ms | 16.0% |
| All eligible | 68 | 749.9 ms | 632.4 ms | 15.7% |
| Original path | 36 | 769.8 ms | 769.8 ms | <0.1% |
| Full mix | 104 | 756.8 ms | 679.9 ms | 10.2% |

All 68 eligible pairs improved. The median paired saving was 120 ms. These measurements repeat 52 distinct prompts across two comparisons. The result depends on the mix of prefix hits and tail lengths. It does not measure fresh prefill throughput or sustained generation.

Both configurations returned the correct final ID on all 48 graded requests and reused the expected prefix in all 154 requests. The GPU reported brief software thermal slowdowns. Excluding pairs with a thermal flag within 250 ms of either request left 67 eligible pairs and the same 15.7% mean reduction.

## Reproduce

Run the [benchmark](bench_followup.py) from the repository root against a private loopback TabbyAPI worker with the NemoChonk template and enough cache for the test. The URL must end in `/v1`. Start with only the inline option, repeat with the short option as well, then reverse worker order. Keep weights, expert placement, cache, draft settings and warm-up the same.

```bash
python -m nova.bench_followup --url "$BASE_URL" --model "$MODEL" --tokenizer "$TOKENIZER"
```

The benchmark primes a 24,576-token prefix and measures 26 sizes in shuffled then reversed order, with a different ticket each time. Timing probes stop after eight output tokens and have no answer score. Six additional ticket lookups and their repeats require the exact parcel ID. Three four-request conversations switch the selected customer immediately before, at or after a checkpoint. Only the final answer counts. The benchmark fails on a wrong answer or a different reuse count.

Match rows by sequence, rendered prompt hash and cached tokens. Compare `first_ms` on the 52 timing rows. It includes the first reasoning fragment if the model emits one. The remaining rows test correctness and reuse. They are excluded from the latency average.

Add `--copy` to prime a separate archive and check ten 256-token continuations with the same [seeded copy tasks](bench_copy.py). The prompt includes the beginning of the answer. A response passes if it emits all 256 tokens and matches the reference continuation exactly, including whitespace.
