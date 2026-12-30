# Reusing a prefix after a late edit

NemoChonk needs the recurrent state and the KV pages for the same prefix. A change just before the last complete page can leave a long stretch of matching KV pages without a usable state. This experiment saves a second state while the final prefill chunk is already running.

## Enable for one worker

Start with the [single-pass prefill setup](PREFILL.md#reproducing-the-settings). Set both options before launching the worker.

```bash
export EXL3_NOVA_INLINE_CHECKPOINT=1
export EXL3_NOVA_EDIT_CHECKPOINT=1
```

The edit option is off by default. Unset it and start a new worker to restore the original inline behavior. The options leave model weights, sampling, draft verification and the size of the host cache unchanged.

## Which edits benefit

The second snapshot sits at the last completed 4,096-row scan boundary strictly before the final full page. Rows are relative to the start of the current chunk. The saved state and page hash use absolute positions. For example, a follow-up that starts at 25,088 can save the state after 12,288 additional rows at position 37,376.

| Prompt tokens | Final chunk starts at | Earlier prefix | Final prefix |
| ---: | ---: | ---: | ---: |
| 25,247 | 0 | 24,576 | 25,088 |
| 32,768 | 0 | 28,672 | 32,512 |
| 39,141 | 25,088 | 37,376 | 38,912 |
| 49,152 | 32,768 | 45,056 | 48,896 |
| 98,304 | 65,536 | 94,208 | 98,048 |

For the first row, a change at zero-based token 24,576 leaves 24,576 tokens reusable. A change at 24,575 invalidates that state. An identical repeat still uses 25,088 tokens. Ordinary page matching, cache salts and eviction determine what remains available.

The experiment supports a single text sequence on one SM86 GPU with NemoChonk MTP and the standard 4,096-row GDN sub-chunks. The final pass must span 8,192 to 32,768 rows, end with a partial page and have a settled target-only recurrent state. The earlier boundary must be at least 8,192 rows into that pass. Long prompts and resumed turns can qualify even when the total context exceeds 32K.

Each extra state costs about 28.1 MiB of host memory on the tested 32-layer GDN configuration with FP32 recurrent state. Nova skips it when the state is present, the disk tier is active or the cache lacks room for both snapshots. The extra copies can cost time on fresh requests and use space that would otherwise be available to later turns.

The separate [short follow-up option](FOLLOWUP.md) can save a single prefix on smaller cache hits. Enabling the edit option alone leaves those turns unchanged.

## Reproduce

Run [the benchmark](bench_edit.py) from the repository root against an isolated loopback TabbyAPI worker using the NemoChonk chat template and a 32,768-token chunk size. Supply the API base URL ending in `/v1`, model ID and tokenizer JSON path.

```bash
python -m nova.bench_edit --url "$BASE_URL" --model "$MODEL" --tokenizer "$TOKENIZER"
```

Run once with only inline checkpointing and once with both options, starting with the same expert placement. The benchmark sends a fresh request, an identical repeat, a changed customer selection and a repeat of that change. It also exercises short and long second turns using a fixed prior answer. Each series uses a new cache salt. Use `--sizes 25247 --no-conversation` for the short version.

Each JSON line records the rendered prompt hash, input length, cached tokens, time to first streamed output, client time, completion length and whether the final ID was correct. Times are in milliseconds. The first streamed output may be a reasoning token. Only the final answer counts for the ID check. Compare rows with matching hashes and check the reuse counts before interpreting timings.
