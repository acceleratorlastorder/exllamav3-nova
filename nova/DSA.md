# NemoChonk DSA indexer on the RTX 3090

29 December 2026 · `nova-dev` · NemoChonk Nano 95B A7B Preview EXL3 2.12 bpw

The Lightning Indexer scores earlier tokens so the sparse attention layers can select up to 2,048 positions. These two experiments affect that search. Both are off by default and either works on its own.

**Recommendation.** Keep the original FP16 index and verification schedule for general use. The new kernels reduced isolated scoring time at long context. The original settings still finished the 32K workload fastest. INT8 alone is worth considering when roughly 220 MiB of additional headroom matters.

| Environment variable | Effect when set to `1` |
| --- | --- |
| `EXL3_NOVA_DSA_VERIFY` | In single-sequence CUDA graph verification, load a key tile once for two through five queries. The default index stays FP16. |
| `EXL3_NOVA_DSA_INT8` | Store each normalized 128-value index key as 128 signed bytes and eight FP16 scales. The selected positions can change. |

Set the desired variables before model loading. Unset both and reload to restore the original path. Each format needs its own cache. The activation messages identify the affected layers. Both paths require one visible SM86 CUDA device, NemoChonk's four 128-wide index heads, a 2,048-token budget, and GPU-resident Q4/Q4 KV. Model weights, main K/V data, and recurrent state precision stay the same.

## Implementation

* **Verification.** The new [Triton kernel](../exllamav3/modules/attention_fn/dsa_triton.py) maps a tile to all the queries from one verification step. It packs their heads into a single matrix multiplication and applies the causal bound per row. An explicit PTX `mul.rn.f32` rounds each weighted head score before reduction. This removed the small differences from fused multiply-add in the first prototype. Single-token decode, larger verification windows and multi-job batches keep the original scoring schedule.
* **Storage.** The [cache layer](../exllamav3/cache/qsa.py) keeps each 16-value group's scale in the same row as the signed data. This keeps page moves, partial copies and archival together. The eager and graph paths share the same writer. Short queries unpack in the score kernel. For paged prefill with at least 256 queries and up to 262,144 keys, the indexer gathers and unpacks into temporary FP16 storage once per layer and chunk. This caps the extra buffer at 64 MiB. Longer contexts use inline unpacking.
* **Capacity.** Eight main attention layers and one MTP layer each reserve 270,336 slots for a 262,144-token context. At 256 versus 144 bytes per slot, index storage falls from 594 to 334.125 MiB, saving 259.875 MiB (43.75%). Other allocations, scratch buffers and allocator reuse affect peak device memory.

## Checks

The scoring tests compare shared reads with the original schedule **within each format**. They require identical FP32 scores with shuffled pages, causal masking, multiple tile iterations and a partial final page. The graph tests also cross the dense threshold and a page boundary. The storage tests check the packed bytes against a separate PyTorch implementation and verify format fallback.

The targeted cache, graph, generator, sampler and CPU expert run passed 439 tests. One test required two GPUs and was skipped. A separate CPU-only generator run passed 279 tests. The test selections overlap. Model-dependent generator checks used Muse Glimmer 1.5 30B EXL3 4.0 bpw as the fixture. All server throughput and retrieval measurements below used NemoChonk.

The INT8 comparison used 18 sets of real model tensors, with the last 128 prefill queries from each of nine layers on one synthetic code prompt and one records prompt. There were 32,767 or 65,535 visible keys. For each query we intersected the two sets of 2,048 selected positions. Across 2,304 queries the mean overlap was **99.542%** and the lowest was **98.486%**. About 9.4 positions changed per query on average, up to 31. This measures local routing changes with fixed inputs. It does not measure downstream answer quality.

## Scoring time in microseconds per layer

These are median times from `7ed67fba` on one RTX 3090. Each multi-query result passed a full FP32 score comparison with the corresponding single-row schedule. The queries share the index only during verification.

| Keys | Queries | FP16 | Shared FP16 | INT8 | Shared INT8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,191 | 1 | 4.99 | — | 5.50 | — |
| 8,191 | 5 | 10.04 | 6.27 | 8.96 | 6.40 |
| 32,767 | 1 | 13.82 | — | 8.77 | — |
| 32,767 | 5 | 32.77 | 14.66 | 26.75 | 9.73 |
| 65,535 | 1 | 23.81 | — | 16.13 | — |
| 65,535 | 5 | 63.87 | 25.60 | 50.50 | 17.73 |
| 262,143 | 1 | 82.30 | — | 53.50 | — |
| 262,143 | 5 | 236.67 | 97.28 | 182.72 | 63.62 |

With 32,767 keys, sharing FP16 reads saves about 18 microseconds per layer on a five-query pass. Even across eight trunk layers that adds up to only 0.145 ms in a roughly 15 ms generation round. At 262,143 keys the same estimate rises to 1.12 ms. These estimates cover the score operation alone.

## End-to-end setup

The comparison used `838a8e7e` as the baseline and the new paths in `0087aaa5`. Each configuration had a separate process, one sequence, greedy decoding, the same 8,512 initial GPU expert slots, the same native library, four MTP draft tokens and a 15-token prompt-match window. The [development options](DEVELOPMENT.md) for early prompt matching, 512 MiB of pinned recurrent storage and prompt vocabulary refresh were active throughout. The Q4/Q4 cache, model and expert budget stayed fixed.

Each process warmed up with 4K and 16K prompts. We ran the four 32K CUDA source and review prompts in forward and reverse order in separate processes. Each request used a fresh cache salt, identical prompt bytes and a 192-token output cap. The runs also included a 64K records prompt, four 512-token prompts, and a 32K retrieval question repeated without a cache salt. Only the forward runs included the 261,888-token archive.

### Four code and review prompts at 32K, two runs each

Prefill is the median over eight fresh prompts per configuration. Generation is the sum of output tokens divided by total server generation time. Client time sums the wall times of all eight requests, including prefill and streaming.

| Index and schedule | Prefill tokens/s | Generation tokens/s | Draft tokens accepted / proposed | Client time |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 5,704 | 185.06 | 996 / 1,717 | 55.12 s |
| Shared FP16 | 5,650 | 171.05 | 969 / 1,806 | 56.32 s |
| INT8 | 5,669 | 183.95 | 1,000 / 1,744 | 55.48 s |
| Shared INT8 | 5,645 | 179.02 | 989 / 1,799 | 55.95 s |

Keeping the last three requests of each run to reduce first-use effects gave 191.36, 181.42, 189.16 and 187.01 generated tokens/s in the same order. Shared FP16 accepted a smaller fraction of drafts. The 32K outputs varied even across repeat runs of the baseline. The machine also reported intermittent software thermal slowdown. These figures include all of that variation, so small differences cannot be attributed to the kernel alone.

### Other prompt lengths and memory

| Index and schedule | 512 generation tokens/s | 64K prefill tokens/s | 64K generation tokens/s | Peak GPU memory (MiB) |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 205.90 | 5,769 | 156.73 | 22,636–22,638 |
| Shared FP16 | 208.98 | 5,716 | 151.78 | 22,638 |
| INT8 | 219.74 | 5,739 | 160.67 | 22,416–22,418 |
| Shared INT8 | 199.74 | 5,719 | 154.84 | 22,418 |

There were eight short requests and two 64K requests per configuration. The short requests stayed below the 2,048-token sparse threshold. They illustrate variation in draft acceptance and request history even when the indexer does no scoring. Device memory was sampled every 200 ms during requests. Paired INT8 peaks were **218–222 MiB lower** than the baseline. Peak GPU temperature reached 85 °C. The device reported no hardware thermal slowdown during these samples.

All 16 file-retrieval responses contained the seven correct filenames and IDs in the requested order. Final JSON bytes matched across the eight fresh requests and eight repeats that reused 32,512 prompt tokens. Median client time to first token fell from 5.95 seconds fresh to 0.37 seconds cached across all settings. Total generated lengths ranged from 258 to 413 tokens. These checks cover retrieval and page reuse only. The full quality suite was outside this trial.

### Archive retrieval

All four runs returned byte-identical final JSON with the three correct markers. These rates come directly from server usage. Wall time includes streaming the entire response. The output count includes reasoning.

| Index and schedule | Prefill tokens/s | Generation tokens/s | Output tokens | Wall time |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 4,913 | 159.1 | 171 | 54.73 s |
| Shared FP16 | 4,860 | 155.7 | 171 | 55.38 s |
| INT8 | 4,868 | 160.6 | 171 | 55.18 s |
| Shared INT8 | 4,857 | 171.2 | 201 | 55.46 s |

The fastest generation rate came with the longest response and the longest wall time. One sample per setting is insufficient to establish a long-context throughput gain.

## Reproduction

In a [built Nova checkout](README.md) on an idle RTX 3090, run the following commands.

```sh
python -m nova.bench_dsa
python -m pytest -q tests/cache/test_nova_dsa_int8.py tests/cache/test_qsa_archive_tensors.py tests/modules/test_nemochonk.py
```

The [standalone benchmark](bench_dsa.py) uses synthetic keys and queries, CUDA events and a fixed graph grid sized for 270,336 slots. Each reported time is the median over 20 graph replays of eight scoring calls each. The order alternates. Compilation, index writes, top-k, attention and expert computation are excluded. It checks the shared kernel against the ordinary one before timing each multi-query shape.
