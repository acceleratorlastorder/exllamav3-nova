# Nova EXL3 results and roadmap

[Build, test and runtime guide](README.md)

The first Nova revision keeps upstream ExLlamaV3 v1.7.6 as its parent. The tags `nova-v1.7.6-sm86` and `nova-v1.7.6-adaptive` mark the original SM86 port and the optional draft controller. The release tag `nova-v1.7.6.1` adds the experiments below. They are all off by default, including after sourcing `nova/sm86.env`.

## What changed

| Feature | Switch | Recommendation |
| --- | --- | --- |
| Short prefill scheduling | `EXL3_NOVA_PREFILL=1` | Test first for short prompts and long conversations with cached prefixes. |
| Multi-token CUDA routing | `EXL3_NOVA_ROUTER=1` | Keep optional. The projection improved in isolation. Overall generation throughput barely changed. |
| Additional MTP checkpoint | `EXL3_NOVA_MTP_BOUNDARY=1` | Useful for repeated long prompts exactly one token past a page boundary. Budget another checkpoint and a slower first pass. |

## Short prefill

The reference run used one RTX 3090, NemoChonk Nano 95B A7B EXL3 2.12 bpw, Q4/Q4 KV and the [listed runtime settings](README.md#runtime). Both sides used Nova and the same native extension. The baseline used the bandwidth probe's threshold of 15 hits. The candidate capped that threshold according to the row count of each forward pass.

Each row reports median engine prefill time. After an exploratory sweep, 34 matched prompt pairs were run with separate cache salts and zero prompt reuse. A third experimental CPU-tail mode entered the balanced permutations at short lengths. Prompt hashes and counts matched across each set. The output limit was two tokens through 4096, then 96 at 32768. Times were reconstructed from server token rates with roughly 10 ms resolution.

| Input tokens | Pairs | Baseline | Scheduler | Less time |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 6 | 190 ms | 130 ms | 32% |
| 128 | 6 | 260 ms | 190 ms | 27% |
| 256 | 6 | 330 ms | 230 ms | 30% |
| 512 | 6 | 630 ms | 470 ms | 25% |
| 1024 | 6 | 750 ms | 625 ms | 17% |
| 4096 | 2 | 1315 ms | 1160 ms | 12% |
| 32768 | 2 | 6275 ms | 6160 ms | 2% |

The last two rows are preliminary. The large prefill pass keeps the probe threshold. A final pass with fewer rows can still benefit. The scheduler changes where some expert computations run and floating-point rounding can change.

## Six repeated 32K prompts

Four code prompts and two reviews were each primed once and replayed in all three modes, rotating the order through all six permutations. Each replay reused 32512 of 32768 tokens. Temperature was zero, the output limit was 192 and the reasoning budget was 64. The first output event can include reasoning. Rates below are medians of the server's completion rates and depend on accepted drafts and the actual generated text.

| Mode | Time to first output | Generation |
| --- | ---: | ---: |
| Nova baseline | 525 ms | 188.4 tokens/s |
| Scheduler | 403 ms | 192.7 tokens/s |
| Scheduler and CUDA routing | 398 ms | 193.3 tokens/s |

The scheduler cut first-output latency by 23%. Differences in generation are too small to establish a repeatable gain here. At four rows the standalone CUDA gate took about 7–8 microseconds versus 23–25 for the PyTorch projection and 10–12 for a new warp-only implementation. The included CUDA path reuses the existing kernel. In the synthetic 2–16 row test its selected expert IDs and weights matched sequential single-row routing exactly.

## Recurrent cache and MTP

MTP holds back the last two input tokens from full-page reuse. On a prompt with 256 times an integer plus one tokens, the last complete page can have an unusable checkpoint for an identical replay. The experiment saves both that checkpoint and the preceding eligible one. It keeps the existing page hashes, salt isolation and MTP carry calculation.

Each pair below used the scheduler and CUDA routing. The only variable was the extra checkpoint. Two prompt variants were run with reversed order. These are median client wall times for a short exact-answer request, including generation. Each first request used a fresh salt, then the same request was repeated with that salt.

| Tokens | Reused before / after | First request before / after | Repeat before / after |
| ---: | ---: | ---: | ---: |
| 513 | 0 / 256 | 414 / 551 ms | 385 / 302 ms |
| 4097 | 0 / 3840 | 1061 / 1235 ms | 1000 / 319 ms |
| 32769 | 0 / 32512 | 5914 / 6162 ms | 5902 / 309 ms |

The 32,769-token replay result applies to this boundary and exact prompt reuse. For controls at 257, 512 and 514 tokens, cached counts were unchanged at 0, 256 and 512 respectively. All 36 requests returned the expected digits. A 513-token prompt with only one replay cost more in total.

## Validation and remaining work

The isolated model run with the scheduler and CUDA router passed text, image, two-turn cache reuse, streamed tool arguments, a follow-up using the tool result and retrieval of three exact markers at both 32768 and 261888 fresh tokens. The long run measured 4648 prefill tokens/s in one sample. These are functional checks. A quality evaluation on mixed prompts is still needed before changing defaults.

| Branch | Finding or next check |
| --- | --- |
| `experiment/dense-tail` | The direct CPU path tied or lost to the simpler scheduler at the tested lengths. Leave it separate. |
| `experiment/router` | The custom warp reduction lost to the native projection. Keep it as a kernel benchmark. |
| `experiment/mtp-boundary` | Included in this release as an option. Measure eviction pressure on long multi-turn sessions before considering a default. |
| `experiment/expert-history` | Unit tests cover decay, placement changes and profile isolation. Compare CPU hits, swap traffic and generation latency on alternating coding and prose sessions. |
| `experiment/split-k` | Standalone SM86 CUDA checks passed for every last-block position at 2–32 slices and 64 repeat launches at each of seven split counts. Rebuild the native extension separately and measure complete model reproducibility and speed. |

The next cache step is to evaluate partial-page reuse only when target state, draft state, hidden carry and KV all agree at the same position. Keep the salted full-page implementation as the reference. Measure fresh and cached latency separately and track both the median and slowest requests.

## Sharing the source

Keep generated libraries, model files, prompts, API configuration, raw results, host-specific performance caches and local Git hooks out of a published source release. The aggregate measurements above are sufficient to review these experiments. The full upstream history and license remain intact.
