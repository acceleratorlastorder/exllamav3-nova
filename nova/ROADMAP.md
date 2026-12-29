# Nova EXL3 results and roadmap

[Build, test and runtime guide](README.md)

The first Nova revision keeps upstream ExLlamaV3 v1.7.6 as its parent. The tags `nova-v1.7.6-sm86` and `nova-v1.7.6-adaptive` mark the original SM86 port and the optional draft controller. The experiments introduced at `nova-v1.7.6.1` include short-pass scheduling, multi-token routing and an MTP cache boundary. The tag `nova-v1.7.6.2` extends the prefill option to long prompts. They are all off by default, including after sourcing `nova/sm86.env`.

## What changed

| Feature | Switch | Recommendation |
| --- | --- | --- |
| Prefill | `EXL3_NOVA_PREFILL=1` | Includes short-pass scheduling, fused GDP input processing and transfer ordering for long prompts. |
| Multi-token CUDA routing | `EXL3_NOVA_ROUTER=1` | Keep optional. The projection improved in isolation. Overall generation throughput barely changed. |
| Additional MTP checkpoint | `EXL3_NOVA_MTP_BOUNDARY=1` | Useful for repeated long prompts exactly one token past a page boundary. Budget another checkpoint and a slower first pass. |
| [Long-run expert placement](PLACEMENT.md) | `EXL3_NOVA_LONG_RUN=1` | Keep off by default. On NemoChonk, fewer expert transfers did not consistently reduce total request time. |
| [Verification graphs](VERIFY.md) | `EXL3_NOVA_VERIFY=1` | Optional on SM86. Generation improved 7.6% in 24 ordinary request pairs and 6.2% in 44 matched replays. Peak VRAM increased by 82–86 MiB in replay. |
| [Two-bit expert projections](EXPERTS.md) | Included in verification graphs | Four-token verification took 5.7% less time across 826 rounds. Generation rose 3.2% in 44 matched replays against the previous graph implementation. Set `EXL3_NOVA_VERIFY_MOE=0` to compare with the original kernels. |
| [GPU allocation by layer](HANDOFF.md) | `EXL3_NOVA_BALANCE=1` | Optional with verification. Matched generation improved 1.8%. Ordinary throughput rose 0.9% overall, with opposite results in the two run orders. Budget an extra 80 MiB on the tested split. |
| [AVX2 CPU experts](AVX2.md) | `EXL3_NOVA_AVX2=1` | Requires a native rebuild. Split-K throughput improved 8.9%, matched generation changed +0.9% and ordinary generation changed +3.1%. |
| [Revised SM86 expert kernels](GPU.md) | Included in verification graphs | GPU projections took 10.7% less time across 28 layers. Matched generation changed +0.34%, ordinary generation +1.51% and 20 extra prompts +0.50%. The wait before collecting CPU results varied between traces. |
| [CPU and GPU handoff](SIGNAL.md) | `EXL3_NOVA_HANDOFF=1` | Requires a native rebuild. CUDA stream flag calls fell 73.6%. Matched generation changed +0.29% and ordinary generation changed +1.80%. Off by default. |
| [Calibrated placement](TAIL.md) | `EXL3_NOVA_BALANCE=tail` | Experimental, off by default. The gap result reversed with run order. Compared with frequency placement, generation changed -0.24% on matched replay, +0.42% on ordinary requests and -2.61% on the extra 20 prompts. |
| [Five-row Gated DeltaNet](GDN5.md) | `EXL3_NOVA_GDN5=1` | Optional native SM86 kernel. Four-draft target time fell 2.76%. Generation changed +0.49% on matched replay, +0.02% on ordinary requests and -1.05% on 20 extra prompts. |
| [Compact recurrent scan](SCAN.md) | `EXL3_NOVA_SCAN=1` | Optional native SM86 kernel. Scan and copy time fell 68.0%. Generation changed +2.56% on 44 matched replays and +2.25% on 64 ordinary requests. |
| [Direct QKVZ projection](QKVZ.md) | `EXL3_NOVA_QKVZ=1` | Optional native SM86 kernel. GPU time for projection and expansion changed -8.5% at one to three drafts. Generation changed +0.99% in 44 fixed replays and +0.53% in 64 ordinary pairs. |
| [CPU scheduling for repeated experts](WORKERS.md) | `EXL3_NOVA_WORKERS=1` | Optional on 11 AVX2 workers. The gap before GPU collection fell 13.8% in a mixed code trace. Generation changed +0.22% in 44 fixed replays and +0.11% in 64 ordinary pairs. |
| [CUDA graphs for MTP drafting](DRAFT.md) | `EXL3_NOVA_DRAFT_GRAPH=1` | Optional on SM86 for one GPU draft block. Draft time fell 16.6% in 6,619 matched rounds. Generation changed +1.67% on replay and +0.90% in 64 ordinary pairs. |
| [Short split-K projections](SPLITK.md) | `EXL3_NOVA_SPLITK=1` | Optional on SM86 for selected 2–5 row EXL3 products. Target and sampling time changed -1.53% on replay. Generation changed +1.46% with fixed work and +2.02% on ordinary requests. |
| [FP32 verification gate](GATE.md) | `EXL3_NOVA_GATE=1` | Optional on SM86 with verification graphs. Gate projection time changed -56.92% across 28 layers. Generation changed +2.06% with fixed work and +2.14% on ordinary requests. |

## Fresh 32K prefill

On one RTX 3090, the new build processed each of 12 fresh 32768-token inputs at more than 5500 tokens/s. The median was **5645 tokens/s**, up 5.6% from 5346. Median time saved across matched pairs was 330 ms. The [runtime settings](README.md#prefill-on-the-rtx-3090) use the same 2.12 bpw NemoChonk checkpoint, a 262144-token context, Q4/Q4 KV, FP32 recurrent state and the same 4/15 MTP configuration.

| Metric | Prior Nova | New Nova |
| --- | ---: | ---: |
| Median prefill, forward order | 5394 tokens/s | 5650 tokens/s |
| Median prefill, reverse order | 5298 tokens/s | 5635 tokens/s |
| Prefill range | 5277–5425 tokens/s | 5601–5689 tokens/s |
| Median engine prefill time | 6.130 s | 5.805 s |
| Median time to first streamed output | 6.272 s | 5.939 s |
| Median total request time | 7.777 s | 7.470 s |
| Median generation | 166.5 tokens/s | 160.9 tokens/s |
| Total output tokens divided by total generation time | 160.8 tokens/s | 158.5 tokens/s |

Four code prompts and two code reviews ran in forward and reverse order, with a new cache salt on every request. The comparison order was prior then new, followed by new then prior. Prompt hashes, counts, and zero cached tokens were checked for all 12 pairs. Each server used the same initial placement data and tuning cache, with 4096- and 16384-token warmups. Single-sequence sampled output was capped at 256 tokens, with temperature 1, top-p 1, top-k 0 and min-p 0.005. Engine prompt time has roughly 10 ms resolution. The first streamed output may contain reasoning.

The prior build used `nova-v1.7.6.1` with `EXL3_NOVA_PREFILL=1` and four CPU job slots. The new build kept this switch on and used eight CPU job slots. Both kept four GPU weight transfer slots. The combined improvement includes three changes.

* A Triton kernel reads separate Q, K and V projections and combines the convolution, activation, compact layout and Q/K normalization. The saved convolution ring is updated separately to avoid races. With 4096 rows, the isolated input processing time fell from about 1.02 ms to 0.38 ms in a synthetic test.
* The resident experts' small routing tables enter the transfer queue before large weight copies on eligible passes. The copy stream can still run during the resident expert matrix products.
* Eight 64-row CPU slots let more work proceed before the GPU has to wait for a reused slot. In one trace, 11 of 28 routed layers exceeded the previous capacity of 256 rows.

Generation varied with the sampled text. The new build produced 3058 tokens in 19.29 s, versus 3072 in 19.10 s. Estimated time per verification round fell from 17.56 to 17.25 ms, while output tokens per round fell from 2.82 to 2.74. These data do not establish a generation speedup. Both builds briefly reported software thermal slowdown. The 32K runs peaked at 82°C. Tuning and profiler requests are excluded from the paired results.

The new build passed exact three-marker retrieval at 32768 and 261888 fresh tokens, image and text checks, two-turn reuse of 8192 tokens, streamed tool arguments and exact tool-result recall. The single 261888-token prompt measured **4880 tokens/s**. The kernel tests compare every BF16 output and the entire convolution ring bit for bit. The checks do not measure general model quality.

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

For `nova-v1.7.6.1`, the isolated model run with the scheduler and CUDA router passed text, image, two-turn cache reuse, streamed tool arguments, a follow-up using the tool result and retrieval of three exact markers at both 32768 and 261888 fresh tokens. The long run measured 4648 prefill tokens/s in one sample. These are functional checks. A quality evaluation on mixed prompts is still needed before changing defaults.

| Branch | Finding or next check |
| --- | --- |
| `experiment/dense-tail` | The direct CPU path tied or lost to the simpler scheduler at the tested lengths. Leave it separate. |
| `experiment/router` | The custom warp reduction lost to the native projection. Keep it as a kernel benchmark. |
| `experiment/mtp-boundary` | Included in this release as an option. Measure eviction pressure on long multi-turn sessions before considering a default. |
| `experiment/expert-history` | The session-only prototype was compared in [routing replays](PLACEMENT.md). The separate long-run policy is available with an explicit opt-in. |
| `experiment/split-k` | Standalone SM86 CUDA checks passed for every last-block position at 2–32 slices and 64 repeat launches at each of seven split counts. Rebuild the native extension separately and measure complete model reproducibility and speed. |

The next cache step is to evaluate partial-page reuse only when target state, draft state, hidden carry and KV all agree at the same position. Keep the salted full-page implementation as the reference. Measure fresh and cached latency separately and track both the median and slowest requests.

## Sharing the source

Keep generated libraries, model files, prompts, API configuration, raw results, host-specific performance caches and local Git hooks out of a published source release. The aggregate measurements above are sufficient to review these experiments. The full upstream history and license remain intact.
