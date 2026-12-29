# Nova release comparison on the RTX 3090

29 December 2026 · NemoChonk Nano 95B A7B Preview · EXL3 2.12 bpw

We compared the previous stable build `e6690986` with `f93f4cd3`. The candidate takes 14 commits through `838a8e7e` and adds a fix for speculative sampling with legacy samplers. The [change list](DEVELOPMENT.md) explains the active fixes and optional features. The DSA indexer experiments and the AVX2 activation packing experiment stay on `nova-dev`.

## What changed for users

Async jobs can cancel between prefill chunks. Sampler errors are isolated to the affected request. A sampler with unknown state processes only the positions the generator consumes. Split-K projections now sum partials in a fixed order after a native rebuild. Other sources of generation variability remain.

The SM86 preset is unchanged. Prompt matching before MTP, prompt vocabulary refresh and pinned checkpoint storage were off for both builds throughout the paired model tests. This comparison measures the default behavior of the changes. See [short prompt results](SHORT_VOCAB.md) for a separate test of vocabulary refresh.

## Test setup

Both builds used the same RTX 3090, Ryzen 9 3900X, 11 CPU expert threads, TabbyAPI revision `263a7408`, saved expert routing data and model weights. Each started in a separate process with one sequence, a 262,144-token window, Q4 keys and values for both caches, FP32 recurrent state, 32,768-token chunks and dynamic four-token MTP. The candidate used a clean build of the native extension and all eight SM86 libraries.

## Answer quality

Each build answered the same 128 scored tasks and 16 separate repeat requests with the tuned Nova settings. Requests used thinking, temperature 1, top-p 0.95, top-k 20, min-p 0 and fixed per-task budgets. Sampling was unseeded. We checked the initial request and token count for each pair. Later workflow turns depend on earlier answers. The score counts each main task once. The repeats measure variation.

The suite combines 64 public questions and 64 local tasks. It measures this model on a particular sample. It is too small to establish statistical equivalence or rank models generally. We excluded the quality run from timing comparisons because part of the baseline run overlapped compilation.

| Task | Stable | Candidate |
| --- | ---: | ---: |
| MMLU-Pro | 34/40 | 33/40 |
| BIG-Bench Hard | 24/24 | 24/24 |
| **Public subtotal** | **58/64** | **57/64** |
| Quantitative reasoning | 4/8 | 5/8 |
| Optimization | 2/8 | 1/8 |
| Program tracing | 3/8 | 2/8 |
| Structured data | 7/8 | 6/8 |
| Coding | 8/8 | 7/8 |
| Simulated tool workflows | 5/8 | 7/8 |
| Visual reasoning | 6/8 | 6/8 |
| Long documents | 7/8 | 7/8 |
| **Local subtotal** | **42/64** | **41/64** |
| **Total** | **100/128** | **98/128** |

No initial prompt tokens were reused. Both builds passed 91 tasks and missed 21. The candidate alone passed seven, and stable alone passed nine. An exact two-sided sign test on the 16 disagreements gives p = 0.804. The observed loss is two points. A single unseeded comparison gives little evidence about its cause.

Every coding task required all 128 hidden checks. Stable passed 1,024 of 1,024 checks and the candidate passed 916. On the timed transfer problem, the candidate's final function always returned an empty route. That result was correct for 20 inputs. On the long document tasks, the candidate returned a wrong total at 24,550 tokens and answered correctly at 196,954 tokens. Stable missed the latter.

Regrading the saved answers, including rerunning the code in isolated containers, reproduced the scores. On the separate repeats, the candidate scored 14/16 and reproduced 16/16 pass or fail decisions. Stable scored 13/16 and reproduced 15/16 decisions. An earlier run with the same stable binaries, settings and test plan scored 106/128. That run is excluded from the table.

### Separate coding diagnostics

We reran all eight programming tasks at temperature zero on fresh tuned workers. Stable passed 8/8 tasks and 1,024/1,024 hidden checks. The candidate passed 6/8 and 775/1,024 checks. Its compression program raised a value error on 127 inputs and gave a wrong result on the other one. Its route program passed seven inputs. Both builds passed all six remaining tasks. The generated source files differed on every pair.

We then checked the route task on new workers with four fresh requests at temperature 1 followed by one at temperature zero. The test cases and budgets stayed fixed. Stable passed two of the first four requests and missed the last one. The candidate passed one of the first four and passed the last one. Both scored 2/5, and both reversed their earlier result at temperature zero. These exploratory checks leave the original scores unchanged. The coding gap warrants further monitoring.

## Throughput method

We used two settings. **Server** reproduces the existing model entry's inference flags. **Tuned** uses [the SM86 preset](sm86.env) plus the earlier Nova optimizations used for the quality run. Both settings use the same model configuration. Each process runs on loopback with its own cache. The served installation stays separate.

<details>
<summary>Inference switches for each setting</summary>

Start each test in a fresh shell with the matching native extension and Nova libraries built. For the server settings, load the preset and remove the seven variables below. The remaining 17 variables matched the model entry.

```bash
source nova/sm86.env
unset EXL3_MOE_CPU_SWAP_INTERVAL EXL3_MOE_CPU_SWAP_MAX
unset EXL3_NEMO_BOUNDARY_SWAP EXL3_NEMO_FUSED_DECODE EXL3_NEMO_RANKED_SWAP
unset EXL3_NOVA_GROUPS EXL3_NOVA_ROWS
```

For tuned, use the full preset with the following additions.

```bash
source nova/sm86.env
export EXL3_MOE_CPU_SLOTS=8 EXL3_MOE_CPU_SWAP_DEBUG=1
export EXL3_NOVA_PREFILL=1 EXL3_NOVA_AVX2=1 EXL3_NOVA_HANDOFF=1
export EXL3_NOVA_BALANCE=1 EXL3_NOVA_GDN5=0 EXL3_NOVA_SCAN=1
export EXL3_NOVA_QKVZ=1 EXL3_NOVA_WORKERS=1 EXL3_NOVA_DRAFT_GRAPH=1
export EXL3_NOVA_SPLITK=1 EXL3_NOVA_GATE=1 EXL3_NOVA_VERIFY=1
```

</details>

For each setting, we started each build twice. Launch order was stable, candidate, candidate, stable for the server settings and the reverse for tuned. The second pair reversed prompt order. After a 4K and a 16K warm-up, each process handled four fresh 32,768-token prompts and six fresh 512-token prompts with greedy decoding. Their respective output caps were 192 and 256 tokens. Prefill is the median reported input rate for the long prompts. Generation is total output tokens divided by total generation seconds within each group. Warm-ups and cache hits are excluded.

## Throughput results

| Setting and measure | Pairs | Stable | Candidate | Change |
| --- | ---: | ---: | ---: | ---: |
| Server · 32K prefill, tokens/s | 8 | 5,176.63 | 5,176.62 | <0.01% |
| Server · 32K generation, tokens/s | 8 | 126.63 | 126.94 | +0.25% |
| Server · 512 generation, tokens/s | 12 | 102.40 | 99.32 | −3.01% |
| Server · total elapsed time, seconds | 20 | 102.53 | 103.61 | +1.05% |
| Tuned · 32K prefill, tokens/s | 8 | 5,669.20 | 5,679.03 | +0.17% |
| Tuned · 32K generation, tokens/s | 8 | 172.58 | 168.61 | −2.31% |
| Tuned · 512 generation, tokens/s | 12 | 162.80 | 163.32 | +0.32% |
| Tuned · total elapsed time, seconds | 20 | 81.15 | 81.33 | +0.22% |

Total elapsed time sums the client request times. Each build generated 4,608 tokens per setting. With the server settings the candidate lost short-prompt throughput in both orders. With tuning the long-prompt difference varied by order. Both tuned builds exceeded 5,500 tokens/s on median prefill.

| Paired generation, tokens/s | First order, stable → candidate | Reversed order, stable → candidate |
| --- | ---: | ---: |
| Server · 32K | 126.11 → 128.43 | 127.15 → 125.49 |
| Server · 512 | 103.64 → 101.99 | 101.19 → 96.79 |
| Tuned · 32K | 176.15 → 166.96 | 169.16 → 170.29 |
| Tuned · 512 | 161.18 → 161.01 | 164.45 → 165.70 |

Open-ended continuations can differ even under greedy decoding. On the tuned 32K requests, stable accepted 877 draft tokens and the candidate accepted 855. That left 659 and 681 verification rounds respectively. Average generation time per round fell from 13.51 to 13.38 ms, but the extra rounds cost more than that saved.

### Cache and exact output checks

Every launch also used a separate 32K code review prompt twice. All 16 final responses contained the seven expected file IDs in order and were byte-identical. The second request reused 32,512 tokens in every launch. Median time to first streamed output with tuning fell from 5.97 s fresh to 0.37 s cached on the candidate.

On [seeded copying](bench_copy.py) both tuned builds matched all 20 expected 256-token continuations exactly. Aggregate generation was 272.92 tokens/s on stable and 270.04 on the candidate. These figures describe copying only.

### GPU observations

We sampled device memory and clock limits every 200 ms during warm-ups, timed requests and the cache check. The copy test ran separately. The GPU reported intermittent thermal and power limits, so small differences should be interpreted cautiously.

| Setting | Peak MiB | Peak °C | Software thermal samples | Hardware thermal samples | Power limit samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Server · stable | 22,416 | 82 | 13/742 | 0/742 | 469/742 |
| Server · candidate | 22,416 | 81 | 19/744 | 0/744 | 478/744 |
| Tuned · stable | 22,564 | 83 | 19/611 | 0/611 | 557/611 |
| Tuned · candidate | 22,562 | 83 | 21/609 | 3/609 | 564/609 |

## Regression tests

The candidate passed all 272 bitwise Split-K comparisons and the Nova kernel checks, including draft graph replay, CPU handoff and expert routing. The targeted Python suite passed 523 tests. One test required two GPUs and was skipped. A separate CPU-only generator run passed 293 tests, some of which overlap the targeted suite.

## Decision

Promote the selected changes for their handling of sampler state, cancellation and ordered reductions. Retain the existing defaults. The measurements show roughly unchanged prefill, a small increase in total request time and lower coding scores in the two initial runs. They provide no evidence of a general speed or quality gain. Users sensitive to short-request speed or coding performance can compare against `e6690986` with its matching native extension.
