# Direct activation packing for CPU experts

This experiment removes an extra shuffle and copy from the CPU expert kernel on the AVX2 split-K tier. **Leave it off for daily use.** Identical replay work ran 1.75% faster, but ordinary generation lost 2.27% across 24 request pairs. The switch is off by default.

## NemoChonk results

The test used an RTX 3090, a Ryzen 9 3900X with 11 expert workers and NemoChonk Nano 95B A7B EXL3 2.12 bpw with Q4/Q4 KV. Each launch loaded the same saved expert placement and tuning data. The existing AVX2 kernel, repeated expert scheduling, CUDA handoff, four-token MTP window, 15-token prompt copying and prompt vocabulary refresh were enabled. Both DSA experiments were off. Both sides used the same rebuilt extension with only the new packing switch toggled.

| Generation workload | Pairs | Previous tokens/s | Direct tokens/s | Change | Direct faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh 32,768-token inputs | 12 | 185.36 | 175.08 | −5.55% | 0/12 |
| Fresh 512-token inputs | 12 | 191.76 | 192.60 | +0.44% | 7/12 |
| All ordinary requests | 24 | 188.96 | 184.68 | −2.27% | 7/24 |
| Matched 32,768-token inputs | 4 | 210.55 | 214.05 | +1.66% | 4/4 |
| Matched 512-token inputs | 12 | 180.45 | 183.64 | +1.77% | 9/12 |
| All matched requests | 16 | 186.63 | 189.89 | +1.75% | 13/16 |

Each rate divides total completion tokens by total generation time. Input bytes and token budgets matched within each pair. These are repeated prompts on one machine. Switch order for the three ordinary pairs of launches was off/on, on/off, off/on. The middle pair used the reverse prompt order.

* **Ordinary generation** used greedy sampling. Each launch ran four long prompts capped at 192 output tokens and four short prompts capped at 256. The long requests needed 797 verification rounds before and 828 with direct packing. Short requests used 1,173 and 1,142 respectively. Both settings generated 5,376 tokens in 1,970 rounds overall, with 6,121 and 6,216 proposed tokens. Draft acceptance moved from 55.64% to 54.79%. Outputs and routing varied across runs, including runs of the same setting.
* **Prefill and caching** stayed close. Median fresh 32K prefill was 5,649.7 and 5,659.4 tokens/s. In a separate review task all six launches returned the exact seven requested IDs from a fresh 32K prompt and on a repeat with 32,512 cached tokens. This checks one answer format and cache reuse.
* **Matched timing** used two long and six short requests capped at 320 output tokens. The first launch recorded draft tokens, prompt-copy decisions, acceptances and outputs for every round. Only the last two launch pairs compare replay against replay. Both settings executed the draft and target passes with the same schedule and forced token choices. All 1,952 rounds and 4,998 output tokens per setting matched. The gain was 1.12% with direct packing first and 2.39% with it second. Replay measures timing only. Expert placement can still evolve independently.
* **GPU conditions** varied. Software thermal slowdown was active in 11 of 564 ordinary GPU samples before and 13 of 569 with direct packing. During the matched comparison the counts were 2 of 300 and 0 of 298. No hardware thermal slowdown was sampled. Power limiting was frequent in both settings. Peak observed memory was 22,638 MiB.

## CPU measurements

The fixed CPU workload used the same 1,978 nonempty assignment patterns as the [worker study](WORKERS.md). Seeded inputs and 128 synthetic experts reproduced the row counts and expert reuse patterns. Each fresh process warmed up once and timed three passes with 11 workers. The four launch pairs ran off/on, on/off, on/off, off/on. Every pass produced the same output digest as the previous native binary.

| CPU time per expert job | Previous | Direct | Mean change |
| --- | ---: | ---: | ---: |
| All 23,736 calls per setting | 197.92 µs | 188.17 µs | −4.93% |
| Unique routes | 162.61 µs | 153.41 µs | −5.66% |
| Repeated experts | 270.55 µs | 259.67 µs | −4.02% |

Mean job time fell in all four pairs, by 7.61%, 3.89%, 4.23% and 3.86%. The 95th percentile across all calls fell from 414.02 to 392.78 µs. The separate built-in tier benchmark below measured a smaller gain, from 19.858 to 20.037 GB/s (+0.90%) on AVX2 split-K. The ordinary AVX2 control changed by −0.07%.

## Where the GPU waited

Four separate Nsight Systems captures replayed the same review request in off, on, on, off order. Each covered the same 48 interior verification rounds with two to five rows and 28 layers using CPU experts. Trace overhead is excluded from the generation measurements above.

The collection gap runs from the end of the preceding projection to the start of the kernel that adds the CPU result on the same CUDA stream. The host had already submitted 5,375 of the 5,376 collection calls by the end of the projection. The worker timestamps place most of the gap before CPU completion. The CPU and GPU clock alignment interval was at most 5.8 µs wide.

| Mean per verification round across 28 layers | Previous | Direct |
| --- | ---: | ---: |
| Total collection gap | 0.963 ms | 1.131 ms |
| Estimated time awaiting CPU completion | 0.824 ms | 0.988 ms |
| Remaining interval | 0.139 ms | 0.143 ms |

The gap grew in both pairs. Only 1,228 of the 2,688 paired layer calls had the same nonempty distribution of rows per CPU expert. In this subset the gap grew from 31.28 to 35.38 µs per call. Matching counts still allows different expert identities and memory accesses. These captures and the unprofiled replay disagree on the direction of the change, which limits how well the trace predicts generation speed.

## Build and check

Follow the [native extension build](README.md#optional-avx2-expert-kernel-on-linux) from this checkout. Use the same rebuilt extension for the server and the CPU worker. The companion CUDA library needs no changes for this experiment.

```bash
python3 nova/checks/check_avx2.py --pairs --benchmark
EXL3_NOVA_PAIRS=1 python3 nova/checks/check_workers.py
```

The first command compares full CPU output bytes in separate processes with wide rows enabled and disabled. It tests the existing Nova kernel, the new switch by itself and both switches together against the original implementation. The throughput probe keeps the Nova kernel enabled and alternates the new switch. The second command exercises the [repeated expert scheduler](WORKERS.md). All 2,160 comparisons in the first check and 898 in the second passed bitwise.

The [CUDA handoff check](checks/check_handoff.py) passed 1,692 jobs in each mode, including alternating streams, empty jobs and sequence wrap. The selected regression suite passed 512 tests. One test required a second GPU and was skipped.

To try this on a worker, set both variables before startup.

```bash
export EXL3_NOVA_AVX2=1
export EXL3_NOVA_PAIRS=1
```

Check for `avx2-splitk` on the worker line. The first eligible call logs `direct activation pairs` once per process. Tier calibration can also emit this message. To restore the previous activation layout, unset `EXL3_NOVA_PAIRS` and restart the worker.

## How it works

The [AVX2 kernel](AVX2.md) uses pairs of signed 16-bit activations in the order `[2, 0, 3, 1]` for each group of four. Previously, each invocation shuffled the adjacent pairs for its slice of the inner dimension into a stack buffer. Several output column groups can consume the same input.

The original [quantizer](../exllamav3/exllamav3_ext/cpu/moe_mul1_prep.cpp) in this experiment gathered the low halfwords of eight rounded integers in dot product order. The [newer AVX2 path](QUANTIZE.md) packs sixteen values at a time and preserves both layouts. Both parts of a wide row use the same order. The [dot product](../exllamav3/exllamav3_ext/cpu/moe_mul1_avx2.cpp) reads the direct buffer without a copy, retaining the same integer arithmetic, correction, reduction order and worker synchronization. In the original GCC 13 build the one- through four-row kernels reserved 8, 16, 24 and 32 KiB less stack respectively.

Both stages use a [shared eligibility check](../exllamav3/exllamav3_ext/cpu/moe_mul1_common.h). It requires x86-64 Linux with GCC or Clang, the AVX2 split-K tier and a swizzled two-bit integer matrix of size 768 × 4096 or 4096 × 768. Other tiers, fractional weights, unpacked matrices and other shapes keep their original layout. Weights, routing, attention and KV precision are unchanged.
