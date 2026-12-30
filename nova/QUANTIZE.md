# Preparing sixteen AVX2 activations per step

The [CPU quantizer](../exllamav3/exllamav3_ext/cpu/moe_mul1_prep.cpp) now packs sixteen inputs at a time on the two swizzled integer projections used by NemoChonk. On a Ryzen 9 3900X the median time for 1,978 jobs with 11 workers fell **1.54%**. Matched generation changed by +0.19% and ordinary generation by −1.25%. The direction varied with launch order. The evidence supports faster CPU preparation and leaves the effect on generation uncertain.

## Scope

[Build the native extension](README.md#optional-avx2-expert-kernel-on-linux) and use the existing `EXL3_NOVA_AVX2=1` setting. It remains off by default. The eligible matrices have 2-bit integer weights, K × N of 768 × 4096 or 4096 × 768 and a paired activation buffer. Standard AVX2 and AVX2 split-K use adjacent pairs. The separate [direct packing option](ACTIVATIONS.md) retains its original order on split-K. It stayed off for this comparison.

## Instructions

* Four independent maxima replace a single chain. Clearing the sign bit lets `VPMAXSD` order the magnitudes of finite FP32 inputs. Non-finite values and subnormal maxima fall back to the previous reduction.
* The floating-point scale, multiply and conversion to signed integers are unchanged. `VPACKSSDW` combines two sets of eight rounded integers. Saturation to a signed word before clamping preserves the result because both target intervals fit inside a signed word.
* Wide activation rows split each rounded value into a high part and a signed remainder. The largest intermediate magnitude is 16,256 + 64. A lane adds at most 256 values with magnitude at most 127, bounding its sum to ±32,512. `VPMADDWD` with a vector of ones widens the horizontal sum.
* `VPERMQ` restores the original group order. Only the optional direct layout also needs a byte shuffle. The quantized weights and cache format stay the same.

## CPU comparison

The reference was the existing Nova AVX2 implementation at `48ba48f4`. Both native builds used GCC 13 with identical compilation flags. Only the activation preparation object changed. The comparison used 128 seeded synthetic experts and the same [recorded routing patterns](WORKERS.md) with dynamic scheduling. Each fresh process warmed once and timed three passes. Four launch pairs ran in AB, BA, BA, AB order. All 24 passes had the same output digest.

| CPU metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Median full pass | 384.06 ms | 378.17 ms | −1.54% |
| Mean job time | 195.07 µs | 191.58 µs | −1.79% |
| Median job time | 160.88 µs | 158.43 µs | −1.52% |
| 95th percentile | 408.24 µs | 399.30 µs | −2.19% |
| Split-K probe | 20.128 GB/s | 20.199 GB/s | +0.35% |

The median pass time fell in all four launch pairs, by 0.76% to 2.62%. The probe reports effective throughput over 16 samples per build. It measures a different mix of work.

The isolated quantization figures below are medians over 40 measurements per build on a pinned core. The test calls the native row preparation entry point on fixed FP32 inputs with the standard layout and automatic wide rows. Other computation and memory transfers limit the effect on full passes.

| Inputs | Row | Before, ns | After, ns | Speedup |
| ---: | --- | ---: | ---: | ---: |
| 768 | Normal | 191.5 | 90.8 | 2.11× |
| 768 | Wide | 441.9 | 190.0 | 2.33× |
| 4,096 | Normal | 870.3 | 433.7 | 2.01× |
| 4,096 | Wide | 2,203.8 | 946.9 | 2.33× |

## NemoChonk generation

One RTX 3090, NemoChonk Nano 95B A7B EXL3 2.12 bpw, Q4/Q4 KV, a 262,144-token window and one sequence. Both builds selected AVX2 split-K, 11 CPU workers and the same 28 offload layers. Both used the same initial expert placement, MTP drafting and 15-token prompt copying. Every measured prompt started with zero reused tokens. Two warm-ups were excluded per launch.

| Generation | Pairs | Before, tokens/s | After, tokens/s | Change | Faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary requests | 20 | 162.59 | 160.56 | −1.25% | 12/20 |
| Previous build first | 10 | 162.44 | 162.87 | +0.27% | 6/10 |
| New build first | 10 | 162.74 | 158.32 | −2.71% | 6/10 |
| Matched replay | 16 | 189.08 | 189.43 | +0.19% | 9/16 |
| Previous build first | 8 | 188.86 | 187.59 | −0.67% | 3/8 |
| New build first | 8 | 189.29 | 191.31 | +1.07% | 6/8 |

Generation rates divide total output tokens by total generation seconds. The two ordinary passes covered two 32K code and review prompts and eight 512-token coding or writing prompts each. Draft choices and answers varied, with 0 of 20 exact output matches. Two launches of the previous build alone produced different answers on all ten ordinary prompts. The ordinary runs used 2,560 and 2,583 verification rounds. Mean time per round fell from 13.781 to 13.713 ms. The model accepted 3,176 of 6,288 draft tokens before and 3,104 of 6,335 after. Total wall time changed from 65.71 to 65.72 s.

A separate recording on the previous build fixed proposals, acceptances and output tokens on eight prompts. Replaying it twice on each build produced 5,020 tokens over 1,950 matched rounds per build. Replay measures execution time only. The fresh 32K prefill median across 8 prompt pairs was 6,130.6 and 6,124.9 tokens/s.

GPU software thermal slowdown appeared in 6 of 636 samples before and 8 of 637 after. GPU power limiting was frequent. The measured changes in generation are small enough that clocks, scheduling and overlap with GPU work matter.

## Checks and rollback

```bash
python3 nova/checks/check_avx2.py --pairs
python3 nova/checks/check_workers.py
```

The checks cover both layouts, wide rows on and off, controls outside the eligible shapes and both AVX2 schedules. The new cases invert the 128-element Hadamard transform to exercise the wide-row threshold at 47, 48 and 49 zero values at K = 768. All 2,184 comparisons in the first check and 898 in the second matched bitwise. A separate local comparison against the previous native binary checked 15,328 row preparations, including saturation, zero rows, wide remainders and slot boundaries.

To restore the earlier packing implementation while keeping Nova AVX2, rebuild the parent revision. To use the upstream CPU kernels in the same binary, unset `EXL3_NOVA_AVX2` and restart the worker.
