# Nova changes and results

This work started at `nova` commit `e6690986` and incorporates selected changes from upstream development and open pull requests on top of ExLlamaV3 1.7.6. The new performance switches default to off. The correctness changes apply whenever their code runs.

The [short-request trial](SHORT_VOCAB.md) compares three draft vocabulary settings and includes a local replay command. The [initial prompt vocabulary trial](PROMPT_VOCAB.md) covers the long-context change, earlier measurements and sampler recovery checks.

The [DSA indexer trial](DSA.md) measures shared key reads during verification and an optional INT8 index. The two settings work independently. Both keep the main KV cache at Q4/Q4.

## Changes since e6690986

| ExLlamaV3 source | Nova integration | Default |
| --- | --- | --- |
| [#865](https://github.com/turboderp-org/exllamav3/pull/865) · `4591d39a` | Give the async caller a chance to cancel between long prefill chunks. | Active |
| [#736](https://github.com/turboderp-org/exllamav3/pull/736) · `265cf290` | Keep Adaptive-P and samplers without a state flag on serial readback so rejected drafts cannot advance sampler state. | Active |
| [#851](https://github.com/turboderp-org/exllamav3/pull/851) · `5a1404b7` | Sum Split-K partials in slice order in the upstream kernel and in Nova's separate SM86 short projections. | Active after native rebuild |
| [#856](https://github.com/turboderp-org/exllamav3/pull/856) · `b625db04` | Send a prompt match to the target verifier before calling the MTP head. Repair the skipped cache position and accepted prefix in one pass. | `EXL3_NOVA_PREDRAFT=1` to enable |
| [Nova edit checkpoint](EDIT_CHECKPOINT.md) | Save an earlier recurrent state at a scan boundary in the final prefill chunk. | Requires `EXL3_NOVA_INLINE_CHECKPOINT=1` and `EXL3_NOVA_EDIT_CHECKPOINT=1` |
| [Nova short follow-ups](FOLLOWUP.md) | Run attention, experts and MTP once when a short follow-up ends in a partial page. | Requires `EXL3_NOVA_INLINE_CHECKPOINT=1` and `EXL3_NOVA_SHORT_CHECKPOINT=1` |
| [Nova scan checkpoint](SCAN_CHECKPOINT.md) | Stage the prefix in pinned RAM and save its FP32 state inside the SM86 scan. | Add `EXL3_NOVA_DEFER_CHECKPOINT=1` to the short follow-up setup |
| [#551](https://github.com/turboderp-org/exllamav3/pull/551) · `0865d9ea` | Group GDN checkpoint transfers, cap pinned host storage per process and wait for each contributing stream before publishing a checkpoint. | `EXL3_NOVA_STASH_MB=512` for a 512 MiB budget |
| [Nova prompt vocabulary](SHORT_VOCAB.md) | Refresh before the first MTP proposal when the head is ready or the prompt supplies enough observations on its own. | `EXL3_NOVA_PROMPT_VOCAB=1` to enable |
| [Nova DSA verification](DSA.md) | Reuse each key tile across two to five queries in a single-sequence verification step. | `EXL3_NOVA_DSA_VERIFY=1` to enable |
| [Nova DSA storage](DSA.md) | Pack each 128-value normalized index key with eight group scales. This can change the selected positions. | `EXL3_NOVA_DSA_INT8=1` to enable |
| [Nova CPU activation packing](ACTIVATIONS.md) | Prepare two-bit expert inputs in dot product order on the AVX2 split-K tier. | Requires `EXL3_NOVA_AVX2=1` and `EXL3_NOVA_PAIRS=1` |
| [#746](https://github.com/turboderp-org/exllamav3/pull/746) · `30f481c5` | Report sampler and filter failures to the affected job and allow other jobs to continue. | Active |

The prompt path requires single-sequence NemoChonk with Nova sparse MTP, a four-token draft and a 15-token hybrid window. It proposes only spans fully contained in the prompt. A four-token match is sufficient to resume near a recent verified copy following an edit. Every proposal still goes through target verification. Adaptive draft depth, images, constraints, forced output and stateful samplers disable this shortcut.

## Third-party samplers

Speculative verification can sample an entire draft window before learning which tokens the target accepts. A sampler that updates its own history must only run for positions the generator consumes. Unknown samplers and steps therefore use serial sampling. This also applies to a custom stack that overrides `forward` and to preparation steps that the stack inserts automatically.

For a direct subclass of `Sampler` that is safe to call on rejected positions, set `is_stateful = False` explicitly. For a custom sampling step, implement `is_stateful(self)` and return `False` if the step is stateless. `CustomSampler` computes the instance flag during construction. If you override its `forward`, keep the serial default unless you can guarantee that the override and every step are safe to batch. Built-in stateless steps retain batching. Adaptive-P keeps serial sampling. Serial sampling still permits speculative verification.

## Build and reproduce

Use a separate checkout and an empty build directory. Follow the [native extension build](README.md#optional-avx2-expert-kernel-on-linux) and [companion library build](README.md#build-and-test). Recompile every translation unit that includes the changed CUDA headers. The upstream wheel and a rebuild of just the dispatcher both leave old reductions in the compiled kernels.

From the repository root, use the same environment and Python path for the server and its workers. Enable each experiment separately before starting the server to measure its contribution.

```bash
source nova/sm86.env
bash nova/check.sh --splitk
python3 -m pytest -q tests/kernels/gemm/test_exl3_gemm_shapes.py -k splitk_deterministic
export EXL3_NOVA_PREDRAFT=1
export EXL3_NOVA_STASH_MB=512
export EXL3_NOVA_PROMPT_VOCAB=1
```

Unset the corresponding variable and restart the test worker to disable an experiment. Returning to an earlier Nova revision also requires its matching native extension.

For the copy benchmark, use a warmed private TabbyAPI instance with a loopback base URL ending in `/v1`, the NemoChonk chat template and no authentication. Set `TABBY_URL` and `MODEL` for the instance. Run each order on both builds, reversing which build goes first for the second round.

```bash
python3 -m nova.bench_copy --url "$TABBY_URL" --model "$MODEL"
python3 -m nova.bench_copy --url "$TABBY_URL" --model "$MODEL" --reverse
```

The [runner](bench_copy.py) seeds the beginning of the answer and checks the next 256 tokens against the original text, including whitespace. It rejects prompt cache hits and reports an aggregate rate only if all ten continuations are exact. The JSON lines contain hashes, counts and timings. Match prompt and output hashes across builds. This measures continued copying under favorable conditions. It does not score instruction following.

## RTX 3090 observations · 29 December 2026

NemoChonk Nano 95B A7B EXL3 2.12 bpw ran on one 24 GiB RTX 3090 with CPU expert offload, TabbyAPI `263a7408`, 262,144 context tokens, Q4/Q4 KV, FP32 recurrent state, one sequence and temperature zero. All timed prompts used a fresh cache salt. Generation rates divide total output tokens by summed completion time, including reasoning. Prefill rates use the median request. Warm-ups and cache checks are excluded.

### Initial combined build

Compared with stable `e6690986`, revision `44880380` included both opt-in features and the rebuilt CUDA extension. Each engine started from the same routing data. We used two launches per engine, reversing prompt order in the second launch. The stable measurements preceded the combined build. The short output caps measure throughput and limit how much of an answer we can check.

| Workload | Matched pairs | Stable tokens/s | Combined tokens/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Exact copying, 256 output tokens | 20 | 408.62 | 427.74 | +4.68% |
| Code and prose, 512 input and 192 output tokens | 8 | 191.28 | 204.80 | +7.07% |
| Edits, 384 output tokens | 6 | 263.92 | 273.96 | +3.80% |
| Fresh 32K prefill | 8 | 5,713.80 | 5,679.03 | −0.61% |
| Generation following that prefill, 96 output tokens | 8 | 144.63 | 141.18 | −2.39% |

For exact copying we used two additional launches per engine, each with the same 4K and 16K warm-ups followed immediately by ten copy prompts. All 20 inputs and outputs matched byte for byte. The combined build won 12 pairs and improved aggregate throughput by 4.75% and 4.61% in the two orders. The middle 95% of 20,000 resamples of the ten distinct prompts, keeping both orders together, ranged from +0.08% to +9.28%. A separate trial reached 499.03 tokens/s after the other workloads. We excluded it because the sequence of requests before copying differed from stable.

Code and prose generation improved by 7.98% and 6.15% in the two orders. All eight pairs had different text. Both engines made all six requested edits. Stable preserved the expected prefix six times and the combined build five times. One XML response dropped two leading spaces. A separate repeated request reused 32,512 of 32,768 input tokens.

At 200 ms intervals during the fresh 32K runs, the GPU reported software thermal slowdown in six of 285 samples on the combined build and zero of 283 on stable. Peak GPU temperatures were 80 °C and 79 °C respectively. The small prefill difference is inconclusive.

### Isolated experiments

With the same native library on both builds and pinned storage off, early prompt matching took exact copying from 408.62 to 429.89 tokens/s (+5.21%). All 20 pairs matched byte for byte. It won 13 pairs and improved aggregate speed by 5.28% and 5.13% in the two orders. Resampling the ten distinct prompts 20,000 times with both orders together gave a middle 95% range of +1.36% to +9.20%. This captures variation across prompts only. An earlier three-case test with a different seed format produced only one exact continuation on each build.

Across six capped edit requests the rate went from 263.92 to 291.65 tokens/s (+10.51%). Both made the requested change six times. One experimental XML response omitted two leading spaces. Only the returned prefixes were checked. Eight ordinary code and prose requests went from 191.28 to 186.86 tokens/s (−2.31%). Across eight fresh 32,768-token prompts, median prefill went from 5,713.8 to 5,674.1 tokens/s (−0.69%). Outputs varied outside the copy test.

On a synthetic 32-layer checkpoint of 29,491,200 bytes, median transfer time over 24 paired warm runs fell from 8.05 to 4.97 ms with pinned storage. The first transfer took 39.64 and 43.26 ms respectively. Four fresh 32K prompts showed no prefill improvement from pinning alone.

### CUDA and regression checks

The original native library failed all three 16-row repeatability cases. The rebuilt library passed six cases at five and 16 rows, each with 50 launches. The forced shapes bypass Nova's short dispatcher. A [separate check](checks/splitk/check_splitk.cu) compared ordinary and short kernels for 17 layouts, four row counts and four inputs, including graph replays. All 272 results matched bit for bit. This removes one source of rounding variation. Other kernels and sampling can still change a full reply.

The targeted generator, sampler, cache and CPU expert suite passed 325 tests. The model-dependent readback checks used local Muse Glimmer 1.5 30B EXL3 4.0 bpw in place of upstream's Llama fixture. Event tests compare uncached sequences and count constrained tokens from the actual installation point. A speculative iteration can emit multiple tokens.

### Deferred experiment

[Triton prefill #819](https://github.com/turboderp-org/exllamav3/pull/819) stayed out of this branch. The FP16 accumulation trial exceeded our 0.003 relative error limit (0.00472 maximum). Retaining FP32 for attention scores reduced the maximum to 0.00108. All 15 tested variants of the latter approach were slower than the FP32 baseline on both tested attention shapes. These were isolated attention tests. NemoChonk text uses a different sparse attention path.
