# Flash on the RTX 3090

These presets target the native Mistral 5 text layout of the 1.75 bpw
NemoChonk Flash 422B A24B EXL3 checkpoint. They use ExLlamaV3's existing CPU
worker and CUDA extension. Turbo also uses Nova's SM86 companion libraries.
All three presets read the original checkpoint.

## Turbo on the RTX 3090

Use the same memory budget and clean shell described below. Build the
companion libraries once, or rebuild after updating their sources. The
installed ExLlamaV3 extension can stay in place.

```sh
python nova/build.py --check
python -m nova.checks.check_flash "/path/to/flash-exl3" --turbo-3090 --benchmark
```

In a Python host, call `configure_3090(turbo=True)` before importing
ExLlamaV3 and use the adaptive model and generator settings below. To
return to the previous preset, start a fresh process with `--adaptive-3090`.

* Each streamed prefill chunk uses a transfer cutoff based on the number
  of rows reaching that layer. Existing GPU residents stay on the GPU.
  Below 1,536 rows, the worker transfers other experts with six or more
  assignments. The cutoffs rise to 10, 12 and 16 at 1,536, 3,072 and 6,144
  rows respectively. The CPU handles the remaining experts. The thresholds
  were tuned with a Ryzen 5950X and a PCIe 4.0 x16 link.
* The router uses the fixed-order FP32-output GEMV for up to 32 rows
  and FP32 matrix multiplication for longer prompts. One warp ranks 512 biased logits and normalizes the
  ten unbiased sigmoid scores. Exact ties favor the lower router index.
  The ragged scatter kernel applies the routing weights to
  FP32 expert outputs and accumulates directly into the destination.
* On single-token decode the shortcut reader produces the attention and
  router inputs together. The CPU worker starts its experts before GPU
  attention runs. The shared MLP still reads the updated residual. After
  one warm-up, CUDA graphs replay routing, GPU experts and the final
  projection. Attention, the shared MLP, CPU handoff and expert placement
  remain live. Setting `EXL3_GRAPHS=0` disables the new graph replay.
* Missing companion libraries produce a warning and the affected operations
  use the existing paths. A failed CUDA launch raises an error. Check the
  layer and graph counts printed by the benchmark.

## Adaptive expert placement

Run this in a clean shell at the repository root with the matching native
extension. No calibration file is needed. The tested host had 128 GiB RAM.
Aim for 105 GiB available RAM, 115 GiB available Windows commit and 22 GiB
free VRAM before loading. The pinned arena can leave little headroom.

```sh
python -m nova.checks.check_flash "/path/to/flash-exl3" --adaptive-3090 --benchmark
```

Each of the 36 MoE layers has 28 GPU slots. The CPU holds all 512 experts
per layer, including immutable copies of the 28 on the GPU. The router
still selects ten experts per token. A device map sends each selection to
one physical copy. This costs about 5 GiB more host memory than the static
preset.

* Group GPU slots by up and down projection widths. Each group uses its
  own CUDA pointer table and handles a disjoint range of router indices.
  The initial allocation favors common and expensive weight layouts.
* During prefill, compare the prompt counts for streamed and resident
  experts of the same layout. Copy a hotter expert out of the existing
  transfer buffer after the previous resident has contributed. Update
  the map once the copies are complete. Prompt fills use no additional
  host-to-device weight transfers.
* During generation, check recent router counts every ten steps, staggering
  the checks across layers. Each check can copy up to two experts from
  pinned memory on a separate CUDA stream. The next use of the layer
  waits on the last copy. Set `EXL3_NOVA_FLASH_REFRESH=0` before launch
  to keep the prompt placement fixed during generation.
* For a fresh, single-sequence prompt on SM86, snapshot the recurrent
  state at the last full 256-token page inside the final prefill chunk.
  Only the recurrent scans split at that boundary, so the partial page
  can share the rest of the MoE pass. Other configurations retain the
  generator's normal checkpoint path.

For a Python host, call `configure_3090(adaptive=True)` before importing
ExLlamaV3. Use `moe_cpu_split=484` and 8,192-token chunks for both model
loading and generation. Keep the remaining settings from the static
example below. All presets leave the separate MTP drafter unloaded.
Omit `--benchmark` for two short known-answer checks and automatic unload.

## Static expert placement

Run these commands from the repository root in an environment with the matching
native extension. Allow about 100 GiB free system memory and 22 GiB free VRAM
for the tested setup. The pinned arena can put pressure on other applications.

```sh
python -m nova.checks.check_flash "/path/to/flash-exl3" --fast-3090 --benchmark
```

Omit `--benchmark` for two short known-answer checks. The command unloads
the model on exit. Remove `--fast-3090` and any placement arguments to return
to the original check in a clean shell.

To put frequently selected experts on the GPU, collect a profile from a
representative UTF-8 sample. The following example uses a separate technical
document for calibration. Choose a new output file for each calibration.

```sh
python -m nova.checks.check_flash "/path/to/flash-exl3" --fast-3090 --calibration nova/AVX2.md --save-placement flash-placement.json
python -m nova.checks.check_flash "/path/to/flash-exl3" --fast-3090 --placement flash-placement.json --benchmark
```

The file contains one binary mask per layer in checkpoint order. Keep it with
the same quantization and split. A different checkpoint can have different
expert layouts even when expert counts match. Without `--calibration`, the
save command uses the synthetic 512-token warm-up. That is a same-topic
experiment, so gains may be smaller on unrelated text.

## What changes

* Each mixed-rate CPU layer gets a set of views into the original weights,
  one for each pair of up and down projection layouts. The native worker
  assumes a fixed stride and projection boundary in each staging job.
  Experts with equal total sizes can still need separate batches.
* For a large prompt, the GPU evaluates heavily used experts in matching
  groups. The CPU handles the sparse tail concurrently. Direct copies from
  pinned memory and fallback worker staging use the same group layout.
  Longer chunks amortize transfers over more input tokens.
* Decode keeps the original routing and all ten expert choices. The preset
  selects AVX2 split-K and fractional-rate weight packing on the 5950X.
  Calibration chooses the highest-hit set that fits one GPU layout per layer.
  The split stays static. Different CPU and GPU arithmetic can change greedy
  completions.
* The mixed path is gated by `EXL3_NOVA_FLASH_STREAM=1`, the Mistral 5
  architecture, gateless clamped ReLU squared and non-deterministic mode.
  Other checkpoints keep their existing behavior.

## Using the static preset in a Python host

Before importing ExLlamaV3, call `configure_3090()` from
`nova.checks.check_flash`. For a calibrated run, set
`EXL3_MOE_CPU_SPLIT_STATS` to the path of the saved mask. Then set
`moe_cpu_split=480`, `moe_cpu_offload=0`, `moe_cpu_threads=14` and
`moe_cpu_pinned_arena=True` in the inference parameters. Use one sequence,
4,096-token chunks for both loading and generation, a 16,384-token FP16 KV
cache and FP32 recurrent state. The separate MXFP4 MTP drafter stays unloaded.
The worker count and tier were tuned for this host. Other CPUs can have a
different optimum.

## Windows measurements

One RTX 3090 24 GiB, Ryzen 9 5950X and 128 GiB RAM. Each 512-token result
combines two distinct uncached inventory prompts with 128 greedy output
tokens each, after one excluded warm-up. Rates are total tokens divided by
the sum of the corresponding generator times. First-token latency is measured
at the caller, excluding model load. These comparisons change the whole
configuration, so they do not isolate the effect of any single option.

| 512-token setup | Prefill t/s | Generation t/s | Mean first token |
|---|---:|---:|---:|
| Original CPU prefill, 48 GPU experts, 12 workers | 22.49 | 9.07 | 22.95 s |
| Grouped staging, 48 GPU experts, 14 workers, unpinned | 106.89 | 12.38 | 4.87 s |
| Preset with separate AVX2.md calibration | 182.32 | 13.16 | 2.89 s |
| Preset with inventory warm-up calibration | 189.24 | 14.09 | 2.78 s |

Longer uncached inventory prompts on the preset with the separate AVX2.md
profile gave the following single-run results. Prompt content affects reuse
within each batch and the coverage of the selected experts.

| Input | Output | Prefill t/s | Generation t/s | First token |
|---:|---:|---:|---:|---:|
| 2,048 | 16 | 496.82 | 12.64 | 4.20 s |
| 4,096 | 64 | 743.45 | 13.18 | 5.59 s |
| 8,192 | 64 | 879.16 | 13.03 | 9.39 s |

The AVX2.md run took 72.7 seconds to load and peaked at 18.99 GiB of
PyTorch allocations. Total device use was higher. Both short completions
matched the text hashes from a traced baseline and both known-answer checks
passed. The inventory-calibrated run changed one short completion. A
16,384-token cache was allocated throughout, with prompts tested up to 8,192
tokens.

Two additional uncached checks inserted a six-digit `TEST_RUN_TAG` into a
Python source excerpt and asked for the value at the end of the prompt.
The 4,096-token case used `block_sparse_mlp.py`, with the tag after 710
source tokens. The 8,192-token case used `moe_cpu_host.py`, with the tag
after 3,280 source tokens. Both returned the exact value. These are separate
retrieval checks outside the synthetic benchmark.

| Input | Output | Prefill t/s | Generation t/s | First token |
|---:|---:|---:|---:|---:|
| 4,096 | 44 | 612.41 | 12.38 | 6.79 s |
| 8,192 | 61 | 710.91 | 12.61 | 11.60 s |

### Adaptive measurements

The adaptive benchmark uses the same inventory prompts, order, warm-up
and output lengths. Every timed job reported zero cached tokens. Expert
placement persists across requests. The two short prompts and warm-up
share a topic, so generation on unrelated prompts can be slower.

| Inventory input | Output | Prefill t/s | Generation t/s | First token |
|---:|---:|---:|---:|---:|
| 512 | 128 | 311.00 | 15.59 | 1.72 s |
| 2,048 | 16 | 726.21 | 12.53 | 2.89 s |
| 4,096 | 64 | 946.85 | 13.78 | 4.40 s |
| 8,192 | 64 | 1,236.98 | 13.46 | 6.71 s |

This Windows launcher run loaded in 76.7 seconds. PyTorch allocations
peaked at 19.17 GiB. System-wide GPU headroom dropped below 1 GiB and
Windows commit headroom reached about 3 GiB. Across the six requests
including warm-up, 2,283 prompt fills reused existing weight transfers
and 1,701 decode updates required extra copies. Both short completions
matched the AVX2.md run. The 4,096 and 8,192-token completions differed.
Both known-answer checks passed. These checks cover basic correctness
and give no guarantee of identical outputs or general model quality.

On two 512-token inputs, a preliminary run with prompt placement and
the original checkpoint pass gave 211.01 prefill and 15.49 generation
tokens/s. Capturing the checkpoint inline gave 309.41 and 15.23 tokens/s.
At 4,096 tokens, enabling the staggered decode updates changed generation
from 12.76 to 13.87 tokens/s in a separate trial. The corresponding
8,192-token rates were 13.02 and 13.10 tokens/s. These are individual
experiments with small sample sizes.

After the staggered trial, all 1,008 GPU slots matched the corresponding
host weights after reversing the CPU packing. The test also compared both
sets of scales and the device placement map. Arithmetic can still change
when the same expert runs on different devices.

The adaptive preset also passed both Python retrieval checks using the
same source excerpts from revision `3967e484`. In a separate pair of
512-token prompts, changing the requested tag after a common prefix
reused exactly 256 tokens and returned the new value correctly.

| Python input | Output | Prefill t/s | Generation t/s | First token |
|---:|---:|---:|---:|---:|
| 4,096 | 44 | 797.01 | 12.46 | 5.25 s |
| 8,192 | 61 | 1,116.00 | 12.71 | 7.48 s |

### Turbo measurements

The Windows launcher used the same 3090, checkpoint, 16K context,
14 workers, prompts, warm-up and greedy output lengths as the adaptive
benchmark. All five timed requests had zero cached tokens. Graphs ran on
all 36 MoE layers. Load time was 77.3 seconds and peak allocated CUDA
memory was 19.37 GiB. System-wide GPU use was higher, with about 1.2 GiB
free sampled at the end of inference.

| Inventory input | Output | Prefill t/s | Generation t/s | First token |
|---:|---:|---:|---:|---:|
| 512 | 128 | 313.00 | 20.39 | 1.70 s |
| 2,048 | 16 | 808.91 | 15.11 | 2.59 s |
| 4,096 | 64 | 1,057.81 | 17.70 | 3.93 s |
| 8,192 | 64 | 1,363.52 | 17.56 | 6.07 s |

Compared with adaptive, generation improved by 31% at 512 tokens and
30% at 8,192. Short prefill was within run-to-run variation. The longer
prompts improved by 10–12% on prefill. The 2,048-token job generated
only 16 tokens, so its generation rate is particularly sensitive to
startup costs. Both known answers passed. The two short completions
and the 2,048-token completion matched the adaptive run. The two longer
completions differed. One short completion also varied between runs.
These checks do not establish quality equivalence.

In a separate validation run, graph replay matched the uncaptured
router IDs, weights and input projections on all 252 comparisons
(seven decode steps across 36 layers). The largest absolute difference
in the projected layer output was about 7.45e-9. After further
requests, the placement map, packed expert weights and scales agreed
with host copies for all 1,008 GPU slots.

The Python checks used the same two source excerpts from `3967e484`.
Both uncached requests returned the exact tag. Output lengths varied
because these jobs stopped at EOS. A subsequent pair of 512-token
requests also returned the correct values before and after the tag
changed, with 256 tokens reused on the second request.

| Python input | Output | Prefill t/s | Generation t/s | First token |
|---:|---:|---:|---:|---:|
| 4,096 | 40 | 889.77 | 16.63 | 4.70 s |
| 8,192 | 51 | 1,226.61 | 16.73 | 6.76 s |
