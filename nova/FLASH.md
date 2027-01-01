# Flash on the RTX 3090

The opt-in preset targets the native Mistral 5 text layout of the 1.75 bpw
NemoChonk Flash 422B A24B EXL3 checkpoint. It uses ExLlamaV3's existing CPU
worker and CUDA extension. There is no conversion or kernel rebuild.

## Running the preset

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

## Using the same settings in a Python host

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
