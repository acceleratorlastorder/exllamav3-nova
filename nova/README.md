# Nova EXL3 for SM86

Nova is a source fork of [ExLlamaV3 v1.7.6](https://github.com/turboderp-org/exllamav3/tree/v1.7.6) for single-GPU NemoChonk inference. The upstream license and history are retained. The reference hardware is an RTX 3090 with CPU expert offload. The additional kernels target SM86 and are optional.

[Upstream integration](UPSTREAM.md) · [Flash on the RTX 3090](FLASH.md) · [Release validation](VALIDATION.md) · [Changes and results](DEVELOPMENT.md) · [Measured results and roadmap](ROADMAP.md) · [Original license](../LICENSE)

Python retains the upstream version so that the matching 1.7.6 native extension can load. Use `git describe --tags --always` to identify the Nova revision. Rebuild the native extension from this checkout to use the fixed Split-K summation order.

## Build and test

The companion kernels use the same SM86 sources, CUDA toolkit and PyTorch headers on Linux and native Windows. For inference, use this checkout with a matching ExLlamaV3 1.7.6 extension. A matching upstream wheel works for the companion kernels. Experiments inside the main extension require a [private build](#optional-avx2-expert-kernel-on-linux). The Nova AVX2, worker scheduling and handoff experiments remain Linux-specific.

### Linux

The original test environment uses CUDA 12.8, GCC 13, PyTorch 2.9 and Python 3.13. From the repository root, with that environment activated, run the following commands.

```bash
export CUDA_HOME=/usr/local/cuda-12.8 CXX=g++-13
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bash nova/build.sh
bash nova/check.sh
```

The build writes shared libraries into the ignored directory `exllamav3/_nova`. Build on the target machine and keep the checkout first on the Python import path. The expert kernel uses headers from this checkout and the active PyTorch installation. Set `PYTHON` to the interpreter path if it differs from `python3`. The checks cover the prompt-copy gate, streamed accumulation, residual normalization, selection order, sparse attention unions, GDP convolution, recurrent state and captured expert projections. They require an idle SM86 GPU. Compiled binaries, weights and cache files are not distributed here.

### Native Windows

Use 64-bit Python and Visual Studio with the MSVC x64 C++ tools. Run these commands in PowerShell from the repository root with your CUDA-enabled PyTorch environment active.

~~~powershell
python nova/build.py --check
$env:PYTHONPATH = "$PWD;$env:PYTHONPATH"
& .\nova\sm86.ps1
python nova/checks/check_streamed.py
~~~

The builder finds MSVC through Visual Studio Installer or an x64 developer shell. Set `NVCC` or `CXX` to override compiler discovery. The optional `--check` runs three standalone CUDA tests before replacing libraries. Close processes using the DLLs before rebuilding.

Windows loads `.dll` files and Linux loads `.so` files from the same directory. Both builds can coexist. An unavailable helper triggers a warning and its ordinary fallback. A CUDA launch error still propagates. Restart the Python process after rebuilding.

## NemoChonk Flash 422B

The text loader supports the native Mistral sublayer layout in the
[Flash EXL3 checkpoint](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw).
It reads the original files directly. The separate MXFP4 MTP drafter stays unloaded.
For logit-space routing, the load-balancing bias changes which experts are selected.
Their weights use the original sigmoid scores, as in the
[Mistral reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py).

Run the check from the repository root in an environment with the matching native extension.
Start with the default environment, without the optional SM86 preset.

```sh
python -m nova.checks.check_flash "/path/to/flash-exl3" --cpu-experts 464 --threads 12 --context 16384
```

This loads the real model on GPU 0 with one sequence, an FP16 KV cache and FP32 recurrent
state. It checks the expert split, runs two short prompts, and unloads the model. The first
run may spend additional time compiling Triton kernels. The example targets 24 GiB VRAM
and 128 GiB system memory. For TabbyAPI, the corresponding expert settings are
`cpu_moe_split_experts: 464`, `cpu_moe_threads: 12` and `cpu_moe_pinned_arena: false`.

The default above keeps 48 of 512 experts on the GPU in each of 36 routed layers.
Mixed projection sizes use static placement. Without a routing profile, Nova looks
for matching projection sizes close to the layer average to retain the GPU fast
path. Explicit profiles take precedence. The placement preserves all ten expert
selections per token.

For the [Flash RTX 3090 presets and measurements](FLASH.md), start with a clean
shell and the same native extension. All three presets use pinned host memory.
The adaptive and turbo presets choose GPU experts from the prompt, use
8,192-token chunks and keep backing copies in RAM. Turbo adds SM86 kernels
and overlaps CPU experts with attention. Build the companion libraries first
for this preset. The static preset uses 4,096-token chunks and supports offline
calibration. Run one command at a time.

```sh
python -m nova.checks.check_flash "/path/to/flash-exl3" --turbo-3090 --benchmark
python -m nova.checks.check_flash "/path/to/flash-exl3" --adaptive-3090 --benchmark
python -m nova.checks.check_flash "/path/to/flash-exl3" --fast-3090 --benchmark
```

## Runtime for the original NemoChonk checkpoint

In a dedicated shell, run `source nova/sm86.env` in Bash or `& .\nova\sm86.ps1` in PowerShell before starting the Python inference process. The reference setup uses the 2.12 bpw EXL3 checkpoint, one sequence, 262144 context tokens, 270336 cache tokens, Q4/Q4 KV, FP32 recurrent state, 208 CPU experts per routed layer, 11 CPU worker threads and chunks of 32768 tokens. This is an example for one hardware configuration. Adjust the RAM and VRAM split to suit the host.

For a TabbyAPI frontend with hybrid MTP support, use the following draft settings in the local model configuration.

```yaml
draft_model:
  draft_mode: mtp
  draft_cache_mode: 4,4
  draft_num_tokens: 4
  hybrid_draft_tokens: 15
  dynamic_draft: true
  draft_confidence: 0.35
```

The sparse MTP head proposes tokens. The target checks each token using its full vocabulary. A 15-token match in the input can supply the next 15 proposals if the first MTP prediction agrees and the input contains the entire continuation. Image requests use ordinary MTP. The default confidence threshold still applies to serial MTP. The SM86 changes also cover ranked expert exchanges, CPU/GPU overlap, grouped expert transfers, gated delta products, sparse attention, residual updates and activation kernels.

Leave model weights, authentication, serving addresses, system settings and machine-specific measurements outside the repository.

## Experimental adaptive draft lengths

The controller is off by default. Run one command at a time in the same user environment as the server.

```bash
python3 exllamav3/generator/nova_draft.py status
python3 exllamav3/generator/nova_draft.py on
python3 exllamav3/generator/nova_draft.py off
```

The switch is read once for each newly queued text request. It persists in the user's XDG configuration directory. Each job starts with a cap of four serial MTP tokens. Every eight rounds the controller uses acceptance and measured cost per output token to adjust the cap between one and twelve. The 15-token copy path is independent. Benefits vary by task. The stock four-token limit remains the recommended starting point.

## Prefill on the RTX 3090

The [single-pass prefill experiment](PREFILL.md) keeps the last full page reusable on NemoChonk.
It compares the original router with a separate Tensor Core option on fresh 32K prompts.

The [optional edit checkpoint](EDIT_CHECKPOINT.md) also saves an earlier prefix for late changes
to a long prompt or a follow-up turn. It defaults to off and uses the existing host cache budget.

The [32K measurements](ROADMAP.md#fresh-32k-prefill) used the following settings before starting the inference process.

```bash
source nova/sm86.env
export EXL3_NOVA_PREFILL=1
export EXL3_MOE_CPU_SLOTS=8
```

Both overrides are optional. To return to the earlier Nova defaults, unset both variables before restarting. The weight transfer ring used four slots for this comparison. The separate CPU job queue holds 64 rows per slot by default. Eight slots allow up to 512 rows to be submitted before the host must collect the oldest result. This consumes extra pinned host memory.

With `EXL3_NOVA_PREFILL=1`, the following paths are available.

* On SM86, the NemoChonk Gated DeltaProduct (GDP) path reads the three FP16 projections directly. A Triton kernel performs the four-tap convolution, SiLU, BF16 rounding, normalization of queries and keys, and output placement. A separate launch updates the selected convolution ring after readers have finished. It needs the compact GDP and packing options in the environment file, one sequence, 24 heads, three updates per token and a chunk of 288–4096 rows divisible by 32. Other shapes and speculative history use the existing implementation.
* In the pinned expert path, passes with at least 16384 rows can upload the resident experts' routing tables before starting bulk transfers of streamed expert weights. This leaves the GPU free to execute resident expert work during the transfers.
* The short-pass scheduler keeps the bandwidth probe and caps its threshold at 4 for 32–64 rows, 6 for 65–128 rows and 8 for 129–4096 rows. Other sizes keep the original threshold. A 32K prompt can include a 255-row final pass. Moving an expert between CPU and GPU can change rounding.

A manually configured `EXL3_MOE_STREAM_T` disables both expert scheduling changes. The new kernel and scheduling paths are skipped in PyTorch deterministic mode. The CPU queue length is independent of these checks.

## Optional verification graphs on SM86

After [building the companion kernels](#build-and-test), start the inference process in a dedicated shell with these settings.

```bash
source nova/sm86.env
export EXL3_NOVA_PREFILL=1 EXL3_MOE_CPU_SLOTS=8
export EXL3_NOVA_VERIFY=1
```

Only the last line enables the verification experiment. The preceding line reproduces the prefill settings in the [RTX 3090 measurements](VERIFY.md). The verification switch is off by default and independent of long-run placement and adaptive drafting. Unset it and restart to go back to the usual Nova path.

The feature requires the fused NemoChonk decoder, CPU overlap, and swaps between requests. `EXL3_GRAPHS=0` disables the experiment. It targets one sequence with 2–5 rows in a speculative verification pass, corresponding to one target token plus 1–4 draft tokens. Prefill, single-row generation, the 15-token prompt-copy proposal and deterministic mode retain their existing paths.

* On compatible CPU-split layers, three CUDA graphs replay routing and the input projection, GPU experts, then the final projection and addition. CPU submission and collection happen on every pass, as do attention and recurrent updates. Captures warm up once per width. An adapter change or a cleared tensor cache invalidates the layer plans. The first CUDA stream owns the workspace. Other streams take the ordinary path.
* On compatible attention-only layers, a CUDA kernel combines the residual read and RMS normalization. Rebuild the Nova libraries for this part. A checkout with an older `early.so` can use the graphs alone. Look for the startup messages containing `CUDA verification graphs` and `fused attention-only verification` during generation.
* For three to five verification rows, [2-bit mul1 expert kernels](EXPERTS.md) specialize the 768 → 4096 → 768 projection and clamped squared ReLU. The [revised CUDA kernels](GPU.md) unpack pairs of trellis windows together and use smaller blocks for the down projection. The weights, intermediate precision and order of expert contributions are preserved. The switch above enables this path when `verify_moe.so` is present and the layer qualifies. Look for `2-bit expert verification` and the row count. Other shapes, explicit native tile or split overrides and missing libraries keep the native cooperative kernels.

For an A/B test, set `EXL3_NOVA_VERIFY_MOE=0` before starting a new process to retain verification graphs with the original expert kernels. Unset that override to restore automatic selection. The graphs reserve GPU memory and take time to capture. Compare cold and warmed sessions separately. After building, use `EXL3_NOVA_VERIFY=1 python3 nova/checks/check_verify.py` for graph ordering and attention checks and `EXL3_NOVA_VERIFY=1 python3 nova/checks/check_verify_moe.py` for expert comparisons.

## Optional AVX2 expert kernel on Linux

On x86-64 Linux with AVX2, [the two-bit CPU experiment](AVX2.md) covers the 768 × 4096 and 4096 × 768 swizzled integer mul1 projections. It works with both automatic AVX2 tiers and the normal worker selection. The setting is off by default. An upstream wheel lacks this code, even if its Python version matches. The companion CUDA build above remains separate.

From this checkout in an activated build environment with PyTorch and CUDA, build a private native extension for the RTX 3090. Keep its directory ahead of installed wheels in both the server and worker Python paths.

```bash
export CUDA_HOME=/usr/local/cuda-12.8 CXX=g++-13 CUDAHOSTCXX=g++-13
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=7
native_dir="$PWD/nova/local/native"
CFLAGS=-g0 CXXFLAGS=-g0 python3 setup.py build_ext \
    --build-lib "$native_dir/lib" --build-temp "$native_dir/build"
export PYTHONPATH="$native_dir/lib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 nova/checks/check_avx2.py
source nova/sm86.env
export EXL3_NOVA_AVX2=1
```

The check launches separate CPU processes and compares 360 complete expert forwards. Add `--benchmark` to also run ten throughput probes per setting with 11 CPU workers. It requires a native build containing the switch. The first eligible kernel call logs `Nova AVX2 2-bit expert kernel active` once per process. The probe can trigger that message. Check the worker startup line for `avx2` or `avx2-splitk` to confirm the selected tier. To return to the normal kernel in the same build, unset `EXL3_NOVA_AVX2` and restart the worker. To return to a previously installed extension, also remove the private build directory from the import path and restart the server.

## Optional AVX2 scheduling for repeated experts

The [worker experiment](WORKERS.md) splits each 128-column block of the CPU down projection into four independent tasks when a batch routes multiple rows to the same expert. It reuses the AVX2 kernel. The switch is off by default.

Use the [native build steps](#optional-avx2-expert-kernel-on-linux) above with this revision. Run the standalone check before starting the server with both settings exported.

```bash
python3 nova/checks/check_workers.py
export EXL3_NOVA_AVX2=1
export EXL3_NOVA_WORKERS=1
```

The scheduler requires the `avx2-splitk` tier on x86-64 Linux with 11 participating workers. It applies to ungated 768 × 4096 experts with packed integer two-bit down weights, ten routes per row and two to five rows. The first eligible job logs `32-column expert bands`. A batch of unique routes uses the existing scheduler. Larger prefill batches, other worker counts and other tiers keep their usual behavior.

The standalone check compares 898 full outputs in fresh processes with the switch off and on, including wide activations and fallback cases. Setting `EXL3_NOVA_WORKERS=1` also includes this check in `bash nova/check.sh`. Unset `EXL3_NOVA_WORKERS` and restart the worker to restore the original scheduling while keeping the AVX2 kernel.

## Optional CUDA graphs for MTP drafting

The [draft experiment](DRAFT.md) records the GPU work on either side of NemoChonk draft attention. The token embedding, attention, cache updates and sampling still run for each proposal. The switch is off by default. It changes how the process launches existing kernels. It leaves the model, draft policy and native build unchanged.

With the Nova checkout on `PYTHONPATH` and its extension available, run the standalone check and then start a new inference worker in the same shell.

```bash
python3 nova/checks/check_mtp_graph.py
export EXL3_NOVA_DRAFT_GRAPH=1
```

The first eight eligible draft steps warm up the ordinary path. Look for `Nova SM86 active | MTP draft graphs` after capture. The tested path uses a single SM86 device, a fully GPU-resident draft block, one sequence and one token per call. The target model may offload experts to the CPU. Unsupported shapes, LoRA calls, alternate streams and `EXL3_GRAPHS=0` keep the ordinary forward path. Unset `EXL3_NOVA_DRAFT_GRAPH` and restart the worker to turn it off.

## Optional short split-K kernels on SM86

The [short split-K experiment](SPLITK.md) uses the tensor cores on the RTX 3090 to process two to five input rows at once. It targets short EXL3 projections during speculative verification. The switch defaults to off and is independent of the MTP draft graphs.

Rebuild the native extension using the [Linux build steps](#optional-avx2-expert-kernel-on-linux) and keep it on the import path. Run the checks and start the worker in the same shell.

```bash
export EXL3_NOVA_SPLITK=1
bash nova/check.sh
```

Look for `Nova SM86 active | short Split-K` on the first eligible call. The tuner still chooses the tile size and number of splits. Only the tested combinations of dimensions, precisions and launch parameters use the new kernel. For other combinations the dispatch stays unchanged.

Both kernels add the split partials in the same fixed order. Run `bash nova/check.sh --splitk` to check the partials and final results bit for bit. Unset `EXL3_NOVA_SPLITK` and restart the worker to use ordinary projections. Both paths retain the ordering change in a rebuilt native extension.

For an isolated comparison on an RTX 3090, run the following in the CUDA build environment with PyTorch installed. This compiles a standalone test against the checkout. It needs no model weights or installed Nova extension.

```bash
bash nova/check.sh --splitk --benchmark > splitk.csv
```

The test exercises all 17 layouts with two through five rows, including graph replay. It writes 15 interleaved CUDA event samples per case to the CSV file in microseconds per launch. Omit `--benchmark` to run just the numerical checks.

## Optional FP32 verification gate on SM86

The [verification gate](GATE.md) computes the scores that NemoChonk uses to choose experts. It reads the existing half-precision inputs and gate weights and accumulates in FP32. The grouped selection and routing weights still use the original DS3 kernel.

Build the [companion kernels](#build-and-test) and use the following settings in the worker's shell before importing ExLlamaV3.

```bash
bash nova/build.sh
source nova/sm86.env
export EXL3_NOVA_PREFILL=1 EXL3_MOE_CPU_SLOTS=8
export EXL3_NOVA_VERIFY=1 EXL3_NOVA_GATE=1
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 nova/checks/check_gate.py --benchmark > gate.csv
```

The last command checks 384 CUDA graph replays against the local PyTorch FP32 matmul and measures the projection at two through five rows. Omit `--benchmark` and the redirection to run just the checks. The exact order of FP32 sums can depend on the GPU and library build. Check a new installation before enabling the switch.

Look for `Nova SM86 active | FP32 verification gate` when a graph is captured. The gate requires the [verification graphs](#optional-verification-graphs-on-sm86), 3,072 input features, 512 experts and ten selections. One-row decoding and prefill keep their usual paths. The older `EXL3_NOVA_ROUTER=1` experiment takes precedence. The gate defaults to off. Unset `EXL3_NOVA_GATE` and restart the worker to revert.

## Optional CPU and GPU handoff on SM86

The [handoff experiment](SIGNAL.md) uses the same [native build steps](#optional-avx2-expert-kernel-on-linux) as the AVX2 extension. Rebuild from this revision before testing. The CPU kernel choice is independent. To try the handoff after setting the native import path, run the following in a dedicated shell.

```bash
python3 nova/checks/check_handoff.py
export EXL3_NOVA_HANDOFF=1
```

Start a new inference process in that shell. On Linux with CUDA stream memory operations and an SM86 GPU, look for both `Nova SM86 handoff active | issue` and `Nova SM86 handoff active | collect`. The switch is read once. Unset it and restart to restore the original signaling path. The alignment fix is active in both modes.

The kernels publish the job and slot release signals directly for two to five rows of width 768. Submission requires ten routes per row. The GPU still waits for the CPU result. Unsupported operations keep the original implementation. The standalone test runs both settings on an SM86 GPU with mapped host memory and checks that the requested kernels ran. See the [measurements](SIGNAL.md) for the verification, CPU and sampling settings used in the comparison.

## Optional five-row Gated DeltaNet kernel

When NemoChonk checks four draft tokens together with the current token, the five-row pass can use a [single CUDA kernel](GDN5.md) for the Q/K/V/Z projections, causal convolution and packing the recurrent input. Shorter passes and 15-token prompt copies keep their existing paths.

This option is off by default. Rebuild the **native extension** using the [private build steps](#optional-avx2-expert-kernel-on-linux). The companion libraries built by `nova/build.sh` do not contain this kernel. With the private extension on `PYTHONPATH`, run the following in separate processes.

```bash
EXL3_NOVA_GDN5=0 python3 nova/checks/check_gdn5.py
EXL3_NOVA_GDN5=1 python3 nova/checks/check_gdn5.py
export EXL3_NOVA_GDN5=1
```

Start the inference process with that environment. Look for `fused GDN projection, convolution and expansion | 5 rows` on the first eligible call. The test uses synthetic full-size projection weights and checks the graph with changing state pointers. It also checks fallback with an active Q adapter and reordered slices. Running `EXL3_NOVA_GDN5=1 bash nova/check.sh` includes both settings in the Nova suite.

* The cooperative grid needs an SM86 GPU with at least 72 SMs. The reference test used an RTX 3090. The Q/K/V/Z weights must form the exact 6-bit mul1 bundle used in this checkpoint. The overall checkpoint is 2.12 bpw.
* The kernel handles one sequence, a 3,072-wide hidden state, 24 Q/K heads of width 128, 24 V heads of width 64, three Householder steps and a four-tap convolution. It accepts both ordinary state updates and speculative history.
* Active LoRA, other shapes and devices, or `EXL3_GDN_FUSE_CONV=0` select the existing implementation. To roll back, unset `EXL3_NOVA_GDN5` and restart the process. No cache conversion is required.

## Optional compact recurrent scan

NemoChonk applies three Householder steps per token. Its decoder keeps the third output. The [compact CUDA scan](SCAN.md) performs all three state updates, computes the retained output and writes it to its destination. This saves the intermediate output calculations and the separate extraction kernel.

The switch defaults to off. Rebuild the **native extension** with the [private build steps](#optional-avx2-expert-kernel-on-linux). The companion build in `nova/build.sh` is separate. Set up `PYTHONPATH` as shown there and run the checks in fresh processes.

```bash
EXL3_NOVA_SCAN=0 python3 nova/checks/check_scan.py
EXL3_NOVA_SCAN=1 python3 nova/checks/check_scan.py
export EXL3_NOVA_SCAN=1
```

Start the inference process from that environment. Look for `compact GDP scan | FP32 state` on the first eligible call. To roll back, unset `EXL3_NOVA_SCAN` and restart. No weights, routing history or cache formats change.

* The kernel targets SM86, a single sequence with 1–16 rows, 24 key and value heads, 128 key channels and 64 value channels per head, three Householder steps and FP32 recurrent state. It supports both in-place and speculative updates. FP16 state, other geometries and other devices use the original path.
* This switch works independently of the five-row projection kernel and of the expert placement policy. It leaves prompt prefill kernels, speculative acceptance and replay of the accepted prefix unchanged.
* The synthetic check compares every state slot and the retained outputs against the native scan, including CUDA graph replay with changing pointers. `EXL3_NOVA_SCAN=1 bash nova/check.sh` runs both settings as part of the Nova checks.

## Optional direct QKVZ projection

The [direct projection](QKVZ.md) specializes NemoChonk verification with one to three proposed tokens plus the current token. The kernel produces the same Z activations and writes convolved Q, K and V directly into the expanded input for the recurrent scan. It avoids one kernel launch per eligible layer.

The feature defaults to off. Rebuild the **native extension** using the [private build instructions](#optional-avx2-expert-kernel-on-linux) and set `PYTHONPATH` as shown there. The companion build is separate. The test compares fresh processes with the switch off and on.

```bash
python3 nova/checks/check_qkvz.py
export EXL3_NOVA_QKVZ=1
```

Start the inference process in this environment. The first eligible call logs `direct GDP projection | 2-4 rows`. Unset `EXL3_NOVA_QKVZ` and restart to roll back. The switch is independent of `EXL3_NOVA_SCAN` and `EXL3_NOVA_GDN5`.

* The direct path requires SM86, one sequence, 2–4 rows, six-bit mul1 input projections in the NemoChonk slice layout, 3,072 input channels, three Householder updates and a four-tap convolution. It uses the existing FP32 GEMV workspace and requires the original K partition count for each shape.
* Active adapters, other layouts, other row counts and unsupported hardware continue through the existing dispatcher. Setting `EXL3_GDN_FUSE_CONV=0` or `EXL3_FP32_GEMV=0` also disables the new path.
* `EXL3_NOVA_QKVZ=1 bash nova/check.sh` includes the comparison in the Nova suite. The projection check targets the 82-SM RTX 3090 schedule. It compares the expanded QKV, Z, convolution ring, recurrent state and normalized activations bit for bit. The subsequent output matrix multiplication is checked separately.

## Optional GPU expert allocation by layer

With the [verification settings above](#optional-verification-graphs-on-sm86), set `EXL3_NOVA_BALANCE=1` before loading the model. This experiment redistributes the configured total number of GPU expert slots across the 28 routed layers of NemoChonk. A complete saved routing history is required. It uses the same ranked exchanges between requests. The allocation itself changes only when loading the model.

The loader checks all routed projections for uniform 2-bit mul1 weights. It keeps the original split on a cold cache, with explicit placement statistics, with long-run placement or spare slots, or on unsupported hardware. Look for `balanced expert slots` and the total, minimum and maximum counts in the load log. On the tested 208 CPU expert setting, 8,512 GPU slots and 5,824 CPU slots are distributed across the model. The CPU count is now an average.

The same total slot count can require more VRAM. Changing which experts run on the CPU can also change numerical results. [Measurements and limitations](HANDOFF.md) include both effects. To restore the original split, unset `EXL3_NOVA_BALANCE` and reload. No new profile format or CUDA rebuild is required for this option.

### Optional calibration for bursts of CPU work

The [calibrated policy](TAIL.md) uses the same expert budget and eligibility checks as frequency balancing. With the verification settings above, set `EXL3_NOVA_BALANCE=tail` before model load. This is a Python experiment. No additional native rebuild is needed for the allocation policy itself.

1. Start with an existing, complete expert history. Without one, the normal split stays active until a later load. The GPU count per layer must be divisible by eight before balancing. Other eligible counts retain frequency balancing.
2. On the first eligible load, look for `sampling verification routes for next load`. Run representative requests. The model initially uses frequency balancing. Sampling adds a device copy for each eligible layer call and up to about 22 MiB of sample buffers on this model.
3. At the normal expert statistics save or unload, each of the 28 layers needs the same number of samples, at least 512 and at most 2,048. Look for `saved CPU cost curves`. The cache contains per-layer totals for each possible split. Raw routes, tokens and text are excluded.
4. Reload with the same switch. Look for `calibrated CPU cost allocation` and `balanced expert slots`. A valid cache skips sampling. The allocation stays fixed until reload. Ranked swaps still run between requests.

The cost file uses the same model-specific filename as the frequency history under the `nova-tail` subdirectory of the expert statistics cache. To retrain after a workload change, move that one cost file aside with the model unloaded. To ignore it, use `EXL3_NOVA_BALANCE=1` for frequency balancing or unset the switch for the normal split and reload. Moving experts can change rounding and generated text. Compare both speed and output quality on your prompts.

## Long-run expert placement experiment

Nova adapts [ExLlamaV3 PR 847](https://github.com/turboderp-org/exllamav3/pull/847) to the ranked Nova swap path. It is off by default. To try it with the same prefill settings as the comparison, use a dedicated process and set these variables before importing the engine.

```bash
source nova/sm86.env
export EXL3_NOVA_PREFILL=1 EXL3_MOE_CPU_SLOTS=8
export EXL3_NOVA_LONG_RUN=1
```

Nova checks eligibility when loading a layer. The long-run policy requires all of the following.

* The process started with `EXL3_NOVA_LONG_RUN=1`. Unset, zero and other values leave the policy off.
* The layer is a dynamically placed NemoChonk text layer with no spare promotion slots. PyTorch deterministic mode is off.
* Ranked swaps and queue-drained swaps are both enabled. The SM86 settings supply `EXL3_NEMO_RANKED_SWAP=1` and `EXL3_NEMO_BOUNDARY_SWAP=1`, which keeps transfers between requests.

Ineligible layers keep their existing behavior. These checks protect the placement and cache paths. They cannot predict draft acceptance for an individual reply.

Standard Nova transfers and per-layer allocations stay in place. At a sweep, the ranking uses 70% long-run routing share and 30% recent share. The long-run total decays by 1% per sweep. Only new hits are added, including when a save occurs between sweeps. The recent counters still halve at each sweep. A replacement must clear the configured ratio and floor as well as a three-standard-deviation margin. The long-run defaults for `EXL3_MOE_CPU_SWAP_HYST` and `EXL3_MOE_CPU_SWAP_FLOOR` are 1.2 and 1.0. The stock Nova settings keep the limit at 96 exchanges per sweep.

Each layer starts from its saved `expert_stats/nova-long` entry, falling back to its regular entry on first use. Explicit `EXL3_MOE_CPU_SPLIT_STATS` input still takes precedence. The usual model-specific filename and checkpoint ordering are preserved. Unset `EXL3_NOVA_LONG_RUN` and restart to use the regular placement history again. To start with isolated copies, set `XDG_CACHE_HOME` before launch. This also affects other caches.

See [the placement measurements](PLACEMENT.md) for the workload, timing limits and effect of switching subjects.

## Optional CUDA routing experiment

Set `EXL3_NOVA_ROUTER=1` before starting the engine to reuse the existing FP32 CUDA gate projection during multi-token verification. The accelerated path targets contiguous half inputs with 3072 features, 512 experts, top 10 and 2–16 rows on SM86. It skips explicit prefill, LoRA, backend overrides and deterministic mode. Selection and weighting still run in the original grouped DS3 kernel. The projection matches the single-row path in the included tests. Rounding may differ from the multi-row PyTorch reference. This option is off by default.

Run the focused tests from the root of this checkout with `python3 -m pytest -q tests/generator/test_nova_*.py tests/moe_cpu/test_nova_*.py`.

## Compare fresh and repeated prompts

Use an isolated loopback TabbyAPI process with the model already loaded, no authentication and support for `cache_salt`, `apply-template` and streamed usage. Do not disable authentication on a shared service. Supply the API base ending in `/v1`, model identifier and tokenizer location through local shell variables.

```bash
python3 nova/bench.py --url "$API_BASE" --model "$MODEL_ID" --tokenizer "$TOKENIZER_JSON" \
    --sizes 255 256 257 511 512 513 --repeats 6
```

The script uses `requests` and `tokenizers`. It warms up once, generates deterministic synthetic code and checks the token count against server usage. Each pair has a new cache salt. The fresh request must have zero cached tokens. The second request repeats the exact input and reports how many tokens were available for reuse. Reported times run from submission to first nonempty text or reasoning event. Only aggregate counts and timings go to standard output. Repeat with the same settings and the chosen experimental flag toggled, reversing run order for a second pass. These timings include frontend latency and differ from engine-only prefill measurements.

For engine prefill throughput, add `--engine-rate` and use `--sizes 32768`. The additional `fresh_prefill_tps` column is the median of TabbyAPI's `prompt_tokens_per_sec` on fresh requests. The script rejects missing or invalid rates and cache hits on these requests. The synthetic prompt is a convenient local check. The code and review comparison in the roadmap used a separate set of six prompts.

## Optional MTP checkpoint experiment

For a text prompt exactly one token past a page boundary, the last page has to run again to recover the hidden state for MTP. The final recurrent checkpoint is one page too late for an exact replay. Set `EXL3_NOVA_MTP_BOUNDARY=1` to also save a checkpoint on the preceding page when one exists. This keeps the final page available to longer follow-ups.

This is off by default. It only applies to the single-sequence Nova 4/15 MTP path with recurrent caching. It uses the existing salted page keys and never copies a partial page. It can add one prefill pass and consume an extra checkpoint. An isolated short prompt can take longer. Test the tradeoff with `nova/bench.py --sizes 512 513 514 4097 32769` and the required local arguments above.
