# Nova with upstream fixes

`nova-upstream-turbo` starts at Nova Turbo `ddf8a624`. It includes upstream
[master at a7c9ade2](https://github.com/turboderp-org/exllamav3/tree/a7c9ade2),
the fixes through [e3fd7c25](https://github.com/turboderp-org/exllamav3/tree/e3fd7c25),
and selected changes from [dev at b5764643](https://github.com/turboderp-org/exllamav3/tree/b5764643).
It keeps the 1.7.6 extension interface available to Windows users. The upstream
runtime compiler migration and its dependent paged-attention kernels are outside this integration.

## What changed

* The generator handles partial banned-string rewinds and rewinds into shared pages.
  Disk-cache writes can drain asynchronously. Token buffers grow geometrically,
  heap trimming waits for idle time, and recurrent snapshots use CPU memory.
* The tokenizer reuses verified chunks across inputs with common text.
  The input threshold is 32,768 characters and the cache holds up to
  4,194,304 token IDs per tokenizer. This saves CPU encoding work. Reuse
  of model state still depends on the generator's separate prefix cache.
* EXL3 reconstruction uses upstream's device and L2 thresholds. The
  Ampere cutoffs are 128 rows for eligible INT8 prefill and 384 otherwise.
  Sparse-head path selection uses interleaved timing samples.
* NemoChonk conversion and routing follow upstream #845 and #898.
  The HF configuration can select grouped experts by biased logits and
  mix their outputs with unbiased sigmoid weights. The native Flash
  checkpoint retains Nova's fused top-10 router, streamed expert cache,
  CPU overlap and CUDA graphs. Its small batches use the same FP32
  projection as single-token decode through 32 rows.
* Sparse prefill stages disjoint KV blocks (#781). The loader budgets
  scratch space and shares cached tensors. CPU offload validates token
  mappings before dispatch. LoRA attachment checks the target, rank,
  dimensions and paired tensors before installing an adapter (#894).

## Running on Windows

Use the [Turbo setup and memory budget](FLASH.md) from an active CUDA
environment. From the checkout root, set `$model` to your Flash checkpoint directory.

```powershell
$model = 'C:\path\to\flash-exl3'
$env:PYTHONPATH = "$PWD;$env:PYTHONPATH"
python nova/build.py --check
python -m nova.checks.check_flash "$model" --turbo-3090 --benchmark
```

The helper build includes `ds3.dll` on Windows and `ds3.so` on Linux.
An older wheel on SM86 uses this helper for grouped logit bias.
If the helper is unavailable, the PyTorch fallback still uses the
same projected logits. A rebuilt main extension takes precedence.
The optional helpers and the main extension share the same CUDA source.

Dynamic QSA/DSA score buffers above 16 MiB (#852) require the updated
main extension. The original wheel keeps its static buffers and matching
Triton stride. The optional Windows setting `EXL3_WDDM_NVML_FREE=1`
queries dedicated free VRAM via NVML for placement. The default still
uses the CUDA memory budget.

## RTX 3090 measurements at 809bc0b2

The [next Turbo measurements](FLASH.md#turbo-with-fused-residuals-and-dsa-decode)
use the integration results below as their baseline.

The Windows runs used the native 1.75 bpw Flash checkpoint, Ryzen 9 5950X,
128 GiB RAM, 14 CPU workers and PCIe 4.0 x16. Both revisions ran the same
Turbo preset with 28 GPU slots and 484 CPU-only experts per layer. Both
used CUDA graphs on 36 of 36 layers, peaked at 19.37 GiB allocated by
PyTorch and returned `Paris` and `323` for the two answer checks.

The table gives tokens per second on consecutive runs of the two revisions
with compiled kernels cached. Each measured prompt had zero cached tokens.
The first row combines two prompts by dividing total tokens by total time.
Other rows each represent one prompt. An initial 512-token warm-up is excluded.

| Input / output | Turbo prefill | Branch prefill | Turbo generation | Branch generation |
|---|---:|---:|---:|---:|
| 512 / 128 | 314.84 | 304.76 | 20.12 | 19.15 |
| 2,048 / 16 | 808.89 | 786.00 | 15.21 | 14.53 |
| 4,096 / 64 | 1,051.17 | 1,045.53 | 16.99 | 16.52 |
| 8,192 / 64 | 1,365.93 | 1,361.31 | 17.10 | 16.83 |

Long-prompt prefill stayed within 1% in this comparison. Generation was
slower on the integration branch. Output hashes varied even between runs
of Turbo. The first 4,096-token run on the branch coincided with compilation
of six Triton sparse-attention kernels and took 10.01 seconds for prefill.
The repeat took 3.92 seconds. Allow for compilation on a fresh machine.

Separate source-code prompts used Python excerpts fixed at `3967e484`.
Both revisions recovered the inserted decimal tag at each length.
The branch generated 61 tokens on the longer example and Turbo generated
51, so the difference in generation speed needs more trials.

| Python input | Turbo prefill | Branch prefill | Turbo generation | Branch generation |
|---|---:|---:|---:|---:|
| 4,096 | 889.77 | 883.45 | 16.63 | 16.62 |
| 8,192 | 1,226.61 | 1,230.58 | 16.73 | 17.33 |

Two additional 512-token examples changed the tag after a common prefix.
The first reused zero model tokens. The second reused 256. Both returned
the new tag exactly.

On the CPU, encoding a 65,536-character Python prefix with a different
question each time took a median 8.41 ms with the chunk cache cleared and
5.17 ms with the prefix cached. This used 20 measured pairs after four
warm-up pairs. All 48 encodings matched the unchunked tokenizer exactly.
This tokenizer-only test did not run a model forward pass.

## Validation scope

* The Windows suite and focused reruns covered 830 passing cases. Two
  Linux-only cases were skipped. The reruns fixed test setup for pinned
  allocation failure and router LoRA. The reference checks stayed enabled.
* The short-batch projection matched all 15,340 sampled expert IDs across
  the 36 checkpoint gates. The inputs were synthetic. The grouped logit
  kernel was also checked against the FP64 selection and weight reference.
* A clean build produced 11 SM86 helper libraries and passed the three
  standalone CUDA checks. The six changed native translation units compiled
  with MSVC and NVCC. A new main extension was neither linked nor installed.
  Model runs used the original Windows wheel. Dynamic QSA score storage,
  Linux and ROCm still need runtime validation on their respective builds.
