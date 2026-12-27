# Nova EXL3 for SM86

Nova is a source fork of [ExLlamaV3 v1.7.6](https://github.com/turboderp-org/exllamav3/tree/v1.7.6) for single-GPU NemoChonk inference. The upstream license and history are retained. The reference hardware is an RTX 3090 with CPU expert offload. The additional kernels target SM86 and are optional.

[Measured results and roadmap](ROADMAP.md) · [Original license](../LICENSE)

The local release tag is `nova-v1.7.6.1`. Python retains the upstream version so that the matching 1.7.6 native extension can load. Use `git describe --tags --always` to identify the Nova revision.

## Build and test

Use a Linux environment with PyTorch and the matching ExLlamaV3 1.7.6 extension. The Python package in this checkout can use the extension from a matching upstream wheel. No installation over an existing server is required. The tested setup uses CUDA 12.8, GCC 13, PyTorch 2.9 and Python 3.13. From the repository root, with that environment activated, run the following commands.

```bash
export CUDA_HOME=/usr/local/cuda-12.8 CXX=g++-13
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bash nova/build.sh
bash nova/check.sh
```

The build writes shared libraries into the ignored directory `exllamav3/_nova`. Build on the target machine and keep the checkout first on the Python import path. The checks cover the prompt-copy gate, streamed accumulation, residual normalization, selection order and sparse attention unions. They require an idle SM86 GPU. Compiled binaries, weights and cache files are not distributed here.

## Runtime

In a dedicated shell, run `source nova/sm86.env` before starting the Python inference process. The reference setup uses the 2.12 bpw EXL3 checkpoint, one sequence, 262144 context tokens, 270336 cache tokens, Q4/Q4 KV, FP32 recurrent state, 208 CPU experts per routed layer, 11 CPU worker threads and chunks of 32768 tokens. This is an example for one hardware configuration. Adjust the RAM and VRAM split to suit the host.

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

## Short prefill experiment

Use `EXL3_NOVA_PREFILL=1` to test the measured expert-streaming crossover. It is off by default. The setting only applies to the main NemoChonk component with a pinned CPU expert arena on SM86. A manually configured `EXL3_MOE_STREAM_T` takes precedence. The scheduler keeps the bandwidth probe and caps its result at 4 for 32–64 rows, 6 for 65–128 rows and 8 for 129–4096 rows. Other sizes keep the original policy. Row counts refer to individual prefill passes, which can include a 255-row final pass. Moving an expert between CPU and GPU can change rounding. Deterministic PyTorch runs retain the original policy.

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

## Optional MTP checkpoint experiment

For a text prompt exactly one token past a page boundary, the last page has to run again to recover the hidden state for MTP. The final recurrent checkpoint is one page too late for an exact replay. Set `EXL3_NOVA_MTP_BOUNDARY=1` to also save a checkpoint on the preceding page when one exists. This keeps the final page available to longer follow-ups.

This is off by default. It only applies to the single-sequence Nova 4/15 MTP path with recurrent caching. It uses the existing salted page keys and never copies a partial page. It can add one prefill pass and consume an extra checkpoint. An isolated short prompt can take longer. Test the tradeoff with `nova/bench.py --sizes 512 513 514 4097 32769` and the required local arguments above.
