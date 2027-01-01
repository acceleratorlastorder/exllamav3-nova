"""Load the Mistral 5 Flash text checkpoint, run two greedy checks and unload it."""

import argparse
import json
import os
from pathlib import Path
import time


def configure_3090(adaptive = False, turbo = False):
    # The worker reads these at import time. Keep changes local to this process.
    os.environ.update(
        EXL3_NOVA_FLASH_STREAM = "1",
        EXL3_MOE_CPU_FRACTIONAL_SWIZZLE = "1",
        EXL3_MOE_CPU_TIER = "avx2_sk",
        EXL3_MOE_STREAM_T = "4",
        EXL3_MOE_CPU_SLOTS = "8",
        EXL3_MOE_CPU_WSLOTS = "3",
        EXL3_MOE_CPU_WSLOT_MB = "48",
        EXL3_MOE_RECON_PAD = "1.5",
    )
    if adaptive or turbo:
        os.environ.setdefault("EXL3_NOVA_FLASH_REFRESH", "10")
        os.environ.update(
            EXL3_NOVA_FLASH_RESIDENT = "1",
            EXL3_NOVA_FLASH_HOT = "28",
            EXL3_NOVA_INLINE_CHECKPOINT = "1",
            EXL3_MOE_CPU_SLOT_ROWS = "512",
            EXL3_MOE_STREAM_T = "6",
            EXL3_MOE_CPU_WSLOT_MB = "54",
            EXL3_MOE_RECON_PAD = "1.75",
            EXL3_MOE_PREFILL_OVERLAP = "1",
            EXL3_MOE_RECON_FOLDED = "1",
        )
    if turbo:
        os.environ.setdefault("EXL3_NOVA_FLASH_SHORT", "1")
        os.environ.setdefault("EXL3_NOVA_FLASH_WIDE", "1")
        os.environ.setdefault("EXL3_NOVA_FLASH_DSA", "1")
        os.environ.setdefault("EXL3_NOVA_FLASH_ASYNC", "1")
        os.environ.update(
            EXL3_NOVA_FLASH_ROUTE = "1",
            EXL3_NOVA_FLASH_GEMV = "1",
            EXL3_NOVA_FLASH_DECODE = "1",
            EXL3_NOVA_FLASH_ROWS = "1",
            EXL3_NOVA_FLASH_TUNE = "1",
            EXL3_NEMO_SQUARE = "1",
        )


def matches_placement(mask, config, cpu_experts):
    # Native shortcut experts are keyed by the mixer sublayer in the checkpoint.
    keys = {f"layers.{spec['mixer_sublayer_idx']}" for spec in config.layer_specs if spec["ffn_type"] == "moe"}
    return isinstance(mask, dict) and set(mask) == keys and all(
        isinstance(m, list) and len(m) == config.moe_num_experts and
        all(v in (0, 1) for v in m) and sum(m) == config.moe_num_experts - cpu_experts for m in mask.values())


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model_dir")
    presets = parser.add_mutually_exclusive_group()
    presets.add_argument("--fast-3090", action = "store_true",
                         help = "Use grouped Flash streaming, pinned arena and the Ryzen 5950X preset")
    presets.add_argument("--adaptive-3090", action = "store_true",
                         help = "Keep a GPU expert cache populated by prompt routing. Uses additional host RAM")
    presets.add_argument("--turbo-3090", action = "store_true",
                         help = "Use adaptive caching, SM86 Flash kernels and chunk-dependent streaming")
    parser.add_argument("--cpu-experts", type = int)
    parser.add_argument("--threads", type = int)
    parser.add_argument("--chunk", type = int)
    parser.add_argument("--context", type = int, default = 16384)
    parser.add_argument("--placement", type = Path, help = "Load a static Flash placement mask")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--benchmark", action = "store_true", help = "Measure uncached 512 to 8192 token prompts")
    modes.add_argument("--save-placement", type = Path, help = "Write a new mask using the warm-up or --calibration")
    parser.add_argument("--calibration", type = Path, help = "UTF-8 sample for --save-placement")
    args = parser.parse_args()
    args.adaptive_3090 = args.adaptive_3090 or args.turbo_3090
    tuned = args.fast_3090 or args.adaptive_3090
    if tuned:
        configure_3090(args.adaptive_3090, args.turbo_3090)
    if args.cpu_experts is None:
        args.cpu_experts = 484 if args.adaptive_3090 else (480 if args.fast_3090 else 464)
    if args.threads is None:
        args.threads = 14 if tuned else 12
    if args.chunk is None:
        args.chunk = 8192 if args.adaptive_3090 else (4096 if args.fast_3090 else 512)
    if not 0 < args.chunk <= args.context or (args.benchmark and args.context < 8192 + 64):
        parser.error("Choose a positive chunk within the context and allow at least 8256 tokens for --benchmark")
    if args.calibration and not args.save_placement:
        parser.error("Use --calibration with --save-placement")
    if args.save_placement and (not args.fast_3090 or args.save_placement.exists()):
        parser.error("Use --fast-3090 and a new path for --save-placement")

    import torch
    from exllamav3 import Cache, Config, Generator, GreedySampler, Model, Tokenizer

    config = Config.from_directory(args.model_dir)
    if config.architecture != "MistralLarge5ForCausalLM":
        parser.error("Expected a MistralLarge5ForCausalLM checkpoint")
    if not 0 < args.cpu_experts < config.moe_num_experts or args.threads < 1:
        parser.error("Select a positive worker count and leave at least one expert on each device")
    if args.placement:
        mask = json.loads(args.placement.read_text(encoding = "utf-8"))
        if not matches_placement(mask, config, args.cpu_experts):
            parser.error("Placement does not match the checkpoint and requested expert split")
        os.environ["EXL3_MOE_CPU_SPLIT_STATS"] = str(args.placement)
    config.infer_params.moe_cpu_split = args.cpu_experts
    config.infer_params.moe_cpu_offload = 0
    config.infer_params.moe_cpu_threads = args.threads
    config.infer_params.moe_cpu_pinned_arena = tuned
    tokenizer = Tokenizer.from_config(config)
    model = Model.from_config(config)
    if args.save_placement or args.benchmark:
        from nova.checks.flash_bench import benchmark, calibrate, inventory
    if args.save_placement:
        if args.calibration:
            sample = model.default_chat_prompt(args.calibration.read_text(encoding = "utf-8"))
            ids = tokenizer.encode(sample, encode_special_tokens = True)
        else:
            ids = inventory(tokenizer, "Amber", 512)
        if not 64 <= ids.shape[-1] <= args.context - 2:
            parser.error("Calibration must have at least 64 tokens and fit the context with two tokens to spare")
    cache = Cache(model, args.context, max_batch_size = 1, recurrent_dtype = torch.float32)
    checks = [
        ("What is the capital of France? Reply with only the city name.", "Paris"),
        ("Read this carefully. We are testing basic arithmetic with a very short and precise answer. "
         "Please do not include any explanation or any punctuation. What is 17 times 19? "
         "Answer with the number alone.", "323"),
    ]
    with torch.inference_mode():
        try:
            print(f"Loading {config.architecture} on {torch.cuda.get_device_name(0)}", flush = True)
            started = time.monotonic()
            model.load(device = "cuda:0", max_batch_size = 1, max_chunk_size = args.chunk)
            blocks = model.modules[model.first_block_idx:model.last_kv_module_idx + 1]
            layers = [b.mlp for b, spec in zip(blocks, config.layer_specs, strict = True)
                      if spec["ffn_type"] == "moe"]
            resident = config.moe_num_experts - args.cpu_experts
            if not layers or any(m.cpu_split_first != resident for m in layers):
                raise RuntimeError("The requested expert split was not applied to every MoE layer")
            if args.fast_3090 and any(not m.support_quant_paths or m._split_dynamic or
                                      "variants" not in m.cpu_host.specs[m.cpu_layer_idx] for m in layers):
                raise RuntimeError("The fast preset requires mixed CPU rates and uniform GPU rates on every layer")
            if args.adaptive_3090 and any(m._flash_cache is None or not (m._flash_groups or m.support_quant_paths)
                                          for m in layers):
                raise RuntimeError("Adaptive Flash caching was not initialized on every layer")
            detail = (f"{layers[0]._flash_cache.size} GPU slots per layer also backed in RAM" if args.adaptive_3090 else
                      f"{sum(m.support_quant_paths for m in layers)} with uniform GPU rates")
            print(f"Loaded in {time.monotonic() - started:.1f} s, {len(layers)} MoE layers, "
                  f"{resident} GPU / {args.cpu_experts} CPU-only per layer, {detail}", flush = True)
            generator = Generator(model = model, cache = cache, tokenizer = tokenizer, max_batch_size = 1,
                                  max_chunk_size = args.chunk, recurrent_cache_size = 512 * 1024**2)
            if args.save_placement:
                calibrate(generator, layers, ids, args.save_placement)
            if args.benchmark:
                benchmark(generator, tokenizer)
                if args.turbo_3090:
                    plans = [m._flash_decode[1] for m in layers if getattr(m, "_flash_decode", None)]
                    print(f"Flash shortcut active on {sum(p is not None for p in plans)}/{len(layers)} layers, "
                          f"{sum(p is not None and p.ready for p in plans)} using CUDA graphs", flush = True)
                    from exllamav3.modules import nova_flash_decode as fd, transformer
                    dsa = [b.attn for b in blocks if getattr(b.attn, "qsa_indexer", None) is not None]
                    def slot_count(regime):
                        return sum(any((1, 1, regime) in getattr(plan, "slot_widths", {})
                                       for plan in a.bc_attn.values()) for a in dsa)

                    wide = transformer._flash_wide and fd._row_kernels() is not None
                    queued = sum(m._flash_cache.queue is not None for m in layers)
                    print(f"DSA decode slots dense {slot_count(0)}/{len(dsa)}, sparse {slot_count(1)}/{len(dsa)}, "
                          f"wide residual kernels available {wide}, "
                          f"async refresh {queued}/{len(layers)}", flush = True)
                if args.adaptive_3090:
                    fills = sum(m._flash_cache.fills for m in layers)
                    if not fills:
                        raise RuntimeError("No experts were cached during the benchmark")
                    print(f"Reused {fills} streamed expert transfers to fill GPU slots", flush = True)
                    moves = sum(m._flash_cache.promotions for m in layers)
                    print(f"Copied {moves} additional experts during generation", flush = True)
            for prompt, expected in checks:
                answer, stats = generator.generate(
                    prompt = model.default_chat_prompt(prompt), encode_special_tokens = True,
                    completion_only = True, max_new_tokens = 96, sampler = GreedySampler(),
                    stop_conditions = config.eos_token_id_list, return_last_results = True,
                )
                # The native tokenizer may include a reasoning prefix in the completion.
                for tag in ("[/THINK]", "</think>"):
                    answer = answer.rpartition(tag)[2]
                if "[THINK]" in answer or "<think>" in answer:
                    raise RuntimeError("Generation ended inside the reasoning prefix")
                answer = answer.strip()
                print(f"{stats['prompt_tokens']} prompt tokens, {stats['new_tokens']} generated, "
                      f"{stats['time_prefill']:.2f} s prefill, {stats['time_generate']:.2f} s generation, "
                      f"answer {answer!r}", flush = True)
                if answer.rstrip(".") != expected:
                    raise RuntimeError(f"Expected {expected!r}")
            print(f"PASS. Peak allocated CUDA memory {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
        finally:
            model.unload()


if __name__ == "__main__":
    main()
