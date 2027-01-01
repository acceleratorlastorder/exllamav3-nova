"""Load the Mistral 5 Flash text checkpoint, run two greedy checks and unload it."""

import argparse
import time


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model_dir")
    parser.add_argument("--cpu-experts", type = int, default = 464)
    parser.add_argument("--threads", type = int, default = 12)
    parser.add_argument("--context", type = int, default = 16384)
    args = parser.parse_args()

    import torch
    from exllamav3 import Cache, Config, Generator, GreedySampler, Model, Tokenizer

    config = Config.from_directory(args.model_dir)
    if config.architecture != "MistralLarge5ForCausalLM":
        parser.error("Expected a MistralLarge5ForCausalLM checkpoint")
    if not 0 < args.cpu_experts < config.moe_num_experts or args.threads < 1:
        parser.error("Select a positive worker count and leave at least one expert on each device")
    config.infer_params.moe_cpu_split = args.cpu_experts
    config.infer_params.moe_cpu_offload = 0
    config.infer_params.moe_cpu_threads = args.threads
    config.infer_params.moe_cpu_pinned_arena = False
    tokenizer = Tokenizer.from_config(config)
    model = Model.from_config(config)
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
            model.load(device = "cuda:0", max_batch_size = 1, max_chunk_size = 512)
            blocks = model.modules[model.first_block_idx:model.last_kv_module_idx + 1]
            layers = [b.mlp for b, spec in zip(blocks, config.layer_specs, strict = True)
                      if spec["ffn_type"] == "moe"]
            resident = config.moe_num_experts - args.cpu_experts
            if not layers or any(m.cpu_split_first != resident for m in layers):
                raise RuntimeError("The requested expert split was not applied to every MoE layer")
            print(f"Loaded in {time.monotonic() - started:.1f} s, {len(layers)} MoE layers, "
                  f"{resident} GPU / {args.cpu_experts} CPU per layer, "
                  f"{sum(m.support_quant_paths for m in layers)} with uniform GPU rates", flush = True)
            generator = Generator(model = model, cache = cache, tokenizer = tokenizer, max_batch_size = 1,
                                  max_chunk_size = 512, recurrent_cache_size = 512 * 1024**2)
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
