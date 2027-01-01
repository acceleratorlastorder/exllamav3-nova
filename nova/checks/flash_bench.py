"""Reproducible uncached Flash prompts and optional static placement calibration."""

import hashlib
import json
import time


def inventory(tokenizer, name, size):
    import torch

    start = tokenizer.encode(
        f"<s>[INST]{name} field notes. The following inventory covers multiple storehouses on the coast. ",
        encode_special_tokens = True)
    end = tokenizer.encode(
        " Based on this excerpt, write a detailed report about the inventory, schedules and tradeoffs "
        "in at least 400 words.[/INST]", encode_special_tokens = True)
    locations = ("West Pier", "Northern Wharf", "East Market", "Hill Road", "Council Square", "Canal Street",
                 "Lighthouse", "South Bay", "Old Town", "Dry Dock", "River Bridge", "Granary", "Market Hall")
    goods = ("flour", "seed potatoes", "green tea", "wool", "timber", "glass", "coffee", "milk",
             "stone", "copper", "silk", "oranges", "salt", "cotton", "iron", "rice")
    lines = []
    for i in range(size // 20 + 16):
        j = i + ord(name[0])
        lines.append(f"On day {i + 1}, the team at {locations[j % len(locations)]} logged "
                     f"{j * 17 % 97 + 7} units of {goods[j % len(goods)]} and shipped "
                     f"{j * 31 % 29 + 1} crates to {locations[(j + 3) % len(locations)]}.")
    n = size - start.shape[-1] - end.shape[-1]
    ids = torch.cat((start, tokenizer.encode(" ".join(lines))[:, :n], end), dim = 1)
    if ids.shape != (1, size):
        raise RuntimeError(f"Could not build {size}-token prompt")
    return ids.contiguous()


def measure(generator, ids, count):
    import torch
    from exllamav3 import GreedySampler, Job

    job = Job(input_ids = ids, max_new_tokens = count, stop_conditions = [], sampler = GreedySampler())
    torch.cuda.synchronize()
    start = time.perf_counter()
    generator.enqueue(job)
    first, last = None, None
    while generator.num_remaining_jobs():
        for result in generator.iterate():
            if result["stage"] == "error":
                raise result["error"]
            if first is None and result["stage"] == "streaming" and job.new_tokens:
                first = time.perf_counter() - start
            if result["eos"]:
                last = result
    torch.cuda.synchronize()
    if not last or first is None or last["cached_tokens"] or last["new_tokens"] != count:
        raise RuntimeError("Expected a complete, uncached generation")
    if last["prompt_tokens"] != ids.numel():
        raise RuntimeError("Unexpected prompt length")
    elapsed = time.perf_counter() - start
    return dict(prompt_tokens = last["prompt_tokens"], cached_tokens = last["cached_tokens"],
                new_tokens = count, time_prefill = last["time_prefill"], time_generate = last["time_generate"],
                ttft = first, elapsed = elapsed,
                pp = last["prompt_tokens"] / last["time_prefill"], tg = count / last["time_generate"],
                peak_allocated_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                free_gib = round(torch.cuda.mem_get_info()[0] / 1024**3, 3),
                text_hash = hashlib.sha256(last["full_completion"].encode()).hexdigest()[:14])


def benchmark(generator, tokenizer):
    # The first request warms compilation and allocations. Distinct beginnings
    # and the cached_tokens check guard against accidental prefix reuse.
    jobs = [("Amber", 512, 8), ("Blue", 512, 128), ("Coral", 512, 128),
            ("Dawn-2048", 2048, 16), ("Echo-4096", 4096, 64), ("Lake-8192", 8192, 64)]
    short = []
    for name, size, count in jobs:
        row = measure(generator, inventory(tokenizer, name, size), count)
        print(json.dumps(dict(name = name, warmup = name == "Amber", **row)), flush = True)
        if count == 128:
            short.append(row)
    pp = sum(r["prompt_tokens"] for r in short) / sum(r["time_prefill"] for r in short)
    tg = sum(r["new_tokens"] for r in short) / sum(r["time_generate"] for r in short)
    print(f"512 in / 128 out, two fresh runs, {pp:.2f} prefill t/s, {tg:.2f} generation t/s", flush = True)


def calibrate(generator, layers, ids, destination):
    from exllamav3.model.moe_mixed import placement_mask

    if ids.shape[-1] < 64:
        raise ValueError("Provide at least 64 calibration tokens")
    print(f"Calibrating on {ids.shape[-1]} tokens", flush = True)
    masks = {}
    for layer in layers:
        layer._flash_counts = [0] * layer.num_experts
    try:
        # Only the prefill histogram contributes. Never persist text or logits.
        measure(generator, ids, 2)
        for layer in layers:
            spec = layer.cpu_host.specs[layer.cpu_layer_idx]
            resident = layer.cpu_split_first
            rates = [(u.inner.K, d.inner.K) for u, d in zip(layer.ups, layer.downs, strict = True)]
            rates.extend([None] * spec["num_experts"])
            for variant in spec["variants"]:
                pair = tuple(variant["proj_dims"][p][2] for p in ("u", "d"))
                for expert in variant["ids"]:
                    rates[resident + expert] = pair
            perm = layer._split_perm or list(range(layer.num_experts))
            masks[layer.key] = placement_mask(rates, layer._flash_counts, perm, resident)
    finally:
        for layer in layers:
            del layer._flash_counts
    with destination.open("x", encoding = "utf-8") as file:
        json.dump(masks, file)
    print(f"Saved placement for {len(masks)} layers to {destination}. Apply on the next load.", flush = True)
