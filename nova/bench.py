"""Measure fresh and repeated synthetic prompts on a private local TabbyAPI instance."""
import argparse
from ipaddress import ip_address
import json
from math import isfinite
from statistics import median
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

import requests
from tokenizers import Tokenizer


def loopback(value):
    target = urlsplit(value)
    try:
        local = target.hostname == "localhost" or ip_address(target.hostname).is_loopback
    except ValueError:
        local = False
    if (not local or target.scheme not in ("http", "https") or target.username is not None
            or target.query or target.fragment or target.path.rstrip("/") != "/v1"):
        raise argparse.ArgumentTypeError("Supply a loopback TabbyAPI base URL ending in /v1")
    return value.rstrip("/")


def sized(tokenizer, template, count, seed):
    start = f"Batch {seed:06d}. Read this code.\n"
    end = "\nReturn only OK."
    fill = "".join(
        f"def get_value_{i}(db, key):\n    return db.get(key, {i})  # entry {i} from table {i%31}\n\n"
        for i in range(count // 10 + 35)
    )
    return fit_prompt(tokenizer, template, count, start, fill, end)


def fit_prompt(tokenizer, template, count, start, fill, end, attempts=6):
    """Adjust the filler, keeping the instructions and rendered token count fixed."""
    ids = tokenizer.encode(fill, add_special_tokens=False).ids

    def size(text):
        return len(tokenizer.encode(template.replace("TEMPLATE_PLACEHOLDER", text)).ids)

    cut = count - size(start + end)
    for _ in range(attempts):
        if not 0 < cut <= len(ids):
            break
        text = start + tokenizer.decode(ids[:cut], skip_special_tokens=False) + end
        error = count - size(text)
        if error == 0:
            return text
        cut += error
    head = start + tokenizer.decode(ids[:max(0, cut - 10)], skip_special_tokens=False)
    for pad in range(24):
        text = head + " ." * pad + end
        if size(text) == count:
            return text
    raise ValueError(f"Could not build an exact {count}-token prompt with this template")


def stream_usage(client, url, payload, count, fresh, on_text=None, on_content=None):
    t0 = perf_counter()
    first = usage = None
    with client.post(url + "/chat/completions", stream=True, json=payload,
                     timeout=(5, 300), allow_redirects=False) as response:
        if response.status_code != 200:
            raise RuntimeError(f"Chat HTTP status {response.status_code}")
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError("Server error in chat stream")
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                for key in ("content", "reasoning_content", "reasoning"):
                    if delta.get(key):
                        if first is None:
                            first = (perf_counter() - t0) * 1000
                        if on_text is not None:
                            on_text(delta[key])
                        if key == "content" and on_content is not None:
                            on_content(delta[key])
        else:
            raise RuntimeError("Incomplete stream")
    if first is None or not usage or usage["prompt_tokens"] != count:
        raise RuntimeError("Missing output, usage or exact prompt count")
    reuse = usage["prompt_tokens_details"]["cached_tokens"]
    if not 0 <= reuse < count or (fresh and reuse):
        raise RuntimeError("Unexpected cache reuse. Check support for cache_salt.")
    return reuse, first, usage


def measure(client, url, payload, count, fresh, engine_rate=False):
    reuse, first, usage = stream_usage(client, url, payload, count, fresh)
    if engine_rate:
        rate = usage.get("prompt_tokens_per_sec")
        if not fresh or type(rate) not in (float, int) or not isfinite(rate) or rate <= 0:
            raise RuntimeError("Expected a fresh prompt with a positive prompt_tokens_per_sec")
        return reuse, first, rate
    return reuse, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=loopback, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 4096])
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--engine-rate", action="store_true",
                        help="Append median engine prefill tokens/s on fresh prompts")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) < 1:
        parser.error("Use positive sizes and repeat count")
    tokenizer = Tokenizer.from_file(args.tokenizer)

    def body(text):
        return {"model": args.model, "messages": [{"role": "user", "content": text}],
                "temperature": 0, "reasoning_budget_tokens": 0, "max_tokens": 8,
                "stream": True, "stream_options": {"include_usage": True}}

    with requests.Session() as client:
        client.trust_env = False
        with client.post(args.url + "/apply-template", json=body("TEMPLATE_PLACEHOLDER"),
                         timeout=(5, 30), allow_redirects=False) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Template HTTP status {r.status_code}")
            template = r.json()["prompt"]
        if template.count("TEMPLATE_PLACEHOLDER") != 1:
            raise RuntimeError("Unexpected template")
        warmup = args.sizes[-1]
        measure(client, args.url, dict(body(sized(tokenizer, template, warmup, 1)),
                                      cache_salt=uuid4().hex), warmup, True)
        suffix = ",fresh_prefill_tps" if args.engine_rate else ""
        print("tokens,pairs,fresh_ttft_ms,repeat_ttft_ms,min_cached,max_cached" + suffix, flush=True)
        for n in args.sizes:
            cold, repeated, cached, rates = [], [], [], []
            for i in range(args.repeats):
                payload = body(sized(tokenizer, template, n, 210000 + i * 10000 + n))
                payload["cache_salt"] = uuid4().hex
                result = measure(client, args.url, payload, n, True, engine_rate=args.engine_rate)
                cold.append(result[1])
                if args.engine_rate:
                    rates.append(result[2])
                hit, elapsed = measure(client, args.url, payload, n, False)
                repeated.append(elapsed)
                cached.append(hit)
            suffix = f",{median(rates):.2f}" if rates else ""
            print(f"{n},{len(cold)},{median(cold):.2f},{median(repeated):.2f},"
                  f"{min(cached)},{max(cached)}{suffix}", flush=True)


if __name__ == "__main__":
    main()
