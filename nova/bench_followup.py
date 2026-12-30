"""Measure first output and check cache boundaries on short NemoChonk follow-ups."""
import argparse
from hashlib import sha256
import json
from random import Random
from uuid import uuid4

import requests
from tokenizers import Tokenizer

from nova.bench import fit_prompt, loopback
from nova.bench_copy import LIMIT, MARKER, prompt_and_suffix
from nova.bench_edit import pair, render, send


PREFIX = 24576
SIZES = (256, 257, 258, 272, 299, 349, 405, 459, 510, 514, 580, 706, 756,
         799, 954, 1124, 1443, 1699, 1965, 2260, 3219, 4079, 4097, 4893, 6144, 7960)


def prompts(tokenizer, template):
    """Prepare all prompts before timing so tokenization cannot cool the GPU between calls."""
    rng = Random(77772)
    fill = "".join(f"Bin {i} holds part {rng.randrange(10000)} with inventory {rng.randrange(200)}.\n"
                   for i in range(2300))
    start = "Inventory archive from last week. A separate dispatch ticket follows.\n"
    base = fit_prompt(tokenizer, template, PREFIX + 32, start, fill, "\nEnd of inventory.\n")

    def ticket(i, size):
        value = str(54000000 + ((i + 49) * 17429) % 7000000)
        begin = (base + f"\nDispatch ticket {i} for today. The exact parcel ID is {value}.\n"
                 "The following packing notes do not contain parcel IDs.\n")
        end = "\nReturn only the exact eight digits of the parcel ID for today. No extra text."
        return fit_prompt(tokenizer, template, PREFIX + size, begin, fill, end), value

    sizes = list(SIZES)
    Random(731).shuffle(sizes)
    yield "prime", 32, base, None, 0
    for batch, order in enumerate((sizes, reversed(sizes))):
        for size in order:
            text, _ = ticket(2500 + 100 * batch + sizes.index(size), size)
            yield f"timing_{batch}", size, text, None, PREFIX
    for i, size in enumerate((349, 514, 756, 1699, 4079, 7960)):
        text, value = ticket(1910 + i, size)
        yield "answer", size, text, value, PREFIX
        yield "repeat", size, text, value, PREFIX + (size - 2) // 256 * 256


def edits(client, url, model, tokenizer, template):
    """Switch the selected customer one token before, at and after the saved boundary."""
    seed, _ = pair(tokenizer, template, 25247, PREFIX)
    history = [dict(role="user", content=seed[0]), dict(role="assistant", content=seed[1])]
    follow = render(client, url, model, history)
    for position in (25855, 25856, 25857):
        salt = uuid4().hex
        a, b = pair(tokenizer, follow, 26070, position)
        for label, msg, hit in (("seed", seed, 0), ("follow", a, 25088),
                                ("edit", b, 25088 if position < 25856 else 25856),
                                ("edited_repeat", b, 25856)):
            fresh = label == "seed"
            row = send(client, url, model, [] if fresh else history, salt, template if fresh else follow,
                       *msg, 25247 if fresh else 26070, fresh, label)
            yield dict(row, position=position, expected_cached=hit)


def copy_prompts(tokenizer, template, base):
    """Place the seeded continuations after a reusable archive and a different packing list."""
    intro = template.split(MARKER)[0]
    fill = "".join(f"Packing line {j} area {j%23} bin {j*7}.\n" for j in range(500))
    for i in range(10):
        prompt, suffix = prompt_and_suffix(template, i)
        start = intro + base + f"\nShipment {i} contains only packing information.\n"
        end = "\nEnd inventory. The next text is the only document to copy.\n" + prompt[len(intro):]
        size = max(len(tokenizer.encode(start + end).ids) - PREFIX + 55, 1050 + i * 208)
        if (size - 1) % 256 <= 32:
            size += 55
        if size > 4096:
            raise ValueError("Template exceeds the supported short follow-up size")
        yield i, fit_prompt(tokenizer, MARKER, PREFIX + size, start, fill, end), size, suffix


def copies(client, url, model, tokenizer, template, base):
    salt = uuid4().hex

    def complete(text, limit):
        body = dict(model=model, prompt=text, temperature=0, max_tokens=limit, stream=False, cache_salt=salt)
        with client.post(url + "/completions", json=body, timeout=(5, 180), allow_redirects=False) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Completion HTTP status {r.status_code}")
            return r.json()

    cases = list(copy_prompts(tokenizer, template, base))
    seed = complete(template.replace(MARKER, base), 2)["usage"]
    if seed["prompt_tokens_details"]["cached_tokens"]:
        raise RuntimeError("The copy test must start with an empty cache for its salt")
    for i, prompt, size, suffix in cases:
        reply = complete(prompt, LIMIT)
        usage, answer = reply["usage"], reply["choices"][0]["text"]
        if usage["prompt_tokens"] != PREFIX + size:
            raise RuntimeError("Unexpected length for the rendered copy prompt")
        yield dict(case=f"copy_{i}", n=usage["prompt_tokens"], expected_cached=PREFIX,
                   cached=usage["prompt_tokens_details"]["cached_tokens"], out=usage["completion_tokens"],
                   correct=bool(answer) and usage["completion_tokens"] == LIMIT and suffix.startswith(answer),
                   prompt_hash=sha256(prompt.encode()).hexdigest(), output_hash=sha256(answer.encode()).hexdigest())


def run(client, url, model, tokenizer, with_copy=False):
    template = render(client, url, model, [])
    cases = list(prompts(tokenizer, template))
    salt = uuid4().hex
    for label, size, text, expected, hit in cases:
        row = send(client, url, model, [], salt, template, text, expected, PREFIX + size,
                   label == "prime", label, limit=8 if expected is None else 768)
        yield dict(row, expected_cached=hit)
    yield from edits(client, url, model, tokenizer, template)
    if with_copy:
        yield from copies(client, url, model, tokenizer, template, cases[0][2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=loopback, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--copy", action="store_true", help="Also check ten exact 256-token continuations")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    passed = True
    with requests.Session() as client:
        client.trust_env = False
        for row in run(client, args.url, args.model, tokenizer, args.copy):
            print(json.dumps(row), flush=True)
            passed &= row["cached"] == row["expected_cached"] and row["correct"] is not False
    if not passed:
        raise SystemExit("A cached prefix length or final answer differed from the expected value")


if __name__ == "__main__":
    main()
