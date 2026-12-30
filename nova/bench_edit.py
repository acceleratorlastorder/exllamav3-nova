"""Test prefix reuse and exact answer IDs after editing a long prompt on local TabbyAPI."""
import argparse
import json
from hashlib import sha256
from random import Random
from time import perf_counter
from uuid import uuid4

import requests
from tokenizers import Tokenizer

from nova.bench import fit_prompt, loopback, stream_usage


MARKER = "TEMPLATE_PLACEHOLDER"


def payload(model, history, text, salt):
    return dict(model=model, messages=history + [dict(role="user", content=text)],
                temperature=0, max_tokens=768, cache_salt=salt,
                stream=True, stream_options={"include_usage": True})


def render(client, url, model, history):
    with client.post(url + "/apply-template", json=payload(model, history, MARKER, "template"),
                     timeout=(5, 30), allow_redirects=False) as r:
        if r.status_code != 200:
            raise RuntimeError(f"Template HTTP status {r.status_code}")
        template = r.json()["prompt"]
    if template.count(MARKER) != 1:
        raise RuntimeError("Expected one prompt placeholder")
    return template


def pair(tokenizer, template, count, position):
    """Put the first changed token at an exact zero-based offset in the rendered conversation."""
    rng = Random(position + 830)
    a, b = rng.sample(range(10000000, 99999999), 2)
    start = (f"Shipping department reference archive {position}. Each customer has a single eight-digit order number.\n"
             f"Customer A order number {a}.\nCustomer B order number {b}.\n"
             "The following inventory list contains no customer order numbers.\n")
    fill = "".join(f"Item {i} bin {rng.randrange(99000)} stored {rng.randrange(999)} units of product "
                   f"{rng.randrange(1000000)}.\n" for i in range(count // 12))
    end = "\nEnd inventory. Return only the eight digits of the order number for the customer selected above. No other text."
    note = "\nSelected customer for this query is A. Ignore the following packing notes until end of inventory.\n"
    target = position - 5
    for _ in range(4):
        prefix = fit_prompt(tokenizer, template, target, start, fill, "\n")
        first = fit_prompt(tokenizer, template, count, prefix + note, fill, end)
        changed = first.replace("query is A.", "query is B.")
        ids = [tokenizer.encode(template.replace(MARKER, text)).ids for text in (first, changed)]
        if any(len(row) != count for row in ids):
            raise ValueError("Both variants must have the requested token count")
        offset = next(i for i, (x, y) in enumerate(zip(*ids)) if x != y)
        if offset == position:
            return (first, str(a)), (changed, str(b))
        target += position - offset
    raise ValueError(f"Cannot place edit at token {position}")


def send(client, url, model, history, salt, template, text, expected, count, fresh, label, *, limit=768):
    body = payload(model, history, text, salt)
    body["max_tokens"] = limit
    parts = []
    start = perf_counter()
    reuse, first, usage = stream_usage(client, url, body, count, fresh, on_content=parts.append)
    wall = perf_counter() - start
    answer = "".join(parts).strip()
    return dict(case=label, n=count, cached=reuse, first_ms=round(first, 2), wall_ms=round(1000*wall, 2),
                out=usage["completion_tokens"], correct=None if expected is None else answer == expected,
                prompt_hash=sha256(template.replace(MARKER, text).encode()).hexdigest())


def run(client, url, model, tokenizer, sizes, conversation=True):
    template = render(client, url, model, [])
    for n in sizes:
        salt = uuid4().hex
        position = ((n - 1) // 256 * 256 - 1) // 4096 * 4096
        a, b = pair(tokenizer, template, n, position)
        for label, (text, expected) in (("fresh", a), ("repeat", a), ("edit", b), ("edited_repeat", b)):
            row = send(client, url, model, [], salt, template, text, expected, n, label == "fresh", label)
            if label == "edit" and row["cached"] > position:
                raise RuntimeError("Reused the changed token")
            yield row
    if conversation:
        salt = uuid4().hex
        a, _ = pair(tokenizer, template, 25247, 24576)
        yield send(client, url, model, [], salt, template, *a, 25247, True, "conversation_seed")
        history = [dict(role="user", content=a[0]), dict(role="assistant", content=a[1])]
        follow = render(client, url, model, history)
        for n, position in ((39141, 38144), (25915, 25640)):
            a, b = pair(tokenizer, follow, n, position)
            for label, (text, expected) in (("follow", a), ("follow_edit", b)):
                row = send(client, url, model, history, salt, follow, text, expected, n, False, label)
                if label == "follow_edit" and row["cached"] > position:
                    raise RuntimeError("Reused the changed token")
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=loopback, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[25247, 32768, 49152, 98304])
    parser.add_argument("--no-conversation", action="store_true")
    args = parser.parse_args()
    if min(args.sizes) < 16384:
        parser.error("Use prompt lengths of at least 16,384 tokens for this benchmark")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    passed = True
    with requests.Session() as client:
        client.trust_env = False
        for row in run(client, args.url, args.model, tokenizer, args.sizes, not args.no_conversation):
            print(json.dumps(row), flush=True)
            passed &= row["correct"]
    if not passed:
        raise SystemExit("One or more order numbers were missing or incorrect")


if __name__ == "__main__":
    main()
