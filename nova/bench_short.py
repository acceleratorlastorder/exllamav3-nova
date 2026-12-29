"""Replay the twelve short Nova code and prose prompts on a local TabbyAPI worker."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from time import perf_counter
from uuid import uuid4

import requests
from tokenizers import Tokenizer

from nova.bench import fit_prompt, loopback, stream_usage


MARKER = "TEMPLATE_PLACEHOLDER"
TOPICS = (
    "Implement a compact Python interval index with overlap queries and unit tests, including half-open endpoints.",
    "Write the opening scene of a mystery in which two lighthouse keepers disagree on which light they can see.",
    "Implement a TypeScript reducer for a multi-track audio editor, with undo, redo and a sample test.",
    "Write a travel essay about an overnight train that changes its destination with every stop.",
    "Implement a Rust ring buffer for generically typed sensor samples with examples of wraparound and overflow.",
    "Write a scene in French in which a family-owned bakery saves a traditional recipe on the last day of winter.",
    "Build a Python streaming log analyzer with per-customer rolling windows, deterministic ties and fixtures.",
    "Write a candid letter from an apprentice violin maker explaining how they repaired a damaged instrument.",
    "Implement a TypeScript task scheduler with deadlines, priorities, cancellation, and unit tests.",
    "Write a natural scene of dialogue in Spanish between two explorers discussing the weather on an alien moon.",
    "Write a self-contained Rust parser for a small configuration language with comments, errors and table-driven tests.",
    "Write a first-person account of a wildlife photographer following a fox through a city park at dawn.",
)
NOTES = ("night shift", "copper", "map room", "blue glass", "rising tide",
         "dispatch", "recording", "ledger", "island", "thirty seconds")


def cases(tokenizer, template, reverse):
    # Reverse within each output budget, keeping the order of the two groups fixed.
    for group, limit in ((range(4), 192), (range(4, len(TOPICS)), 256)):
        for i in reversed(group) if reverse else group:
            kind = "code" if i % 2 == 0 else "prose"
            start = (f"Workshop assignment {i+1}. {TOPICS[i]}\n"
                     "Optional names and details from the workshop notes are listed below. Use only what fits.\n")
            fill = "".join(f"{n+1} | {note} | {kind} | {i+n+17}\n" for n, note in enumerate(NOTES * 8))
            end = (f"\nDiscard any partial last note. {TOPICS[i]} "
                   "Aim for at least 800 words or 100 lines of code. Start directly.")
            # The original workshop used five attempts before padding. A sixth
            # attempt can move the cutoff by one word at a tokenizer boundary.
            yield f"{kind}{i//2+1}", limit, fit_prompt(tokenizer, template, 512, start, fill, end, attempts=5)


def run(client, url, model, tokenizer, reverse):
    def body(text, limit):
        return dict(model=model, messages=[dict(role="user", content=text)], temperature=0,
                    max_tokens=limit, stream=True, stream_options=dict(include_usage=True))

    with client.post(url + "/apply-template", json=body(MARKER, 256),
                     timeout=(5, 30), allow_redirects=False) as response:
        if response.status_code != 200:
            raise RuntimeError(f"Template HTTP status {response.status_code}")
        template = response.json()["prompt"]
    if template.count(MARKER) != 1:
        raise RuntimeError("Unexpected template")

    tokens = seconds = 0
    for name, limit, prompt in cases(tokenizer, template, reverse):
        payload = dict(body(prompt, limit), cache_salt=uuid4().hex)
        text = []
        start = perf_counter()
        _, first, usage = stream_usage(client, url, payload, 512, True, on_text=text.append)
        elapsed = perf_counter() - start
        n, duration = usage["completion_tokens"], usage["completion_time"]
        if type(n) is not int or n != limit:
            raise RuntimeError(f"{name} expected {limit} output tokens, received {n}")
        if type(duration) not in (int, float) or not isfinite(duration) or duration <= 0:
            raise RuntimeError("Expected a positive completion_time")
        tokens += n
        seconds += duration
        row = dict(case=name, tokens=n, seconds=duration, first_ms=first, wall_seconds=elapsed,
                   prompt_sha256=sha256(prompt.encode()).hexdigest(),
                   output_sha256=sha256("".join(text).encode()).hexdigest())
        print(json.dumps(row), flush=True)
    print(json.dumps(dict(tokens=tokens, seconds=seconds, tokens_per_second=tokens / seconds)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=loopback, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True, help="Path to the model's tokenizer.json")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with requests.Session() as client:
        client.trust_env = False
        run(client, args.url, args.model, Tokenizer.from_file(args.tokenizer), args.reverse)


if __name__ == "__main__":
    main()
