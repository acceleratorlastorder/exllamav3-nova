"""Check ten synthetic NemoChonk continuations on a private, warmed TabbyAPI server."""
import argparse
import hashlib
import json
import math
from uuid import uuid4

import requests

from nova.bench import loopback


LIMIT = 256
MARKER = "TEMPLATE_PLACEHOLDER"


def prompt_and_suffix(template, i):
    """Use the same seeded answer prefix in either order. Preserve every space."""
    line = (
        lambda j: f"route-{i}{j:02d} | sector {j*71%37} | area {j*3+4} | checkpoint {101+j*11} | status active",
        lambda j: f"log.info('pack {i:02d}-{j:03d} contains %d elements', bins[{j*13+112}].count)",
        lambda j: json.dumps(dict(id=f"{i}-{j:02d}", name=f"shelf-{531+j*7}", priority=j%5, status="ready")),
        lambda j: f"station {i*250+j} reported a reading of {j*113+65} units before the morning service "
                  f"and {j*119+8} units after service.",
        lambda j: f"INSERT INTO samples(site, reading, revision) VALUES ({j+i*50}, {j*13+17}, {j%7});",
    )[i % 5]
    doc = "".join(line(j) + "\n" for j in range(36))
    split = doc.index(" ", doc.index("\n", 180) + 2)
    query = ("Return the entire text between the markers, including all lines, verbatim. "
             "Omit markers, commentary and Markdown fences.\nBEGIN\n" + doc + "END\n")
    prompt = template.replace(MARKER, query)
    if not prompt.endswith("[THINK]"):
        prompt += "[THINK]"
    return prompt + "I need to copy the text exactly as provided.[/THINK]" + doc[:split], doc[split:]


def grade(reply, suffix):
    usage = reply["usage"]
    if usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("Prompt reuse invalidates the measurement")
    seconds = usage["completion_time"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive generation time")
    n = usage["completion_tokens"]
    text = reply["choices"][0]["text"]
    return dict(exact=n == LIMIT and bool(text) and suffix.startswith(text), tokens=n,
                seconds=seconds, output_sha256=hashlib.sha256(text.encode()).hexdigest())


def run(client, url, model, reverse):
    def post(route, **kw):
        with client.post(url + route, json=dict(model=model, **kw),
                         timeout=(5, 180), allow_redirects=False) as r:
            if r.status_code != 200:
                raise RuntimeError(f"{route} returned HTTP {r.status_code}")
            return r.json()

    template = post("/apply-template", messages=[dict(role="user", content=MARKER)])["prompt"]
    if template.count(MARKER) != 1:
        raise ValueError("Expected exactly one template marker")
    rows = []
    for i in (reversed(range(10)) if reverse else range(10)):
        prompt, suffix = prompt_and_suffix(template, i)
        reply = post("/completions", prompt=prompt, temperature=0, stream=False,
                     max_tokens=LIMIT, cache_salt=uuid4().hex)
        row = dict(case=i, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), **grade(reply, suffix))
        rows.append(row)
        print(json.dumps(row), flush=True)
    passed = sum(row["exact"] for row in rows)
    rate = (sum(row["tokens"] for row in rows) / sum(row["seconds"] for row in rows)
            if passed == len(rows) else None)
    print(json.dumps(dict(exact=passed, total=len(rows), tokens_per_second=rate)))
    return passed == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, type=loopback)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with requests.Session() as client:
        client.trust_env = False
        if not run(client, args.url, args.model, args.reverse):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
