"""Exercise the short-prompt runner without a server or model."""
from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("requests")
pytest.importorskip("tokenizers")
from nova import bench_short as bench

pytestmark = pytest.mark.nogpu


class Chars:
    def encode(self, text, **kwargs):
        return NS(ids=list(text))

    def decode(self, ids, **kwargs):
        return "".join(ids)


@pytest.mark.parametrize("reverse", [False, True])
def test_short_cases_match_across_orders(capsys, reverse):
    template = "[" + bench.MARKER + "]"
    original = list(bench.cases(Chars(), template, False))
    expected = original[:4][::-1] + original[4:][::-1] if reverse else original
    assert len(set(prompt for _, _, prompt in original)) == 12
    salts = set()

    def post(url, json, **kwargs):
        assert not kwargs["allow_redirects"]
        if url.endswith("/apply-template"):
            return nullcontext(NS(status_code=200, json=lambda: dict(prompt=template)))
        _, limit, prompt = expected[len(salts)]
        assert json["messages"] == [dict(role="user", content=prompt)]
        assert len(template.replace(bench.MARKER, prompt)) == 512
        assert json["temperature"] == 0 and json["max_tokens"] == limit
        salts.add(json["cache_salt"])
        return stream(limit=limit)

    bench.run(NS(post=post), "server", "test", Chars(), reverse)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    summary = rows.pop()
    assert len(salts) == len(rows) == 12
    assert [row["case"] for row in rows] == [name for name, _, _ in expected]
    assert all(row["output_sha256"] == sha256(b"thinkanswer").hexdigest() for row in rows)
    assert summary == dict(tokens=2816, seconds=12.0, tokens_per_second=2816 / 12)


def stream(limit=192, cached=0, seconds=1.0, error=False):
    usage = dict(completion_tokens=limit, completion_time=seconds, prompt_tokens=512,
                 prompt_tokens_details=dict(cached_tokens=cached))
    events = [dict(choices=[dict(delta={k: v})]) for k, v in (("reasoning_content", "think"), ("content", "answer"))]
    events.append(dict(usage=usage))
    if error:
        events.append(dict(error="failure"))
    lines = [b"data: " + json.dumps(e).encode() for e in events] + [b"data: [DONE]"]
    return nullcontext(NS(status_code=200, iter_lines=lambda chunk_size: iter(lines)))


@pytest.mark.parametrize("bad", [dict(cached=1), dict(limit=191), dict(seconds=0), dict(seconds=float("nan")),
                                 dict(seconds=True), dict(error=True)])
def test_short_rejects_invalid_measurement(bad):
    def post(url, **kwargs):
        if url.endswith("/apply-template"):
            return nullcontext(NS(status_code=200, json=lambda: dict(prompt=bench.MARKER)))
        return stream(**bad)

    with pytest.raises(RuntimeError):
        bench.run(NS(post=post), "server", "test", Chars(), False)
