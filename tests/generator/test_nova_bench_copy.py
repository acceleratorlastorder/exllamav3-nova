"""Exact-copy scores require a full response and no prompt reuse."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("requests")
pytest.importorskip("tokenizers")
from nova import bench_copy as bench

pytestmark = pytest.mark.nogpu


def response(text, cached=0, tokens=256):
    return dict(choices=[dict(text=text)], usage=dict(prompt_tokens_details=dict(cached_tokens=cached),
                                                     completion_time=0.5, completion_tokens=tokens))


def test_rejects_reuse_truncation_and_whitespace():
    expected = "   sample" * 100
    assert bench.grade(response(expected[:700]), expected)["exact"]
    for reply in [response(""), response(expected[:700].lstrip()), response(expected[:699], tokens=255)]:
        assert not bench.grade(reply, expected)["exact"]
    with pytest.raises(ValueError, match="reuse"):
        bench.grade(response(expected[:700], cached=1), expected)


@pytest.mark.parametrize("reverse,fail", [(False, False), (True, False), (True, True)])
def test_benchmark_order_and_failure(capsys, reverse, fail):
    template = "question " + bench.MARKER
    cases = dict(bench.prompt_and_suffix(template, i) for i in range(10))
    salts = set()
    def post(url, json, **opts):
        assert not opts["allow_redirects"]
        if url.endswith("/apply-template"):
            data = dict(prompt=template)
        else:
            assert json["temperature"] == 0 and json["max_tokens"] == 256
            salts.add(json["cache_salt"])
            suffix = cases[json["prompt"]]
            data = response("" if fail and len(salts) == 5 else suffix[:700])
        return nullcontext(SimpleNamespace(status_code=200, json=lambda: data))
    assert bench.run(SimpleNamespace(post=post), "server", "test", reverse) == (not fail)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    summary = rows.pop()
    assert len(salts) == len(cases) == 10
    assert [r["case"] for r in rows] == list(range(10))[::-1 if reverse else 1]
    assert summary["exact"] == (9 if fail else 10)
    assert summary["tokens_per_second"] == (None if fail else 512)
