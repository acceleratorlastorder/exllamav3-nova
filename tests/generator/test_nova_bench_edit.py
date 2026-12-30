"""Exercise the edit benchmark with a character tokenizer and local fake responses."""
from contextlib import nullcontext
import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("requests")
pytest.importorskip("tokenizers")
from nova import bench_edit as bench

pytestmark = pytest.mark.nogpu


class Chars:
    def encode(self, text, **kwargs):
        return NS(ids=list(text))

    def decode(self, ids, **kwargs):
        return "".join(ids)


def test_rendered_offset_and_same_length():
    template = "prior history " * 42 + bench.MARKER + " end"
    a, b = bench.pair(Chars(), template, 16384, 12288)
    assert a[1] != b[1] and a[1] in a[0] and b[1] in b[0]
    x, y = (template.replace(bench.MARKER, v[0]) for v in (a, b))
    assert len(x) == len(y) == 16384
    assert x[:12288] == y[:12288] and x[12288] != y[12288]
    assert x[12289:] == y[12289:]


@pytest.mark.parametrize("content,correct", [("12345678", True), ("", False), ("87654321", False)])
def test_only_final_answer_is_graded(content, correct):
    usage = dict(prompt_tokens=16384, prompt_tokens_details=dict(cached_tokens=12288), completion_tokens=30)
    parts = [{"reasoning_content": "12345678"}, {"content": content}]
    events = [dict(choices=[dict(delta=part)]) for part in parts] + [dict(usage=usage)]
    lines = [b"data: " + json.dumps(e).encode() for e in events] + [b"data: [DONE]"]
    client = NS(post=lambda *a, **kw: nullcontext(NS(status_code=200, iter_lines=lambda **kw: iter(lines))))
    row = bench.send(client, "test", "model", [], "salt", bench.MARKER, "x", "12345678", 16384, False, "edit")
    assert row["correct"] is correct and row["cached"] == 12288


def test_changed_token_cannot_be_reused(monkeypatch):
    monkeypatch.setattr(bench, "render", lambda *args: bench.MARKER)
    seen = []

    def send(*args):
        seen.append(args[4])
        return dict(cached=12289 if args[-1] == "edit" else 0)

    monkeypatch.setattr(bench, "send", send)
    with pytest.raises(RuntimeError, match="changed token"):
        list(bench.run(None, None, None, Chars(), [16384], False))
    assert len(seen) == 3 and len(set(seen)) == 1
