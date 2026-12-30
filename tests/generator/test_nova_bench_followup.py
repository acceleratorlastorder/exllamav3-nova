"""Check benchmark matching, cache expectations and answer grading without a server."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("requests")
pytest.importorskip("tokenizers")
from nova import bench_followup as bench
from nova import bench_edit

pytestmark = pytest.mark.nogpu


class Chars:
    def encode(self, text, **kwargs):
        return NS(ids=list(text))

    def decode(self, ids, **kwargs):
        return "".join(ids)


def test_followup_lengths_and_repeats():
    cases = list(bench.prompts(Chars(), bench_edit.MARKER))
    _, _, base, _, _ = cases[0]
    timings = [row for row in cases if row[0].startswith("timing")]
    n = len(bench.SIZES)
    assert len(timings) == 2 * n
    assert [v[1] for v in timings[:n]] == [v[1] for v in reversed(timings[n:])]
    assert len({row[2] for row in timings}) == 2 * n
    for label, size, text, expected, hit in cases:
        assert len(text) == bench.PREFIX + size and text.startswith(base)
        if label in ("answer", "repeat"):
            assert expected in text and len(expected) == 8
        else:
            assert expected is None
        if label == "repeat":
            assert hit % 256 == 0 and 2 <= len(text) - hit <= 257
        else:
            assert hit == (0 if label == "prime" else bench.PREFIX)


def test_edits_expect_previous_page_only_before_boundary(monkeypatch):
    monkeypatch.setattr(bench, "render", lambda *a: bench_edit.MARKER)
    monkeypatch.setattr(bench, "pair", lambda *a: (("order A", "1"), ("order B", "2")))
    monkeypatch.setattr(bench, "send", lambda *a: dict(case=a[-1], answer=a[7], salt=a[4]))
    rows = list(bench.edits(None, None, None, None, bench_edit.MARKER))
    assert len(rows) == 12 and len({r["salt"] for r in rows}) == 3
    edits = [r for r in rows if r["case"] == "edit"]
    assert [r["expected_cached"] for r in edits] == [25088, 25856, 25856]
    assert all(r["answer"] == "2" for r in edits)


def test_truncated_timing_probe_is_ungraded(monkeypatch):
    def stream(client, url, body, count, fresh, on_content):
        assert body["max_tokens"] == 8
        on_content("partial")
        return 24576, 123, dict(completion_tokens=8)

    monkeypatch.setattr(bench_edit, "stream_usage", stream)
    row = bench.send(None, None, None, [], "salt", bench_edit.MARKER, "text", None,
                     25000, False, "timing", limit=8)
    assert row["correct"] is None


@pytest.mark.parametrize("answer,tokens,correct", [
    ("exact", 256, True), ("exact", 255, False), ("", 256, False), ("Exact", 256, False),
])
def test_copy_check_requires_full_verbatim_output(monkeypatch, answer, tokens, correct):
    monkeypatch.setattr(bench, "copy_prompts", lambda *args: [(3, "prompt", 700, "exact suffix")])
    requests = []

    def post(url, json, **kwargs):
        requests.append(json)
        seed = len(requests) == 1
        usage = dict(prompt_tokens=bench.PREFIX + (32 if seed else 700), completion_tokens=tokens,
                     prompt_tokens_details=dict(cached_tokens=0 if seed else bench.PREFIX))
        result = dict(usage=usage, choices=[dict(text=answer)])
        return nullcontext(NS(status_code=200, json=lambda: result))

    rows = list(bench.copies(NS(post=post), "url", "model", None, bench_edit.MARKER, "seed"))
    assert rows[0]["correct"] is correct
    assert rows[0]["cached"] == rows[0]["expected_cached"] == bench.PREFIX
    assert requests[0]["cache_salt"] == requests[1]["cache_salt"]
    assert [r["max_tokens"] for r in requests] == [2, 256]
