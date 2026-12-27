"""The optional throughput column must come from a fresh prompt's usage event."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("requests")
pytest.importorskip("tokenizers")
from nova.bench import measure

pytestmark = pytest.mark.nogpu


def client(rate, cache=0):
    usage = {"prompt_tokens": 32768, "prompt_tokens_details": {"cached_tokens": cache}}
    if rate is not None:
        usage["prompt_tokens_per_sec"] = rate
    events = [{"choices": [{"delta": {"reasoning_content": "OK"}}]}, {"usage": usage}]
    lines = [b"data: " + json.dumps(e).encode() for e in events] + [b"data: [DONE]"]
    response = SimpleNamespace(status_code=200, iter_lines=lambda chunk_size: iter(lines))
    return SimpleNamespace(post=lambda *args, **kwargs: nullcontext(response))


def test_fresh_rate_and_legacy_pair():
    cached, _, rate = measure(client(5500.25), "", {}, 32768, True, engine_rate=True)
    assert (cached, rate) == (0, 5500.25)
    assert len(measure(client(None), "", {}, 32768, True)) == 2
    assert measure(client(None, 32512), "", {}, 32768, False)[0] == 32512


@pytest.mark.parametrize("invalid", [None, -1, 0, True, "12", float("inf"), float("nan")])
def test_bad_engine_rate_is_never_estimated(invalid):
    with pytest.raises(RuntimeError, match="prompt_tokens_per_sec"):
        measure(client(invalid), "", {}, 32768, True, engine_rate=True)


def test_cached_tokens_disqualify_fresh_rate():
    with pytest.raises(RuntimeError, match="cache reuse"):
        measure(client(9000, 256), "", {}, 32768, True, engine_rate=True)
