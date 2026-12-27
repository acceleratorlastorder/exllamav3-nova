"""Use the real Job and PageTable, including cache salts and MTP page limits."""
from types import SimpleNamespace
import pytest
from test_cache_salt import _StubGenerator, _prompt
import exllamav3.generator.job as jobs
from exllamav3.constants import PAGE_SIZE as P

pytestmark = pytest.mark.nogpu


def generator(chunk):
    gen = _StubGenerator(max_pages=32, max_chunk_size=chunk, mtp_draft=True, with_recurrent=True)
    gen._nova_copy = True

    def state(position=0):
        return SimpleNamespace(position=position, target=None, draft=None, free=lambda: None)

    def restore(stash, position):
        assert stash["pos"] == position
        return state(position)

    def stash(key, current, owner):
        gen.recurrent_cache.stash(key, {"pos": owner.sequences[0].kv_position})

    gen.recurrent_cache.put = stash
    gen.new_recurrent_state = state
    gen.recurrent_state_from_stashed = restore
    return gen


def run(gen, tokens, salt):
    job = gen.start_job(tokens, cache_salt=salt)
    start = job.sequences[0].kv_position
    assert job.recurrent_state.position == start
    gen.prefill_all(job)
    gen.assert_job_kv_owned_by_self(job)
    assert job.sequences[0].kv_position == tokens.shape[1] - 1
    job.deallocate_pages()
    return start


@pytest.mark.parametrize("chunk", [P, 2*P, 8*P])
@pytest.mark.parametrize("n", [P+1, 2*P, 2*P+1, 2*P+2, 4*P+1, 5*P+1])
def test_last_reusable_page(monkeypatch, chunk, n):
    monkeypatch.setattr(jobs, "_nova_mtp_boundary", True)
    gen = generator(chunk)
    ids = _prompt(n+3, offset=700)
    assert run(gen, ids[:, :n], "a") == 0
    assert run(gen, ids[:, :n], "a") == (n-2)//P*P
    assert run(gen, ids[:, :n], "b") == 0
    if n % P == 1:
        assert run(gen, ids, "a") == n-1
    assert not gen.cache.copy_log


@pytest.mark.parametrize("option,nova", [(False, True), (True, False)])
def test_preserve_original_schedule(monkeypatch, option, nova):
    monkeypatch.setattr(jobs, "_nova_mtp_boundary", option)
    gen = generator(8*P)
    gen._nova_copy = nova
    assert run(gen, _prompt(2*P+1, offset=700), "a") == 0
    assert [c[:2] for c in gen.model.prefill_calls] == [(0, 2*P)]
