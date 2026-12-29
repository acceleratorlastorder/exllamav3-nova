"""Single-job prompt copying with independent proposals and private MTP cache repair."""
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.generator import nova_draft
from exllamav3.generator.generator import Generator
from test_verify_sync import _mtp_generator

pytestmark = pytest.mark.nogpu


class Tokens:
    def __init__(self, n):
        self.ids = torch.arange(n).view(1, -1)

    def __len__(self):
        return self.ids.shape[1]

    def torch(self):
        return self.ids


def ready(g):
    g._nova_copy = g._nova_predraft = True
    g.num_draft_tokens, g.hybrid_draft_tokens, g.max_draft_tokens = 4, 15, 15
    g.hybrid_rounds = g.nova_skipped_rounds = 0
    g._draft_window_last = None
    g._draft_conf_round = {"previous": True}
    job = g.active_jobs[0]
    job.sequences = [NS(input_ids = Tokens(144), sequence_ids = Tokens(180))]
    job.new_tokens, job.max_new_tokens, job.accepted_draft_tokens = 36, 300, 20
    job.sampler, job.sam = NS(is_stateful = False), object()
    job.mtp_last_hidden = torch.ones(1, 1, 4)
    job.embeddings, job.filters, job.banned_strings = [], [], []
    job.forced_ids = None
    job.suffix_match = lambda _: (25, 40)
    return job


def test_copy_skips_only_the_draft(monkeypatch):
    calls = []
    g = _mtp_generator(monkeypatch, calls, lambda g: None)
    job = ready(g)
    g.iterate_draftmodel_mtp_gen = lambda *args: pytest.fail("unexpected neural draft")
    g.sparse_head = NS(round_flag = lambda: pytest.fail("unexpected sparse-head sample"))
    def verify(results, ids, *, nova_copy):
        assert nova_copy and not g._mtp_stepped and g._draft_conf_round is None
        assert ids.tolist() == [list(range(40, 55))]
        ids.fill_(0)
        job.accepted_draft_tokens += 9
        job.new_tokens += 10
    g.iterate_gen = verify
    g.iterate()
    assert job.sequences[0].input_ids.torch()[0, 40] == 40
    assert g.hybrid_rounds == g.nova_skipped_rounds == 1
    assert job._nova_copy_cursor == (46, 50)
    assert calls == [(True, False)]


@pytest.mark.parametrize("override", [
    dict(mtp_last_hidden = None), dict(embeddings = [1]), dict(filters = [1]),
    dict(banned_strings = ["x"]), dict(sampler = NS(is_stateful = True)),
    dict(sampler = NS(is_stateful = None)),
    dict(forced_ids = torch.tensor([1, 2])), dict(sampler = NS()),
    dict(sam = None), dict(new_tokens = 14), dict(max_new_tokens = 50),
    dict(suffix_match = lambda _: (100, 130)), dict(suffix_match = lambda _: (-1, 14)),
    dict(suffix_match = lambda _: (90, 104)),
])
def test_guards_keep_mtp(monkeypatch, override):
    g = _mtp_generator(monkeypatch, [], lambda g: None)
    job = ready(g)
    vars(job).update(override)
    called = []
    g.iterate_draftmodel_mtp_gen = lambda _, window: called.append(window)
    g.iterate()
    assert called == [4] and g.nova_skipped_rounds == 0


def test_local_resync_only_after_verified_progress(monkeypatch):
    g = _mtp_generator(monkeypatch, [], lambda g: None)
    job = ready(g)
    job.suffix_match = lambda _: (56, 60)
    assert nova_draft.prompt_copy(g, job) is None
    nova_draft.settle_copy(job, 26, 11, 50)
    assert nova_draft.prompt_copy(g, job)[1] == 60
    for begin, end in ((57, 60), (22, 26), (76, 80)):
        job.suffix_match = lambda _, a = begin, b = end: (a, b)
        assert nova_draft.prompt_copy(g, job) is None
    job.suffix_match = lambda _: (56, 60)
    g.draft_max_rows = 10
    assert nova_draft.prompt_copy(g, job) is None
    g.draft_max_rows = 0
    job.new_tokens = 35
    assert nova_draft.prompt_copy(g, job) is None
    job.new_tokens = 36
    nova_draft.settle_copy(job, 35, 20, 60)
    assert job._nova_copy_cursor is None
    nova_draft.settle_copy(job, 39, 16, 60)
    assert job._nova_copy_cursor is None


@pytest.mark.parametrize("count", [1, 2, 5, 15, 16])
def test_single_mtp_repair_contains_no_rejected_position(count):
    g = Generator.__new__(Generator)
    calls = []
    g.draft_model = NS(prefill = lambda ids, args: calls.append((ids, args)))
    g.draft_cache = object()
    ids = torch.arange(16)[None, :]
    hidden = torch.arange(64).reshape(1, 16, 4)
    carry = torch.full((1, 1, 4), -1)
    blocks, pos = torch.zeros(1, 16), torch.tensor([255])
    g._nova_fill_copy(ids, blocks, pos, carry, hidden, count)
    (sent, args), = calls
    assert args["cache"] is g.draft_cache and args["block_table"] is blocks
    assert args["cache_seqlens"] is pos
    assert torch.equal(sent, ids[:, :count])
    expect = torch.cat((carry, hidden), dim = 1)[:, :count]
    assert torch.equal(args["target_hidden"], expect)
