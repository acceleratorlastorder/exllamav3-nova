"""Use a real CPU SparseHead to check the timing and weights of Nova prompt observations."""
from types import SimpleNamespace as NS

import pytest
import torch

from exllamav3.generator import nova_draft
from exllamav3.modules.sparse_head import SparseHead
from test_verify_sync import _mtp_generator


pytestmark = pytest.mark.nogpu


class Sequence:
    def __init__(self, ids):
        self.data = torch.tensor([ids], dtype = torch.long)

    def __len__(self):
        return self.data.shape[1]

    def torch(self):
        return self.data

    def torch_slice(self, start, stop):
        return self.data[:, start:stop]


def setup_job(monkeypatch, enabled = True):
    def reconstruct(ids, out):
        out.copy_(ids.unsqueeze(0))
    linear = NS(device = "cpu", in_features = 4, inner = NS(reconstruct_columns = reconstruct),
                lora_a_tensors = {})
    head = SparseHead(linear, capacity = 8, vocab_size = 32, prompt_weight = 0.25, min_evidence = 2)
    head.observe(torch.tensor([1, 2, 1, 2]), 1.0)
    head.maintain()
    assert head.ready and head.n_active == 2
    # A pending previous answer must survive installation of the fresh prompt.
    head.observe(torch.tensor([3]), 1.0)
    g = _mtp_generator(monkeypatch, [], lambda g: None)
    g._nova_copy = True
    g._nova_prompt_vocab = enabled
    g._nemo_min_vocab = 0
    g.sparse_head = head
    job = g.active_jobs[0]
    job.new_tokens = 0
    job.sparse_head_seeded = False
    job.mtp_last_hidden = object()
    job.embeddings = []
    job.sequences = [NS(sequence_ids = Sequence([9, 10] * 4))]
    return g, job, head


@pytest.mark.parametrize("enabled", [False, True])
def test_first_draft_sees_current_prompt_once(monkeypatch, enabled):
    g, job, head = setup_job(monkeypatch, enabled)
    seen = []
    def draft(results, width):
        seen.append(set(head.cols[:head.n_active].tolist()))
    g.iterate_draftmodel_mtp_gen = draft
    g.iterate()
    g.iterate()
    assert seen == [{1, 2, 3, 9, 10} if enabled else {1, 2}] * 2
    assert head.rebuilds == (2 if enabled else 1)
    assert job.sparse_head_seeded == enabled
    if enabled:
        job.sequences[0].sequence_ids = Sequence([9, 10] * 4 + [7, 8])
        g._sparse_head_update([job], [2])
        assert head.observed == 7 and head.since_rebuild == 2
        head._flush()
        assert head.counts[[1, 2, 3, 7, 8, 9, 10]].tolist() == [2, 2, 1, 1, 1, 1, 1]
        assert head.weight[0, head.member[9]] == 9


@pytest.mark.parametrize("enabled", [False, True])
def test_short_prompt_refreshes_a_warm_head_once(monkeypatch, enabled):
    g, job, head = setup_job(monkeypatch, enabled)
    job.sequences[0].sequence_ids = Sequence([9, 10])
    assert len(job.sequences[0].sequence_ids) * head.prompt_weight < head.min_evidence
    seen = []

    def draft(results, width):
        seen.append((g._sparse_flag, set(head.cols[:head.n_active].tolist())))

    g.iterate_draftmodel_mtp_gen = draft
    g.iterate()
    g.iterate()
    assert seen == [(True, {1, 2, 3, 9, 10} if enabled else {1, 2})] * 2
    assert head.rebuilds == (2 if enabled else 1)
    assert head.observed == 5 and job.sparse_head_seeded == enabled
    job.sequences[0].sequence_ids = Sequence([9, 10, 9])
    g._sparse_head_update([job], [1])
    assert head.since_rebuild == 1
    head._flush()
    assert head.counts[[3, 9, 10]].tolist() == [1, 1.25 if enabled else 0.5, 0.25]


@pytest.mark.parametrize("size", [31, 32])
def test_cold_head_still_requires_prompt_evidence(monkeypatch, size):
    _, job, head = setup_job(monkeypatch)
    head.min_evidence = 8
    assert not head.ready
    job.sequences[0].sequence_ids = Sequence([9] * size)
    assert nova_draft.prime_prompt(head, job) == (size == 32)
    assert head.ready == (size == 32)
    assert head.observed == 5
    assert head.rebuilds == (2 if size == 32 else 1)


@pytest.mark.parametrize("case", ["suspended", "empty", "healing", "resumed", "incomplete", "image", "cfg",
                                   "disabled", "zero_weight", "adapter", "no_carry", "seeded"])
def test_ineligible_job_leaves_pending_observations_alone(monkeypatch, case):
    _, job, head = setup_job(monkeypatch)
    if case == "suspended":
        head.mode_sparse = False
        job.sequences[0].sequence_ids = Sequence([9] * 7)
    elif case == "empty":
        job.sequences[0].sequence_ids = Sequence([])
    elif case == "healing":
        job.new_tokens = -1
    elif case == "resumed":
        job.new_tokens = 1
    elif case == "incomplete":
        job.is_prefill_done = lambda: False
    elif case == "image":
        job.embeddings = [object()]
    elif case == "cfg":
        job.sequences *= 2
    elif case == "disabled":
        head.enabled = False
    elif case == "zero_weight":
        head.prompt_weight = 0.0
    elif case == "adapter":
        head.linear.lora_a_tensors = {"adapter": object()}
    elif case == "no_carry":
        job.mtp_last_hidden = None
    elif case == "seeded":
        job.sparse_head_seeded = True
    assert not nova_draft.prime_prompt(head, job)
    assert head.n_active == 2 and head.rebuilds == 1 and head.since_rebuild == 1
    assert len(head.pending) == 1 and head.pending[0][0].tolist() == [3]
