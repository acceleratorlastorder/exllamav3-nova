"""Drive Generator.iterate through serial, copy and row-limited rounds with a fake verifier."""
from types import SimpleNamespace as NS
from test_verify_sync import _mtp_generator
from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator
from exllamav3.generator.nova_draft import AdaptiveDraft
import pytest
pytestmark = pytest.mark.nogpu

@pytest.mark.parametrize('cap,rows,remain,want',[
    (None,0,512,4), (None,3,512,2), (1,0,512,1), (4,0,512,4),
    (6,0,512,6), (8,0,512,8), (10,0,512,10), (12,0,512,12),
    (12,5,512,4), (12,0,6,5), (12,0,1,1), (10,1,200,0)])
def test_effective_window(monkeypatch,cap,rows,remain,want):
    calls=[]
    g=_mtp_generator(monkeypatch,[],lambda g:None)
    g._nova_copy=True
    g.num_draft_tokens=4
    g.max_draft_tokens=g.hybrid_draft_tokens=15
    g.draft_max_rows=rows
    g.ngram_match_min=0
    g._draft_window_last=None
    job=g.active_jobs[0]
    job.max_new_tokens,job.new_tokens=remain+500,500
    if cap is not None:
        job._nova_draft=AdaptiveDraft(DraftConfidenceCalibrator(.35))
        job._nova_draft.cap=cap
    g.iterate_draftmodel_mtp_gen=lambda results,window:calls.append(window)
    g.iterate()
    assert calls==([want] if want else [])
    assert (g.num_draft_tokens,g.max_draft_tokens,g.hybrid_draft_tokens)==(4,15,15)

@pytest.mark.parametrize('width,rewind,abort',[(6,False,False),(15,False,False),(3,True,False),(4,False,True)])
def test_verified_feedback(monkeypatch,width,rewind,abort):
    notes=[]
    def verify(g):
        job=g.active_jobs[0]
        job.accepted_draft_tokens+=2
        job.new_tokens+=-1 if rewind else 3
        if abort:g.active_jobs.clear()
    g=_mtp_generator(monkeypatch,[],verify)
    g._nova_copy=True
    g.num_draft_tokens=4
    g.max_draft_tokens=g.hybrid_draft_tokens=15
    g._nemo_min_vocab=0
    job=g.active_jobs[0]
    job.max_new_tokens,job.new_tokens,job.accepted_draft_tokens=512,42,12
    job._nova_draft=p=AdaptiveDraft(DraftConfidenceCalibrator(.35))
    p.cap=6
    g.sparse_head=NS(round_flag=lambda:False,note_round=lambda t,w,n:notes.append((w,n)))
    g.iterate_draftmodel_mtp_gen=lambda results,window:NS(shape=(1,width))
    g.iterate()
    assert p.copies==int(width==15)
    assert p.accepted==(2 if width<15 and not rewind and not abort else 0)
    assert notes==([] if width==15 else [(width,width)])
