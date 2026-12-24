from itertools import product
from types import SimpleNamespace as NS
import numpy as np
from PIL import Image

from stash_ai.recognition import rf_contact_consensus as consensus, rf_contact_roi as roi
from stash_ai.recognition.face_link_review import independent_pair_count
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_instances import Proposal
from tests.test_rf_consensus_vtt import fixture


def test_local_guard_is_pixel_exact_after_translation():
    raw,xy,_=fixture()
    valid=np.ones(17,bool)
    votes=raw.copy()
    votes[:,:57]=False
    expected=raw & ~(votes & ~consensus.skeleton(raw,xy,valid))
    for y,x in product((0,21),(0,43)):
        pad=((y,0),(x,0))
        v=np.pad(votes,pad)
        actual=consensus.subtract(np.pad(raw,pad),[v,v],xy+[x,y],valid,1)
        assert np.array_equal(actual,np.pad(expected,pad))


def test_cache_is_local_and_includes_empty_results(monkeypatch):
    calls=[]
    def extract(w,image,rect,angle):
        calls.append(angle)
        return [] if not angle else [Proposal(1,np.zeros((8,8),bool),.8)]
    monkeypatch.setattr(roi,'extract_view',extract)
    with Image.new('RGB',(8,8)) as image:
        allowance=budget(image,{'max_retry_jobs_per_cue':6})
        state=NS(workflow=NS(),image=image)
        for _ in range(2):
            for angle in (0,90,180,270):
                assert roi._view(state,[0,0,6,6],angle,allowance) is not None
        assert calls==[0,90,180,270]
        assert allowance.remaining==2
        assert roi._view(state,[0,1,6,6],90,allowance) is None
        assert state.contact_view_bytes==3*64


def test_sparse_certificate_rejects_repeated_keys():
    right=[(i,) for i in range(100)]
    assert independent_pair_count([1]*1000,[(i,) for i in range(1000)],right)==1
    assert independent_pair_count([1,1,1],[(0,),(),(4,4)],right)==0
    assert independent_pair_count([1,2],[(2,),(3,)],[(4,4),(1,)])==1
