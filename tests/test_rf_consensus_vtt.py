import json
from types import SimpleNamespace as NS
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.vtt_mesh_cost import review
from stash_ai.recognition import rf_contact_consensus as consensus, rf_contact_priority as priority
from stash_ai.recognition.rf_instances import Proposal
from stash_ai.recognition.rf_negative_mask import replay
from stash_ai.recognition.rf_mesh_review import full_support
from tests.test_recognition_rf_workflow import pose_points


def fixture():
    raw=np.zeros((100,160),bool)
    raw[10:90,20:60]=True
    raw[25:70,60:76]=True
    xy=pose_points()
    report=dict(own=xy[[0,5,11]].tolist(),protected=xy.tolist(),
                consensus_pose=list(enumerate(xy.tolist())),rival=[[71,37],[72,51]],
                island_views=[dict(angle=0,rival=[[71,37],[72,51]]),
                              dict(angle=90,rival=[[70,40],[70,55]])])
    return raw,xy,report


@pytest.mark.parametrize('bad',[None,'disagreement','same_view','weak','own','limit'])
def test_consensus_respects_both_people_and_replays(bad):
    raw,xy,report=fixture()
    keep=raw.copy()
    keep[:,60:]=False
    remove=raw & ~keep
    if bad=='own':
        keep[20,35]=False
    if bad=='same_view':
        report['island_views'][1]['angle']=0
    def replies():
        return iter([(keep,.9),(remove,.9),(keep,.9),
                     (np.zeros_like(raw) if bad=='disagreement' else remove,.4 if bad=='weak' else .9)])
    stream=replies()
    w=NS(settings=dict(rf_negative_min_mask_score=.6,rf_negative_max_removed_fraction=.03 if bad=='limit' else .5),
         prompted=lambda *args:next(stream))
    value=consensus.decode(w,None,raw,report)
    if bad:
        assert value is None
        return
    assert report['decoder_calls']==4 and not value[40,70]
    assert consensus.preserved(raw,value,xy,np.ones(17,bool))
    stream=replies()
    assert np.array_equal(replay(w,None,raw,json.loads(json.dumps(report))),value)


def test_torso_and_segments_are_protected_after_cleanup():
    raw,xy,_=fixture()
    valid=np.ones(17,bool)
    votes=raw.copy()
    votes[:,:57]=False
    votes[60,30]=True
    result=consensus.subtract(raw,[votes,votes],xy,valid,1)
    assert result[60,30]
    result[35,28:49]=False
    assert not consensus.preserved(raw,result,xy,valid)
    assert consensus.subtract(raw,[raw,raw],xy,valid,1) is None


def test_width_needs_an_independent_local_proposal():
    raw,xy,_=fixture()
    peer=raw.copy()
    peer[:,:60]=False
    state=NS(settings=dict(min_mask_score=.5,min_island_pixels=4),pool=[])
    valid=np.ones(17,bool)
    trace=dict(limb_width=[dict(tip=[70,40])])
    def classify(*reasons):
        return priority.classify(state,0,raw,xy,valid,reasons,trace)
    assert classify('wide_limb')=='observe'
    state.pool=[Proposal(2,peer,.93)]
    assert classify('wide_limb')=='confirmed'
    assert classify('local_overhang')=='local'
    trace['limb_width'][0]['tip']=[30,40]
    assert classify('wide_limb')=='observe'
    assert priority.priority(dict(contact_signals=['extra_leg_bands']))>priority.priority(trace)


def test_high_agreement_requires_a_single_measured_body():
    first=NS(score=.99,metrics=dict(limbs=1.,joints=.99,rf=1.))
    assert full_support([first]) and not full_support([first,first])
    first.metrics.pop('limbs')
    assert not full_support([first])


def test_group_report_separates_cost_from_assignment_and_missing_history(tmp_path):
    with ZipFile(tmp_path/'a.zip','w') as archive:
        archive.writestr('goals.json',json.dumps(dict(groups=[dict(index=3,members=[dict(identity='a')])])))
        rows = [dict(kind='body',member='a',id=str(i),negative_mask=dict(final='original',mesh_generation=mesh))
                for i,mesh in enumerate([dict(status='cached'),dict(comparison=dict(second_jobs=2,
                                                   second_selected=True,max_disagreement=.11))])]
        archive.writestr('observations.jsonl','\n'.join(map(json.dumps,rows)))
    out=review(tmp_path/'a.zip')['3']
    assert out['second_jobs']==2 and out['unmeasured']==1 and out['above_or_equal_10pct_assigned']==1
    assert not out['above_or_equal_10pct_mesh_corrected']
