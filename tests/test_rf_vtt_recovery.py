from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_instances as rf, rf_rejected_pair as repair, rf_single_box, rf_pose_risk
from stash_ai.recognition.rf_mask_lifecycle import torso_review, repairable
from stash_ai.recognition.rf_seg_rotation import Pair
from stash_ai.recognition.refinement_budget import Budget, budget
from tests.test_recognition_rf_workflow import BOX, pipeline, mask


def test_remainder_spread_is_stable_under_resume():
    with Image.new('RGB',(8,8)) as image:
        image._recognition_pose_source = SimpleNamespace(cues=range(300)),None
        limits = {}
        for cue in reversed(range(300)):
            image._recognition_cue_signature = (cue,0)
            limits[cue] = Budget(image,dict(max_retry_jobs_per_scene=4096)).remaining
        assert sum(limits.values())==4096
        assert {sum(limits[i] for i in range(a,a+75)) for a in range(0,300,75)}=={1024}


@pytest.mark.parametrize('core,cue,why',[(False,0,'incomplete_core'),(True,3,'no_second_signal')])
def test_skip_without_losing_risk_or_spending_budget(monkeypatch,core,cue,why):
    s = pipeline(rf_local_retry=True,rf_rerank_candidates=False,rf_single_box_risk=True).settings
    valid = np.zeros((1,17),bool)
    valid[0,[0,5]]=True
    valid[0,11]=core
    monkeypatch.setattr(rf_single_box,'eligible',lambda *a:(valid,None))
    monkeypatch.setattr(rf_single_box,'signals',lambda *a:(None,[]))
    monkeypatch.setattr(rf_pose_risk,'inspect',lambda *a:True)
    with Image.new('RGB',(160,100)) as image:
        image._recognition_cue_signature=(cue,0)
        state=SimpleNamespace(settings=s,active={0},trace=[{}],bounds=[BOX],size=image.size,image=image)
        rf_single_box.retry(state,[np.zeros((1,17,2))])
        assert state.trace[0]['merged_signal']=='unsupported_area'
        assert state.trace[0]['local_retry']['result']==why
        assert not budget(image,s).used


def test_empty_strided_and_mutable_geometry():
    raw=np.zeros((80,80),bool)[:,::-1]
    proposal=rf.Proposal(0,raw,.9)
    assert proposal.extent()==(0,0,0,0)
    raw[3:9,7:20]=True
    assert proposal.extent()==(7,3,20,9) and proposal.area()==78
    raw.flags.writeable=False
    assert proposal.area()==proposal.area()==78
    assert proposal.extent()==proposal.extent()==(7,3,20,9)


def test_partial_frame_and_missing_foreground_do_not_relax_admission():
    xy=np.full((17,2),-1.)
    xy[11]=[20,130]
    assert torso_review(xy,[11],mask(),[11,12])['reason']=='outside_tile'
    xy[12]=[5,20]
    assert torso_review(xy,[12],mask(),[11,12])['reason']=='visible_missed'
    assert not repairable(dict(first_pass_pixels=xy,point_exclusions={'score':0xffff}),('v',4,3))


def test_rejected_pair_requires_both_exclusive_torsos_and_preserves_a_bystander():
    records=[]
    for x in (20,80,120):
        xy=np.full((17,2),-1.)
        xy[5],xy[11]=[x+10,25],[x+10,60]
        records.append(dict(first_pass_pixels=xy,support_indices=[5,11],detector_bounds=[x,10,x+40,90],
                            mask_instance=1,mask_valid=x==120))
    assert repair.targets(records)==([0,1],True)
    a,b=rf.Proposal(1,mask(),.91),rf.Proposal(2,mask(80,120),.94)
    p=Pair(90,(b,a),.90,.85)
    assert repair.align(p,records[:2],pipeline().settings) and p.proposals[0] is a
    b.mask[25,30]=True
    assert not repair.align(p,records[:2],pipeline().settings)
    records[0]['mask_valid']=True
    assert repair.targets(records)==((),False)


def test_reassign_needs_two_hard_failures_and_unique_new_assignment():
    a,b=rf.Proposal(1,mask(),.91),rf.Proposal(2,mask(80,120),.94)
    own=np.array([[30.,20.],[40.,60.]])
    peer=own+[60,0]
    state=SimpleNamespace(settings=pipeline().settings,bounds=[BOX,[80,10,120,90]],matches={0:b,1:a},
                          trace=[{},{}],weak_support={0:(own,own),1:(peer,peer)})
    repair.reassign(state)
    assert state.matches[0] is a and state.matches[1] is b
    state.matches={0:b,1:a}
    b.mask[20,30]=True
    repair.reassign(state)
    assert state.matches[0] is b and state.matches[1] is a
