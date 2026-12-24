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


@pytest.mark.parametrize('quota', [1, 2, 3, 4, 5])
def test_local_pair_replays_next_to_a_larger_unrelated_person(monkeypatch, quota):
    from stash_ai.recognition import rf_contact_roi
    from stash_ai.recognition.rf_workflow import Frame
    from tests.test_rf_pair_recovery import frame, SPLIT
    from tests.test_recognition_pose_refinement import pose_points, prediction

    model = pipeline(rf_contact_recovery=True, rf_contact_roi_retry=True, rf_rotation='off',
                     rf_local_retry=True, max_retry_jobs_per_cue=quota)
    with frame() as image:
        boxes = [[20, 10, 60, 90], [60, 10, 100, 90], [105, 0, 160, 100]]
        state = image._rf_state = Frame(model, image, boxes)
        merged = mask(20, 100)
        merged[12:88, 52:68] = False
        large = np.zeros_like(merged)
        large[:, 105:] = True
        state.pool = [rf.Proposal(4, large, .99), rf.Proposal(3, merged, .8)]
        pts = [pose_points() + [a-20, 0] for a, *_ in boxes]
        rows = [dict(mask_instance=3 if i < 2 else 4, mask_valid=i == 2, first_pass_pixels=p,
                     support_indices=[5, 6, 11, 12], detector_bounds=b, bounds=b)
                for i, (p, b) in enumerate(zip(pts, boxes))]
        original = (*prediction(pts), rows)

        def extract(workflow, source, roi, angle):
            assert roi == rf.roi_for([state.pool[1].extent()], image.size, .08)
            return [rf.Proposal(*t) for t in SPLIT] if angle == 90 else []

        monkeypatch.setattr(rf_contact_roi, 'extract_view', extract)
        rows[2]['mask_instance'] = 3
        assert repair.recover(state, original, 3) is None
        assert not budget(image, model.settings).used
        rows[2]['mask_instance'] = 4
        if quota == 5:
            # The final rejected query covers neither person. Only its earlier
            # RF match has measured hip and shoulder support for both.
            state.pool.append(rf.Proposal(7, mask(1, 8), .7))
            for record in rows[:2]:
                record['mask_instance'] = 7
            assert repair.recover(state, original, 3) is None
            assert not budget(image, model.settings).used
            rows[0]['rf_pose'] = dict(query=3, ranking=dict(original=3, selected=7))
        got = repair.recover(state, original, 3)
        if quota < 4:
            assert got is None
            return
        assert got[3][0]['rf_contact_check']['source_query'] == 3
        assert len(got[3]) == 3 and got[3][2]['rf_original_index'] == 2
        np.testing.assert_array_equal(got[0][2], original[0][2])
        with model.mask_frame(image) as replay:
            for i, record in enumerate(got[3][:2]):
                assert record['mask_valid']
                np.testing.assert_array_equal(replay.predict_record(record, [], [])[0], SPLIT[i][1])


def test_rejected_rerank_needs_unique_original_support():
    from tests.test_recognition_pose_refinement import pose_points
    rows = [dict(mask_instance=7, rf_pose=dict(query=i), support_indices=[5, 6, 11, 12],
                 first_pass_pixels=pose_points() + [40*i, 0]) for i in range(2)]
    pool = [rf.Proposal(i, mask(20, 100), .95) for i in range(2)]
    assert repair.shared_source(pool, rows, []) is None
    assert repair.shared_source(pool[:1], rows, [dict(mask_instance=0)]) is None
    assert repair.shared_source(pool[:1], rows, []) is pool[0]
