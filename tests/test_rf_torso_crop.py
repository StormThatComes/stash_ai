"""One local RF measurement can fill, but never override, a missing torso."""
from types import SimpleNamespace
import pytest
import numpy as np
from PIL import Image

from stash_ai.recognition import rf_workflow, rf_instances, pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from stash_ai.recognition.config import defaults
from tests.test_recognition_rf_workflow import pipeline, mask, BOX, pose_points


def exercise(monkeypatch, *, score=.96, gap=False, change=False, original=False, peer_left=80, **options):
    source = mask()
    if not original:
        source[54:] = False
    flow = pipeline([(31,source,.91),(7,mask(80,120),.94)], mode='all',
                    recover_prompt_points=True, rf_rotation='off', **options)
    cfg = defaults()
    cfg['sapiensid']['pose']['refinement'] = flow.settings
    cfg['sapiensid']['collection'].update(min_person_pixels=12,enabled=True,measure_kim_blur=True)
    flow.config = SimpleNamespace(data=cfg)
    calls = []
    real = rf_workflow.extract
    def crop(owner, image, roi):
        if roi != BOX:
            return real(owner, image, roi)
        calls.append(roi)
        bits = mask()
        if gap:
            bits[50:] = False
        if change and len(calls)>1:
            bits[20,21] = False
        return [rf_instances.Proposal(7,bits,score)]
    monkeypatch.setattr(rf_workflow,'extract',crop)
    with Image.new('RGB',(160,100)) as image:
        records = flow.predict(image,[BOX,[peer_left,10,120,90]])[3]
        assert records[1]['mask_valid'] and records[1]['mask_instance']==7
        r = records[0]
        if r.get('rf_torso_crop'):
            assert calls == [BOX]
            with flow.mask_frame(image) as replay:
                sample = replay.predict_record(r,[],[])
            if change:
                assert sample is None
            else:
                np.testing.assert_array_equal(sample[0], mask())
    return r, calls


@pytest.mark.parametrize('change',[True, False])
def test_local_namespace_and_exact_replay(monkeypatch,change):
    r, calls = exercise(monkeypatch,change=change)
    assert r['mask_valid'] and r['mask_instance']==7
    assert r['rf_torso_crop']['prior']=='missing_hip_region'
    assert len(calls)==2


@pytest.mark.parametrize('kw',[dict(gap=True),dict(score=.60),dict(min_recovery_mask_score=.99),
                              dict(max_retry_jobs_per_cue=0),dict(rf_local_retry=False),
                              dict(rf_soft_masks=False)])
def test_keep_vetoes(monkeypatch,kw):
    r,calls = exercise(monkeypatch,**kw)
    assert not r.get('rf_torso_crop') and not r.get('mask_valid')
    assert len(calls) == int(any(k in kw for k in ('gap','score','min_recovery_mask_score')))


def test_no_extra_work_for_an_accepted_mask(monkeypatch):
    r,calls = exercise(monkeypatch,original=True)
    assert r['mask_valid'] and not calls and r['mask_instance']==31


def test_pre_crop_measurements_do_not_supply_current_anchors():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                              recover_prompt_points=True,mode='all')
    with rules.previous_frame_ownership(9):
        old = contract(cfg)
    assert old != contract(cfg) and old in compatible_contracts(cfg)[1:]


def test_full_frame_exclusion_is_not_a_crop_query(monkeypatch):
    from stash_ai.recognition import rf_torso_crop as local
    source = mask()
    crop = mask(55, 96)
    flow = pipeline([(7,source,.9)])
    target = rf_instances.Proposal(7,crop,.98)
    monkeypatch.setattr(rf_workflow,'extract',lambda *_: [target])
    with Image.new('RGB',(160,100)) as image:
        own = local.exclude(flow,image,target,[7])
        assert not np.any(own & source) and np.array_equal(own, crop & ~source)
        info = dict(mask_instance=7,rf_torso_crop=dict(roi=BOX,excluded=[7],digest=local.digest(own)))
        with flow.mask_frame(image) as replay:
            np.testing.assert_array_equal(replay.predict_record(info,[],[])[0],own)
            info['rf_torso_crop']['excluded']=[9]
            assert replay.predict_record(info,[],[]) is None


def test_only_spend_a_redundant_attempt_on_an_unreachable_region():
    from stash_ai.recognition.rf_torso_crop import fixed_miss
    flow = pipeline(mode='all',recover_prompt_points=True)
    data = defaults()
    data['sapiensid']['pose']['refinement'] = flow.settings
    data['sapiensid']['collection'].update(min_person_pixels=10,enabled=True,measure_kim_blur=True)
    flow.config = SimpleNamespace(data=data)
    xy = np.stack([pose_points()] * 3)
    boxes = [BOX, [65,10,110,90], [110,10,155,90]]
    region = (11,12)
    own = rf_instances.Proposal(31,mask(),.75)
    record = dict(mask_instance=31,support_indices=[2,5,6,11,12])
    with Image.new('RGB',(160,100)) as image:
        state = image._rf_state = rf_workflow.Frame(flow,image,boxes)
        state.matches = {0:own}
        def retry():
            return fixed_miss(image,0,record,boxes,[record['support_indices']],xy,region)
        assert not retry()
        own.mask[55:] = False
        assert retry()
        record['mask_instance'] = 7
        assert not retry()


def test_recovery_must_not_use_another_persons_elbow_as_a_hip(monkeypatch):
    from tests.test_recognition_pose_refinement import prediction

    class Crossing:
        batch_size = 1

        def predict_many(self, frames):
            for _, boxes in frames:
                pts = []
                for box in boxes:
                    xy = pose_points()
                    if box[0] != BOX[0]:
                        xy[:, 0] += 60
                        xy[7] = [46, 60]
                    pts.append(xy)
                yield prediction(pts)

    r, calls = exercise(monkeypatch, pose=Crossing(), peer_left=41)
    assert calls == [BOX]
    assert not r.get('mask_valid') and not r.get('rf_torso_crop')
    assert r['reason'] == 'missing_hip_region'
    assert r['rf_torso_crop_blocker'] == 'rival_limb'


@pytest.mark.parametrize('joint,near,valid_root,expected', [
    (7, True, True, True), (8, True, True, True), (13, True, True, True),
    (14, True, True, True), (8, False, True, False), (7, True, False, False)])
def test_supported_peer_chain_only(joint, near, valid_root, expected):
    from stash_ai.recognition.rf_torso_crop import contested

    points = np.stack([pose_points(),pose_points()+[60,0]])
    valid = np.ones((2,17),dtype=bool)
    points[1,joint] = [46 if near else 52,60]
    valid[1,joint-2] = valid_root
    settings = rules.defaults()
    args = (mask(), points, valid, [1], BOX)
    assert contested(*args, points[0,[11,12]], settings) is expected
    assert not contested(*args, points[0,[5,6]], settings)
    valid[1,joint] = False
    assert not contested(*args, points[0,[11,12]], settings)


def test_crop_veto_is_reported_without_replacing_the_original_reason():
    from stash_ai.recognition.fragmentation_records import quality_record
    from stash_ai.recognition.body_diagnostics import diagnosis
    data = dict(rf_torso_crop_blocker='rival_limb')
    assert quality_record(data)['rf_torso_crop_blocker'] == 'rival_limb'
    assert 'rf_torso_crop_blocker' not in quality_record(dict(rf_torso_crop_blocker='unknown'))
    geom = dict(pose_refinement=data)
    assert diagnosis(None, {}, geom, linked=False)['rf_torso_crop_blocker'] == 'rival_limb'


def test_pre_veto_contract_is_historical_only():
    cfg = SimpleNamespace(data=defaults())
    pose = cfg.data['sapiensid']['pose']
    pose.update(backend='pmpose', detector='rfdetr_xl')
    pose['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                              recover_prompt_points=True,mode='all')
    with rules.previous_frame_ownership(10):
        old = contract(cfg)
    assert old != contract(cfg) and old in compatible_contracts(cfg)[1:]
