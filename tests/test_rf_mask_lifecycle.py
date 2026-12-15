from types import SimpleNamespace
import numpy as np

from stash_ai.recognition.fragmentation_records import quality_record
from stash_ai.recognition.rf_mask_lifecycle import trace
from stash_ai.recognition.rf_selection import Decoder
from tests.test_recognition_rf_workflow import pipeline, BOX, mask, rf


def test_replacement_uses_distinct_validated_instance_only_for_isolated_people():
    config = pipeline().settings
    policy = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True,min_person_pixels=10),pose=dict(refinement=config))))
    a = rf.Proposal(1,mask(),.99)
    b = rf.Proposal(2,mask(),.98)
    state = SimpleNamespace(bounds=[BOX], matches={0:a}, pool=[a,b], settings=config,
        workflow=SimpleNamespace(config=policy), size=(160,100), indices=[0], trace=[{}])
    positive = np.array([[30.,40.],[40.,50.]])
    def assess(variant):
        raw, score = variant
        return (True,score), raw, BOX, 'missing_prompt_support' if score==.99 else None, {}
    config['rf_sam_fallback']=False
    _, checks, count = Decoder(state).select(0,assess,positive,[],{})
    assert count==2 and checks[0][4]['mask_instance']==2 and checks[0][3] is None
    assert state.trace[0]['first_rejection']=='missing_prompt_support'
    state.bounds.append(BOX)
    assert Decoder(state).select(0,assess,positive,[],{})[2]==1


def test_lifecycle_marks_the_first_loss_and_exports_only_scalar_fields():
    details = dict(rf_pose=dict(query=1),reason='missing_prompt_support')
    assert trace(details,None,None)['stage']=='validation'
    details.update(mask_valid=True,mask_instance=2)
    assert trace(details,None,None)['stage']=='foreground_unavailable'
    raw = trace(details,object(),dict(status='measured'))
    assert raw['replacement'] and raw['stage']=='measured'
    exported = quality_record(dict(rf_quality=dict(raw,mask='private',reason='/tmp/private')))
    assert 'private' not in str(exported)


def test_weak_mask_roi_must_pass_same_validator_and_shared_budget(monkeypatch):
    from PIL import Image
    from stash_ai.recognition import rf_workflow
    from stash_ai.recognition.refinement_budget import budget
    config = pipeline(rf_sam_fallback=False, rf_roi_padding=0.).settings
    policy = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True,min_person_pixels=10),pose=dict(refinement=config))))
    positive = np.array([[30.,40.],[40.,50.]])
    weak = dict(score=.55, floor=.8, explicit=True, own=4, independent=1, bilateral=False,
                regions=2, foreign_clear=True)
    original = rf.Proposal(1,mask(),.55)
    calls = []
    def assess(variant):
        raw, score = variant
        if score < .8:
            return (False,score), raw, BOX, 'weak_recovery_mask', dict(recovery_check=weak)
        return (True,score), raw, BOX, None, {}

    for remaining, score, accepted in [(1,.95,True), (1,.75,False), (0,.99,False)]:
        with Image.new('RGB',(160,100)) as image:
            state = SimpleNamespace(bounds=[BOX], matches={0:original}, pool=[original], settings=config,
                image=image, workflow=SimpleNamespace(config=policy), size=image.size, indices=[0], trace=[{}])
            budget(image, config).remaining = remaining
            def local(*args):
                calls.append(score)
                return [rf.Proposal(3,mask(),score)]
            monkeypatch.setattr(rf_workflow, 'extract', local)
            record = {}
            _, checks, count = Decoder(state).select(0,assess,positive,[],record)
            assert (checks[0][3] is None) == accepted
            assert (record.get('rf_roi') == BOX) == accepted
            assert count == 1+remaining
            assert state.trace[0]['first_rejection'] == 'weak_recovery_mask'
            assert state.trace[0]['recovery_check'] == weak
            Decoder(state).select(0,assess,positive,[],record)
    assert calls == [.95,.75]


def test_recovery_diagnostics_whitelist_scalar_measurements():
    record = dict(score=.6, floor=.75, explicit=False, independent=0, regions=1, geometry='private')
    raw = trace(dict(rf_pose=dict(query=1, recovery_check=record),reason='weak_recovery_mask'),None,None)
    check = quality_record(dict(rf_quality=raw))['rf_quality']['recovery_check']
    assert check['independent'] == 0 and check['floor'] == .75 and 'geometry' not in check


def test_sparse_pose_replays_the_validated_local_mask():
    from contextlib import contextmanager
    from PIL import Image
    from tests.test_recognition_rf_workflow import Pose, pose_points, prediction, Instances

    class Sparse(Pose):
        def predict_many(self, frames):
            points = pose_points()
            points[[i for i in range(17) if i not in (0,5,7,9,13,15)]] = [-1,-1]
            return [prediction([points]) for _ in frames]

    class Local(Instances):
        @contextmanager
        def frame(self, image):
            self.proposals = ([(1,mask(),.61)] if image.width==160 else
                              [(12,mask()[10:90,20:60],.99)])
            with super().frame(image) as source:
                yield source

    model = pipeline(pose=Sparse(), rf_roi_padding=0., rf_rotation='off',
                     min_recovery_mask_score=.8, recover_prompt_points=True, min_prompt_points=3)
    model.refined.segmenter = Local([],model.settings)
    model.config = SimpleNamespace(data=dict(sapiensid=dict(collection=dict(enabled=True,
        measure_kim_blur=True,min_person_pixels=10),pose=dict(refinement=model.settings))))
    with Image.new('RGB',(160,100)) as image:
        record = model.predict(image,[BOX])[3][0]
        assert record['rf_pose']['recovery_check']['floor'] == .8
        assert record['rf_pose']['local_retry'] == dict(kind='weak_mask',result='matched')
        assert record['mask_valid'] and record['rf_roi'] == BOX
        with model.mask_frame(image) as replay:
            restored, score = replay.predict_record(record, [], [])
            np.testing.assert_array_equal(restored, mask())
            assert score > .8


def test_previous_isolated_masks_remain_competitors_only(monkeypatch):
    from stash_ai.recognition import rf_workflow
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.body_observations import contract, compatible_contracts
    from stash_ai.recognition.person_association import previous_version
    config = SimpleNamespace(data=defaults())
    body = config.data['sapiensid']
    body['collection'].update(enabled=True, measure_kim_blur=True)
    body['pose'].update(backend='pmpose', detector='rfdetr_xl')
    body['pose']['refinement'].update(enabled=True, backend='rfdetr_seg_large', mode='all',
                                      rf_mask_first=True, rf_local_retry=True, mask_sharpness=True)
    with monkeypatch.context() as patch, previous_version('contact-head-ownership-v18'):
        patch.setattr(rf_workflow, 'isolated_mask_policy',
                      lambda cfg: ('isolated-contact-kim-v3', body['collection']['min_person_pixels']))
        old = contract(config)
    compatible = compatible_contracts(config)
    assert compatible[0] == contract(config) != old and old in compatible[1:]
