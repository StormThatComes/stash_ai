"""One independent person query can survive an omitted RF-XL box."""
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.body_observations import compatible_contracts, contract
from tests.test_recognition_rf_workflow import pipeline, prediction, pose_points, mask
from tests.test_rf_pair_recovery import detector


def trial(*, duplicate=False, missing=False, uncertain=False, limit=4, **options):
    source = [(1, mask(), .9), (3, mask(114,154), .85), (8, mask(55,105), .8)]
    if uncertain:
        source.append((9, mask(55,105), .7))
    boxes = [[20,10,60,90],[114,10,154,90]]
    class Pose:
        batch_size = 1

        def predict_many(self, frames):
            out = []
            for view, (box,) in frames:
                if box[0]==55:
                    assert view.getpixel((58,40)) == (255,)*3
                    points = pose_points() + ([0,0] if duplicate else [43,0])
                    if missing:
                        points[:5]=-1
                else:
                    points = pose_points() + [box[0]-20,0]
                out.append(prediction(points))
            return out
    flow = pipeline(source, Pose(), mode='all', rf_rotation='off', **options)
    backend = detector()
    pose = backend.config.data['sapiensid']['pose']
    pose.update(max_people_per_frame=limit,refinement=flow.settings)
    backend.config.data['sapiensid']['collection'].update(min_person_pixels=30)
    flow.config=backend.config
    with Image.new('RGB',(160,100)) as image:
        result = flow.predict(image,boxes)
        people = backend._people(boxes,[.98,.72],*result)
        if len(people)>2:
            record = result[3][-1]
            with flow.mask_frame(image) as replay:
                rebuilt, _ = replay.predict_record(record, [], [])
            assert np.array_equal(rebuilt, mask(60,105))
    assert boxes == [[20,10,60,90],[114,10,154,90]]
    assert [p['score'] for p in people[:2]] == [.98,.72]
    return people


def test_unique_exclusive_query_reaches_pose_validation_and_keeps_bystanders():
    people = trial()
    assert len(people)==3
    assert people[-1]['score']==.8
    assert people[-1]['score_source']=='rf_segmentation'
    assert people[-1]['pose_refinement']['mask_valid']
    assert people[-1]['pose_refinement']['rf_pose']['unassigned_query']==8
    assert all('score_source' not in p for p in people[:2])


@pytest.mark.parametrize('bad', [dict(uncertain=True), dict(duplicate=True), dict(missing=True),
    dict(max_retry_jobs_per_cue=0),dict(limit=2),dict(rf_local_retry=False),dict(rf_soft_masks=False)])
def test_no_extra_detection_without_independent_evidence(bad):
    assert len(trial(**bad))==2


def test_legacy_masks_are_only_rivals():
    cfg = detector().config
    pose=cfg.data['sapiensid']['pose']
    pose.update(detector='rfdetr_xl')
    pose['refinement'].update(enabled=True,backend='rfdetr_seg_large',rf_mask_first=True,mode='all')
    with rules.previous_frame_ownership(7):
        prior=contract(cfg)
    assert prior!=contract(cfg)
    assert prior in compatible_contracts(cfg)[1:]
