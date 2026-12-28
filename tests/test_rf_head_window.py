"""Frame limits and detector order must not decide which independent head is recoverable."""
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import pose_refinement_config as rules
from stash_ai.recognition.fragmentation_heads import head_trace
from stash_ai.recognition.models import checked_detection
from stash_ai.recognition.prompt_recovery import face_inputs
from tests.test_rf_head_retry import FACE, BOX, mask, pipeline, pose_points, prediction


def fixture(monkeypatch, *, limit, reverse=False, remaining=2, touch=False, allow=True):
    points = pose_points()
    points[1:3] = points[[2,1]]
    boxes = [list(BOX), [90, 10, 130, 90]]
    faces = [FACE, checked_detection([95,11,20,19,102,18,108,18,105,20,102,25,108,25,.98])]
    if reverse:
        boxes.reverse()
        faces.reverse()
    if touch:
        faces.append(checked_detection(FACE.row))
    calls = []

    def predict(frames):
        calls.append(len(frames))
        result = []
        for image, regions in frames:
            if image.size == (160,100):
                row = prediction([points + [x-20,0] for x,y,r,b in regions])
                row[1][:,:3] = .01
            else:
                assert image.size == (40,80)
                row = prediction(points - BOX[:2])
            result.append(row)
        return result

    monkeypatch.setattr('stash_ai.recognition.rf_contact.recover_local', lambda w,im,b,row: row)
    model = pipeline([(31, mask(), .97), (42,mask(90,130),.98)],
                     pose=SimpleNamespace(batch_size=4, predict_many=predict),
                     rf_max_instances=limit, rf_contact_recovery=allow, min_prompt_points=1,
                     max_retry_jobs_per_cue=remaining)
    with Image.new('RGB',(160,100)) as image, face_inputs([(image,faces)]):
        row = model.predict(image, boxes)
    return {box[0]: (row[1][k,0] > .5, row[3][k]) for k,box in enumerate(boxes)}, calls


@pytest.mark.parametrize('limit', [1,2])
@pytest.mark.parametrize('reverse', [True,False])
def test_each_disjoint_person_has_an_independent_retry(monkeypatch, limit, reverse):
    results, calls = fixture(monkeypatch, limit=limit, reverse=reverse)
    assert all(ok for ok, _ in results.values())
    assert sum(calls[1:]) == 2
    for _, record in results.values():
        assert head_trace(dict(pose_refinement=record))['retry'] == 'measured'
        assert ('rf_pose' in record) == (limit == 2)
        assert record['retry_budget']['used'] == {'rf_head_retry':2}


def test_skip_duplicate_face_only_on_its_own_mask(monkeypatch):
    pairs, calls = fixture(monkeypatch, limit=2, touch=True)
    assert not pairs[20][0] and pairs[90][0]
    assert sum(calls[1:]) == 1


@pytest.mark.parametrize('reverse', [True,False])
def test_retries_obey_one_shared_budget(monkeypatch, reverse):
    results, calls = fixture(monkeypatch, limit=2, reverse=reverse, remaining=1)
    assert results[20][0] and not results[90][0]
    assert sum(calls[1:]) == 1


def test_contact_disabled_cannot_start_a_crop(monkeypatch):
    results, calls = fixture(monkeypatch, limit=1, allow=False)
    assert not any(ok for ok,_ in results.values())
    assert calls == [1]


def test_reuse_only_mode_has_an_independent_cache_key():
    s = dict(rules.defaults(), enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
             rf_contact_recovery=False, rf_rotation='adaptive', rf_local_retry=True)
    with rules.previous_frame_ownership(17):
        assert 'rf_head_retry' not in rules.contract(s)
    assert 'rf_head_retry' in rules.contract(s)
    assert 'rf_head_retry' not in rules.contract(dict(s,rf_rotation='off'))


def test_local_retry_reuses_existing_rotated_view_without_contact_jobs(monkeypatch):
    from tests.test_rf_head_retry import Estimator
    estimator = Estimator()
    model = pipeline([(31, mask(), .97)], pose=estimator, rf_contact_recovery=False,
                     max_retry_jobs_per_cue=1)
    points = pose_points()
    points[1:3] = points[[2,1]]
    trial = prediction(points)
    trial[1][0,[7,8,9,10,13,14,15,16]] = 0.
    calls = []

    def rotated(pose, requests, limit):
        calls.extend([angle for _, _, angle in requests])
        return [trial for _ in requests]

    monkeypatch.setattr('stash_ai.recognition.rf_rotation.rotated_many', rotated)
    with Image.new('RGB',(160,100)) as im, face_inputs([(im, [FACE])]):
        row = model.predict(im, [[20,10,100,90]])
    assert len(calls) == 1
    assert row[3][0]['rf_pose']['head_retry']['source'] == 'rotation'
    assert row[3][0]['rf_pose']['head_retry']['result'] == 'measured'
    assert estimator.calls == [[(160,100)]]


def test_over_capacity_never_requests_an_overflow_crop(monkeypatch):
    monkeypatch.setattr('stash_ai.recognition.rf_frame_limits.capacity', lambda size: 1)
    results, calls = fixture(monkeypatch, limit=1)
    assert not any(ok for ok,_ in results.values())
    assert calls == [1]
