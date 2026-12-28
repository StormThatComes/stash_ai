"""A final RF foreground may recover a measured head without borrowing landmarks."""
from types import SimpleNamespace
import uuid

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import body_collection, body_observations, pose_refinement_config as rules
from stash_ai.recognition.config import defaults
from stash_ai.recognition.inference_contracts import pose as pose_key
from stash_ai.recognition.models import checked_detection
from stash_ai.recognition.pose_deduplication import DeduplicatedPMPose
from stash_ai.recognition.pose_deduplication_config import defaults as deduplication
from stash_ai.recognition.prompt_recovery import face_inputs
from stash_ai.recognition.sapiensid_backend import SapiensIDFaces, associate
from tests.test_recognition_rf_workflow import BOX, pipeline, pose_points, prediction, mask


FACE = checked_detection([25, 11, 20, 19, 32, 18, 38, 18, 35, 20, 32, 25, 38, 25, .997])


class Estimator:
    batch_size = 4

    def __init__(self, mode='good'):
        self.mode = mode
        self.calls = []

    def predict_many(self, frames):
        self.calls.append([image.size for image, _ in frames])
        result = []
        for image, bounds in frames:
            points = pose_points()
            points[1:3] = points[[2,1]]
            if image.size == (160,100):
                row = prediction(points)
                if self.mode != 'present':
                    row[1][0, :3] = .01
                if self.mode == 'back':
                    row[0][0,3:5] += [23, 0]
                if self.mode == 'hips':
                    row[1][0, 5:7] = .01
            else:
                assert image.size == (40,80)
                assert bounds == [(0,0,40,80)]
                points[0] += [1, 1]
                if self.mode == 'mismatch':
                    points[1] += [8, 0]
                if self.mode == 'drift':
                    points[5:7] += [10, 0]
                row = prediction(points - BOX[:2])
                row[1][0, :3] = .89
                if self.mode == 'hidden':
                    row[2]['visibility'][0, 0] = .1
                if self.mode == 'one_eye':
                    row[1][0, 2] = .1
            result.append(row)
        return result


def run(mode='good', count=1, **options):
    estimator = Estimator(mode)
    region = mask()
    if mode=='gap':
        region[31:33] = False
    model = pipeline([(31,region,.97)], pose=estimator,
                     **dict(dict(rf_contact_recovery=True, rf_contact_reserve_jobs=12,
                                 max_retry_jobs_per_cue=12), **options))
    faces = [FACE, checked_detection(FACE.row)] if mode=='duplicate' else [FACE]
    if mode=='dedup':
        model.pipeline = DeduplicatedPMPose(model.refined.pose, dict(deduplication(), enabled=True),
                                            model.refined)
        faces.append(checked_detection([105,11,20,19,112,18,118,18,115,20,112,25,118,25,.99]))
    frames = [(Image.new('RGB',(160,100)), [BOX]) for _ in range(count)]
    try:
        with face_inputs([(im,faces) for im,_ in frames]):
            rows = model.predict_many(frames)
    finally:
        for image, _ in frames:
            image.close()
    cfg = SimpleNamespace(data=defaults())
    cfg.data['sapiensid']['pose'].update(backend='pmpose', refinement=model.settings)
    cfg.data['sapiensid']['pose']['deduplication']['enabled'] = mode=='dedup'
    owner = SapiensIDFaces.__new__(SapiensIDFaces)
    owner.config = cfg
    people = [owner._people([BOX], [.98], *row)[0] for row in rows]
    return people, rows, estimator.calls


@pytest.mark.parametrize('mode', ['good', 'hips', 'one_eye', 'dedup'])
def test_measured_head_on_final_mask_preserves_body_and_batch_order(mode):
    people, rows, calls = run(mode, 2)
    assert calls == [[(160,100)]*2, [(40,80)]*2]
    for person, row in zip(people, rows):
        assert associate([FACE], [person]) == [0]
        record = person['pose_refinement']
        assert record['rf_pose']['head_retry']['result'] == 'measured'
        assert record['retry_budget']['used'] == {'rf_head_retry':1}
        assert person['keypoints'][0] == [36,21]  # Measured, not the face nose at [35,20].
        assert person['keypoint_scores'][0] == pytest.approx(.89)
        assert person['keypoints'][2] == ([-1,-1] if mode=='one_eye' else [32,18])
        np.testing.assert_array_equal(row[0][0,3:], pose_points()[3:])
        if mode=='hips':
            assert person['keypoints'][5:7] == [[-1,-1]]*2


@pytest.mark.parametrize('mode', ['duplicate', 'back', 'present', 'hidden', 'mismatch', 'drift', 'gap'])
def test_abstain_without_exclusive_head_and_repeated_torso(mode):
    people, _, calls = run(mode)
    if mode in ('duplicate','back','present'):
        assert len(calls) == 1
    assert associate([FACE], people) == ([0] if mode=='present' else [None])


@pytest.mark.parametrize('options', [dict(max_retry_jobs_per_cue=0), dict(rf_rotation='off'),
                                    dict(mask_contact_confirmation=False), dict(rf_local_retry=False),
                                    dict(rf_contact_recovery=False)])
def test_respect_budget_and_disabled_features(options):
    people, _, calls = run(**options)
    assert associate([FACE], people)==[None] and len(calls)==1


def test_rejected_face_cannot_create_a_new_link_but_keeps_body():
    people, _, _ = run()
    cfg = SimpleNamespace(data=defaults())
    cfg.data['sapiensid']['collection']['measure_kim_blur'] = False
    entries = []
    body_collection.collect(SimpleNamespace(collect_items=lambda db,im,items: entries.extend(items)), None,
        SimpleNamespace(person_geometry=lambda *args: None), cfg, str(uuid.uuid4()), 0, 0., None,
        [dict(id='bad', rejected='face_visibility_unmeasurable')], [FACE], expected='test',
        captured=(people, associate([FACE], people), [({},None)]))
    record = entries[0][0][1]
    assert record['_body']['face'] is None and record['face_status']=='absent'
    assert record['_body']['rejected'] is None


def test_invalidate_derived_pose_and_keep_previous_body_as_historical():
    config = SimpleNamespace(data=defaults())
    p = config.data['sapiensid']['pose']
    p.update(backend='pmpose', detector='rfdetr_xl')
    p['refinement'].update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                           rf_contact_recovery=True, rf_rotation='adaptive')
    with rules.previous_frame_ownership(15):
        old = body_observations.contract(config)
        before = pose_key(config)
    assert before != pose_key(config)
    assert old != body_observations.contract(config)
    assert old in body_observations.compatible_contracts(config)[1:]
    current = pose_key(config)
    p['pmpose_visibility_threshold'] = .13
    assert current != pose_key(config)
    p['refinement']['rf_rotation'] = 'off'
    with rules.previous_frame_ownership(15):
        disabled = pose_key(config)
    assert disabled == pose_key(config)


def test_reuse_admitted_view_when_contact_reservation_leaves_no_spare_job(monkeypatch):
    from stash_ai.recognition import rf_rotation
    from stash_ai.recognition.refinement_budget import budget

    estimator = Estimator()
    model = pipeline([(31, mask(), .97)], pose=estimator, rf_contact_recovery=True,
                     rf_contact_reserve_jobs=12, max_retry_jobs_per_cue=13)
    # A rotated view with fewer limbs loses the whole-body ranking, but
    # supplies a coherent head. Contact work consumes the rest of the quota.
    points = pose_points()
    points[1:3] = points[[2,1]]
    trial = prediction(points)
    trial[1][0,[7,8,9,10,13,14,15,16]] = 0.
    calls = []

    def rotated(pose, requests, limit):
        calls.append(len(requests))
        assert not requests or len(requests)==1
        return [trial for _ in requests]

    def contact(workflow, image, bounds, original):
        assert budget(image, workflow.settings).admit('contact_check',12)
        return original

    monkeypatch.setattr(rf_rotation, 'rotated_many', rotated)
    monkeypatch.setattr('stash_ai.recognition.rf_contact.recover_local', contact)
    with Image.new('RGB',(160,100)) as im, face_inputs([(im, [FACE])]):
        row = model.predict(im, [[20,10,100,90]])
    assert calls == [1]
    trace = row[3][0]['rf_pose']
    assert trace['angle']==0
    assert trace['head_retry']['source']=='rotation'
    assert trace['head_retry']['result']=='measured'
    assert row[3][0]['retry_budget']['remaining']==0
    assert (row[1][0]>0).all()


def test_crop_is_deferred_until_contact_has_had_first_use_of_reservation(monkeypatch):
    from stash_ai.recognition.refinement_budget import budget

    class Wide(Estimator):
        def predict_many(self, frames):
            if frames[0][0].size == (160,100):
                return super().predict_many(frames)
            assert frames[0][0].size == (80,80)
            assert frames[0][0].getpixel((70,40)) == (255,255,255)
            points = pose_points()
            points[1:3] = points[[2,1]]
            return [prediction(points - BOX[:2])]

    def contact(workflow, image, bounds, original):
        allowance = budget(image, workflow.settings)
        assert allowance.remaining==12 and not allowance.used
        assert allowance.admit('contact_check',11)
        return original

    monkeypatch.setattr('stash_ai.recognition.rf_contact.recover_local', contact)
    model = pipeline([(31, mask(), .97)], pose=Wide(), rf_contact_recovery=True,
                     rf_contact_reserve_jobs=12, max_retry_jobs_per_cue=12)
    with Image.new('RGB',(160,100)) as im, face_inputs([(im, [FACE])]):
        row = model.predict(im, [[20,10,100,90]])
    trace = row[3][0]['rf_pose']
    assert trace['contact_reserved_jobs']==12
    assert trace['head_retry']['source']=='crop' and trace['head_retry']['result']=='measured'
    assert row[3][0]['retry_budget']['used']=={'contact_check':11,'rf_head_retry':1}


@pytest.mark.parametrize('mode, expected', [
    ('score', True), ('visibility', True), ('both_eyes', True),
    ('moved', False), ('absent', False), ('no_arms', False), ('shoulder', False),
])
def test_head_with_an_uncertain_hip_never_replaces_the_original_body(monkeypatch, mode, expected):
    predict = Estimator.predict_many

    def retry(estimator, frames):
        rows = predict(estimator, frames)
        for (im, _), (xy, scores, meta) in zip(frames, rows, strict=True):
            if im.size != (40,80):
                continue
            if mode == 'visibility':
                meta['visibility'][0,12] = .2
            else:
                scores[0,12] = .2
            xy[0,12] += [1,1]
            if mode == 'moved':
                xy[0,12] -= [12,0]
            elif mode == 'absent':
                xy[0,12] = -1
            elif mode == 'no_arms':
                scores[0,7:11] = .01
            elif mode == 'shoulder':
                scores[0,6] = .01
            elif mode == 'both_eyes':
                scores[0,0] = .01
        return rows

    monkeypatch.setattr(Estimator, 'predict_many', retry)
    (person,), (row,), calls = run()
    assert len(calls) == 2
    trace = person['pose_refinement']['rf_pose']['head_retry']
    assert (trace['result'] == 'measured') is expected
    assert associate([FACE], [person]) == ([0] if expected else [None])
    np.testing.assert_array_equal(row[0][0,3:], pose_points()[3:])
