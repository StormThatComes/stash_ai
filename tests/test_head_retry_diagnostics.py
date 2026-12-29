"""Preserve a rejected measurement even when the subsequent crop has no budget."""
from PIL import Image

from stash_ai.recognition.detection_phases import _contact_details
from stash_ai.recognition.fragmentation_heads import head_trace
from stash_ai.recognition.inspection_diagnostics import pose_landmarks
from stash_ai.recognition.prompt_recovery import face_inputs
from tests.test_rf_head_retry import Estimator, FACE, mask, pipeline, pose_points, prediction


def test_exhaustion_after_failed_rotation_keeps_measurement(monkeypatch):
    from stash_ai.recognition.refinement_budget import budget

    def contact(workflow, image, bounds, original):
        assert budget(image, workflow.settings).admit('contact_check', 12)
        return original

    def rotated(pose, requests, limit):
        rows = []
        for _ in requests:
            row = prediction(pose_points())
            row[1][0, :3] = 0.
            row[1][0, [7, 8, 9, 10, 13, 14, 15, 16]] = 0.
            rows.append(row)
        return rows

    monkeypatch.setattr('stash_ai.recognition.rf_rotation.rotated_many', rotated)
    monkeypatch.setattr('stash_ai.recognition.rf_contact.recover_local', contact)
    model = pipeline([(31, mask(), .97)], pose=Estimator(), rf_contact_recovery=True,
                     rf_contact_reserve_jobs=12, max_retry_jobs_per_cue=13)
    with Image.new('RGB', (160,100)) as im, face_inputs([(im, [FACE])]):
        row = model.predict(im, [[20,10,100,90]])
    record = row[3][0]
    retry = record['rf_pose']['head_retry']
    assert retry['result'] == 'weak_pose' and retry['source'] == 'rotation'
    assert retry['crop_skipped'] == 'budget'
    assert not row[1][0, :3].any() or max(row[1][0, :3]) < .02
    person = dict(pose_refinement=record)
    report = head_trace(person)
    assert (report['retry'], report['crop_skipped']) == ('weak_pose', 'budget')
    assert 'crop skipped=budget' in str(_contact_details(record))
    record['first_pass_pixels'] = [[0,0]]*17
    hint = pose_landmarks(dict(shapes=[dict(kind='body', selected=True, geometry=person)]))[0][3]
    assert 'weak_pose' in hint and 'budget' in hint


def test_skip_without_any_measurement_and_unknown_fields():
    trace = dict(head_retry=dict(result='budget', crop_skipped='arbitrary user string'))
    assert head_trace(dict(pose_refinement=dict(rf_pose=trace))) == {'retry': 'budget'}
