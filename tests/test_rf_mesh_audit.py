"""RF workflow, SAM verification and Tuner previews with deterministic CPU projections."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import detection_phases, rf_contact_mesh, rf_mesh_anatomy as anatomy
from stash_ai.recognition.mask_attempts import contact_review, history
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.prompt_recovery import face_inputs
from tests.test_recognition_pose_refinement import pose_points
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_mesh_quality import body
from tests.test_rf_negative_mask import BOTH, FACES, WIDE, mask, predict


def run(model, *, faces=(), boxes=(WIDE,), samples_only=False):
    with Image.new('RGB', (160, 100)) as image, face_inputs([(image, faces)]), \
            detection_phases.capture(image, samples_only=samples_only) as trace:
        rows = model.predict(image, list(boxes))[3]
        for i, phase in enumerate(trace.phases):
            if 'mesh' in phase.title.lower():
                with trace.render(image, i) as result:
                    assert result.height > image.height
        return rows, trace


def projected_model(calls):
    # Exercise triangle projection, phase capture and wireframe rendering.
    model = object.__new__(rf_contact_mesh.Mesh)
    model.estimator = SimpleNamespace(faces=np.array([[0, 1, 2], [0, 2, 3]]))
    model.infer = lambda image, boxes, masks=None: calls.append(boxes) or [body(pose_points())]
    return model


def test_strict_explains_skip_and_always_renders_projection_without_touching_scan():
    model, calls = pipeline(rf_contact_mesh_pose_ranking=True)
    model.contact_mesh = projected_model(calls)
    expected, trace = run(model)
    note, = [p for p in trace.phases if p.title.startswith('Contact Mesh skipped')]
    assert 'no independent peer' in note.title and 'unsupported_area' in note.title and 'jobs left=16' in note.title
    assert not calls
    original = contract(model.settings)
    model.settings['rf_contact_mesh_preview'] = 'always'
    assert contract(model.settings) == original
    assert predict(model, []) == expected
    assert run(model, samples_only=True)[0] == expected
    assert not calls
    rows, trace = run(model)
    assert rows == expected and calls == [[WIDE]]
    projection, = [p for p in trace.phases if any(q.mesh is not None for q in p.people)]
    assert 'Preview only P0' in projection.title and len(projection.people[0].alignment) == 17
    assert any('excess foreground' in p.title and 'Preview only' in p.title for p in trace.phases)
    assert not rows[0]['retry_budget']['used']
    assert contract(dict(model.settings, rf_contact_mesh_trigger='sensitive')) != original


def test_preview_is_per_person_and_never_charges_a_skipped_or_completed_scan():
    boxes = [[20, 10, 60, 90], [60, 10, 100, 90]]
    model, calls = pipeline(rf_contact_mesh_preview='always', rf_negative_enabled=False, max_retry_jobs_per_cue=1)
    model.contact_mesh = projected_model(calls)
    expected = predict(model, [], boxes)
    assert not calls and expected[0]['retry_budget']['remaining'] == 0
    rows, trace = run(model, boxes=boxes)
    assert calls == [[b] for b in boxes]
    assert rows == expected
    assert all(any('Body mesh' in p.title and f'Preview only P{i}' in p.title for p in trace.phases)
               for i in range(2))
    model, calls = pipeline(rf_contact_mesh_preview='always')
    (row,), trace = run(model, faces=FACES)
    assert calls == [[WIDE]] and row['rf_mesh_anatomy']['status'] == 'consistent'
    assert not any('Preview only' in p.title or 'Mesh skipped' in p.title for p in trace.phases)


@pytest.mark.parametrize('settings,reason,attempts', [
    (dict(rf_contact_mesh=False), 'rf_contact_mesh disabled', 0),
    (dict(mode='overlap'), 'outside overlap mode', 1),
    (dict(rf_contact_mesh_candidates=False), 'mesh candidates disabled', 1),
    (dict(rf_negative_enabled=False), 'Negative Mask disabled', 1),
    (dict(rf_negative_mode='rejected'), 'rejected masks only', 1),
    (dict(max_retry_jobs_per_cue=1), 'budget needs 2 jobs, 1 reserved', 1),
    (dict(max_retry_jobs_per_cue=2, rf_contact_mesh_fov=True), 'budget needs 3 jobs', 1),
])
def test_preview_reports_production_gates(settings, reason, attempts):
    model, calls = pipeline(rf_contact_mesh_preview='always', **settings)
    rows, trace = run(model, faces=FACES)
    assert len(calls) == attempts and not model.sam.calls
    assert any(p.title.startswith('Contact Mesh skipped') and reason in p.title for p in trace.phases)
    assert not rows[0]['retry_budget']['used']


def test_frame_limits_also_apply_to_preview():
    model, calls = pipeline(rf_contact_mesh_preview='always', rf_max_instances=1)
    _, trace = run(model, boxes=[[20, 10, 60, 90], [60, 10, 100, 90]])
    assert not calls and any('instance_limit' in p.title for p in trace.phases)


def test_anny_preview_explains_unmeasured_torso_without_loading_the_rig():
    model, calls = pipeline(rf_contact_mesh_preview='always', rf_contact_mesh_anny=True,
                            min_keypoint_score=.99, rf_negative_enabled=False)
    _, trace = run(model)
    assert not calls and any('ANNY requires a measured torso' in p.title for p in trace.phases)


def test_missing_cuda_keeps_finished_detection_only_for_extra_previews():
    model, _ = pipeline(rf_contact_mesh_preview='always')
    model.contact_mesh = None
    expected = predict(model, [])
    rows, trace = run(model)
    assert rows == expected and trace.mesh_preview is None
    assert any('requires CUDA' in p.title and 'Preview only' in p.title for p in trace.phases)
    with pytest.raises(ValueError, match='requires CUDA'):
        run(model, faces=FACES)


def test_overlay_shows_final_mask_projection_and_measured_gap_together():
    from stash_ai.recognition.rf_mesh_audit import _show
    with Image.new('RGB', (160, 100)) as image, detection_phases.capture(image) as trace:
        visible = mask()
        visible[63:73, 27:34] = False
        summary = anatomy.measure(visible, mask(), (pose_points(), np.ones(17, bool)))
        _show(image, 0, WIDE, visible, mask(), pose_points(), summary)
        person, = trace.phases[-1].people
        assert person.projection and person.mask and person.limb_gaps
        with trace.render(image, -1) as rendered:
            assert rendered.getpixel((30, 67)) == (255, 70, 70)
            assert rendered.getpixel((59, 60)) == (40, 226, 255)
            assert rendered.getpixel((40, 60))[0] > 20


def test_sensitive_uses_only_spare_jobs_and_requires_a_real_sam_improvement():
    model, calls = pipeline(rf_contact_mesh_trigger='sensitive', max_retry_jobs_per_cue=1)
    (row,), trace = run(model)
    assert not calls and not model.sam.calls and 'rf_negative' not in row
    assert any('budget needs 2 jobs' in p.title and 'jobs left=1' in p.title for p in trace.phases)
    assert history(row, {}, False)['mesh_generation']['required_jobs'] == 2

    model, calls = pipeline(rf_contact_mesh_trigger='sensitive', max_retry_jobs_per_cue=2)
    row, = predict(model, [])
    assert calls == [[WIDE]] and len(model.sam.calls) == 1
    assert row['retry_budget']['remaining'] == 0
    assert row['rf_mesh_generation']['expanded']
    check = row['rf_negative']
    assert check['source'] == 'mesh' and check['anatomy_before']['status'] == 'excess_foreground'
    assert check['anatomy_after'] == row['rf_mesh_anatomy']
    assert check['anatomy_after']['status'] == 'consistent' and row['mask_pixels'] == mask().sum()
    assert contact_review(row)['mesh_anatomy'] == row['rf_mesh_anatomy']
    saved = json.loads(json.dumps({key: row[key] for key in ('rf_pose', 'rf_negative', 'mask_instance')},
                                  allow_nan=False))
    with Image.new('RGB', (160, 100)) as image, model.mask_frame(image) as replay:
        np.testing.assert_array_equal(replay.predict_record(saved, [], [])[0], mask())
    assert len(calls) == 1


@pytest.mark.parametrize('change', ['score', 'area', 'anatomy', 'misaligned', 'already_good'])
def test_sensitive_preserves_original_if_verification_fails(change):
    model, calls = pipeline(rf_contact_mesh_trigger='sensitive',
                            rf_negative_max_removed_fraction=.4 if change == 'area' else .6)
    if change == 'score':
        model.sam.scores[0] = .01
    if change == 'anatomy':
        # The seed is excluded by SAM but there is only a small pinhole in the excess.
        model.sam.left = BOTH[1].copy()
        model.sam.left[22:79, 81:85] = False
    if change in ('misaligned', 'already_good'):
        plane = mask(60, 100) if change == 'misaligned' else BOTH[1]
        model.contact_mesh.predict = lambda image, boxes: calls.append(boxes) or [plane]
    row, = predict(model, [])
    assert calls == [[WIDE]] and row['mask_pixels'] == BOTH[1].sum() and 'rf_negative' not in row
    if change in ('misaligned', 'already_good'):
        assert not model.sam.calls and row['rf_mesh_generation']['mesh'] == 'anatomy_only'
    else:
        expected = dict(score='low_sam_score', area='unsafe_area', anatomy='no_anatomy_gain')
        assert row['rf_contact_candidates'][0]['result'] == expected[change]


@pytest.mark.parametrize('disabled', ['rf_negative_enabled', 'rf_contact_mesh_candidates'])
def test_sensitive_audits_without_correction_when_generator_is_off(disabled):
    model, calls = pipeline(rf_contact_mesh_trigger='sensitive', **{disabled: False})
    row, = predict(model, [])
    assert calls == [[WIDE]] and not model.sam.calls and 'rf_negative' not in row
    assert row['rf_mesh_check']['mesh'] == 'single'
    assert row['rf_mesh_anatomy']['status'] == 'excess_foreground' and row['mask_pixels'] == BOTH[1].sum()
    assert row['retry_budget']['used'] == {'rf_contact_mesh': 1}


def test_weak_limb_signal_is_opt_in(monkeypatch):
    from stash_ai.recognition import rf_pose_risk, rf_limb_width
    monkeypatch.setattr(rf_pose_risk, 'unsupported', lambda *args, **kwargs: .1)
    monkeypatch.setattr(rf_limb_width, 'profile', lambda *args: [
        dict(tip=[80, 65], segment='11-13', width=40, offset=.6)])
    model, calls = pipeline(rf_contact_limb_width_check=True)
    (row,), trace = run(model)
    assert row['rf_pose']['contact_priority'] == 'observe' and not calls
    assert any('contact priority=observe' in p.title for p in trace.phases)
    model.settings['rf_contact_mesh_trigger'] = 'sensitive'
    row, = predict(model, [])
    assert calls == [[WIDE]] and row['rf_mesh_generation']['expanded']
    assert row['rf_negative']['source'] == 'mesh'


def test_anatomy_uses_visible_limb_endpoints_and_exclusive_peer_support():
    pose = pose_points(), np.ones(17, bool)
    visible = mask()
    visible[63:73, 27:34] = False
    result = anatomy.measure(visible, mask(), pose)
    assert result['status'] == 'limb_gap' and result['gaps'] == [4] and 'left thigh' in anatomy.describe(result)
    visible[75, 30] = False
    assert not anatomy.measure(visible, mask(), pose)['gaps']
    assert anatomy.measure(None, mask(), pose)['status'] == 'no_mask'
    assert anatomy.measure(mask(), None, pose)['status'] == 'no_projection'
    assert anatomy.measure(mask(), mask(60, 100), pose)['status'] == 'unanchored'
    assert anatomy.measure(mask(), mask(), (pose[0], np.arange(17) < 5))['status'] == 'insufficient_pose'
    assert anatomy.measure(BOTH[1], mask(), pose, mask(100, 140))['outside'] == 0
    assert anatomy.measure(BOTH[1], mask(), pose, mask(60, 100))['status'] == 'excess_foreground'
    enlarged = [np.repeat(np.repeat(a, 6, axis=0), 6, axis=1) for a in (BOTH[1], mask())]
    assert anatomy.measure(*enlarged, (pose[0]*6, pose[1]))['status'] == 'excess_foreground'


def test_export_strips_coordinates_and_unknown_values():
    result = dict(status='limb_gap', coverage=1, outside=float('inf'), checked=40,
                  gaps=[4, -1, 88, False, 'private'], vertices=['private'])
    assert contact_review(dict(rf_mesh_anatomy=result)) == dict(
        mesh_anatomy=dict(status='limb_gap', coverage=1, gaps=[4]))
    assert 'private' not in anatomy.describe(result)
