from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import rf_contact_mesh as mesh, rf_contact_anny as rig
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.refinement_budget import budget
from stash_ai.recognition.rf_mesh_prompts import propose
from tests.test_recognition_pose_refinement import pose_points
from tests.test_rf_negative_mask import WIDE, BOTH, mask, predict, workflow


def pipeline(**changes):
    settings = dict(rf_contact_mesh=True, rf_contact_mesh_candidates=True, rf_negative_use_unassigned_faces=False)
    w = workflow(**dict(settings, **changes))
    calls = []
    w.contact_mesh = SimpleNamespace(predict=lambda image, boxes: calls.append(boxes) or [mask()])
    return w, calls


def test_one_query_one_box_mesh_can_generate_a_new_mask_and_replay():
    w, calls = pipeline()
    row, = predict(w)
    assert row['rf_negative']['source'] == 'mesh'
    assert row['rf_mesh_generation']['peer'] == 'single'
    assert row['rf_mesh_generation']['prompt_count'] == 1
    assert row['mask_valid'] and row['mask_pixels'] == mask().sum()
    assert row['retry_budget']['used'] == {'rf_contact_mesh': 1, 'rf_contact_mesh_candidate': 1}
    saved = json.loads(json.dumps({k: row[k] for k in ('rf_pose', 'rf_negative', 'mask_instance')}))
    with Image.new('RGB', (160, 100)) as im, w.mask_frame(im) as replay:
        np.testing.assert_array_equal(replay.predict_record(saved, [], [])[0], mask())
    assert calls == [[WIDE]] and len(w.sam.calls) == 2


@pytest.mark.parametrize('changes', [dict(rf_contact_mesh_candidates=False), dict(rf_contact_mesh=False),
                                    dict(max_retry_jobs_per_cue=1), dict(rf_negative_enabled=False)])
def test_no_speculative_loads(changes):
    w, calls = pipeline(**changes)
    row, = predict(w)
    assert not calls and not w.sam.calls and 'rf_negative' not in row


def test_overhang_alone_does_not_authorize_a_single_body_cut():
    w, calls = pipeline()
    row, = predict(w, [])
    assert not calls and 'rf_negative' not in row


def test_projected_rivals_must_be_exclusive_and_aligned():
    w, calls = pipeline()
    for wrong in ('duplicate', 'swapped', 'none'):
        shapes = [mask(), mask(60, 100)]
        if wrong == 'duplicate':
            shapes[1] = shapes[0]
        if wrong == 'swapped':
            shapes.reverse()
        w.contact_mesh = SimpleNamespace(predict=lambda image, boxes: calls.append(boxes) or shapes)
        with Image.new('RGB', (160, 100)) as im:
            state = SimpleNamespace(workflow=w, image=im, size=im.size, settings=w.settings, indices=[0, 1],
                                    trace=[dict(contact_signals=['unsupported_area']), {}])
            boxes = [[20, 10, 60, 90], [60, 10, 100, 90]]
            check = SimpleNamespace(state=state, xy=np.stack([pose_points(), pose_points()+[40, 0]]),
                                    valid=np.ones((2, 17), bool), bounds=boxes, settings=w.settings,
                                    _support=lambda *args, **kwargs: ([0, 5, 6], False))
            record = {}
            result = propose(check, 0, BOTH[1], 4., record)
            if wrong == 'none':
                own, other, plane = result
                assert (own[:, 0] < 60).all() and (other[:, 0] >= 60).all()
                np.testing.assert_array_equal(plane, mask(20, 58))
                reverse = mesh.evidence(state, boxes[::-1], {})
                np.testing.assert_array_equal(reverse[0], mask(62, 100))
            else:
                assert result is None
            assert budget(im, w.settings).used == {'rf_contact_mesh': 2}


def test_anny_is_an_explicit_distinct_cache_contract_and_needs_torso():
    a, _ = pipeline(rf_contact_mesh_anny=True)
    b, _ = pipeline()
    assert contract(a.settings)['rf_contact_mesh_weights'] == ('anny', rig.VERSION)
    assert contract(a.settings) != contract(b.settings)
    valid = np.arange(17) >= 11
    with Image.new('RGB', (160, 100)) as im:
        state = SimpleNamespace(image=im, workflow=a, settings=a.settings)
        report = {}
        assert mesh.evidence(state, [WIDE], report, poses=[(pose_points(), valid)]) is None
        assert report['mesh'] == 'insufficient_pose' and not budget(im, a.settings).used


def test_anny_rig_uses_measured_roll_and_returns_finite_vertices():
    # Build just enough rest joints to exercise the CPU fitting path without model files.
    m = object.__new__(rig.Anny)
    m.labels = ['root'] + rig.JOINTS
    m.heads = np.zeros((len(m.labels), 3))
    xy = pose_points()
    m.heads[1:, 0] = (xy[rig.COCO, 0]-38.)/60
    m.heads[1:, 2] = (60.-xy[rig.COCO, 1])/60
    m.parents = [-1] + [0]*len(rig.JOINTS)
    m.vertices = m.heads.copy()
    m.weights = np.ones((len(m.labels), 1))
    m.indices = np.arange(len(m.labels))[:, None]
    valid = np.ones(17, bool)
    for angle in (0, 90, 180):
        t = np.radians(angle)
        points = xy @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) + 90
        output = m.fit(points, valid)
        assert np.isfinite(output).all()
        np.testing.assert_allclose(output[1:], points[rig.COCO], atol=2)


def test_speculative_fit_keeps_existing_pair_retry_affordable():
    w, calls = pipeline(rf_seg_rotation_retry=True, rf_recover_pair=True, max_retry_jobs_per_cue=8)
    row, = predict(w)
    assert row['rf_mesh_generation']['mesh'] == 'budget'
    assert not calls and 'rf_contact_mesh' not in row['retry_budget']['used']
