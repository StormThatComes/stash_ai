"""Directed RF retries on top-down poses, including the Sapiens score proxy."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import profiling, rf_rotation
from stash_ai.recognition.pose_masks import ConfidencePose
from stash_ai.recognition.pose_refinement_config import contract, defaults
from stash_ai.recognition.rf_instances import Proposal
from tests.test_recognition_pose_refinement import pose_points

WIDE = [0, 0, 160, 100]
TALL = [0, 0, 75, 100]


def settings(**overrides):
    options = dict(defaults(), enabled=True, backend='rfdetr_seg_large', rf_mask_first=True,
                   rf_rotation='targeted', rf_min_joints=6, min_keypoint_score=.45,
                   min_presence=0., min_visibility=0.)
    return dict(options, **overrides)


def prediction(points, score=.80):
    scores = np.full((1, 17), score, dtype=np.float32)
    return points[None], scores, dict(presence=scores.copy(), visibility=scores.copy())


def attempt(points, *, box=WIDE, score=.80, mask=None, rivals=(), copied=False, reference=None, **options):
    target = Proposal(1, mask, .9) if mask is not None else None
    trace = {'copied_core': copied}
    with Image.new('RGB', (160, 100)) as image, profiling.pipeline_scope(True):
        angles = rf_rotation.plan(image, box, 0, prediction(points, score), target, rivals, reference,
                                  settings(**options), ([], None), trace)
        return angles, profiling.pipeline_snapshot()['counts']


@pytest.mark.parametrize('direction,expected', [
    ((0, 25), []), ((2, 25), []), ((-1, 25), []),
    ((25, 0), [270]), ((-25, 0), [90]), ((0, -25), [180]),
    ((25, 25), [315]), ((-25, 25), [45]), ((25, -25), [225]),
])
def test_trusted_torso_directs_one_turn_or_keeps_upright(direction, expected):
    xy = pose_points() + [30, 0]
    xy[[11, 12]] = xy[[5, 6]] + direction
    angles, counts = attempt(xy)
    assert angles == expected
    assert counts['rf_rotation_targeted_torso'] == counts['rf_rotation_trigger_wide'] == 1
    assert counts.get('refinement_retry_jobs_rf_rotation', 0) == len(expected)
    assert counts.get('rf_rotation_targeted_upright', 0) == int(not expected)


def test_tall_clean_pose_and_disabled_rotation_do_no_work():
    assert attempt(pose_points(), box=TALL) == ([], {})
    assert attempt(pose_points(), rf_rotation='off') == ([], {})


def test_foreign_copied_disputed_or_inconsistent_torso_cannot_direct_the_rotation():
    xy = pose_points()
    rival = np.zeros((100, 160), bool)
    rival[35, :] = True
    for reason, options in [
        ('foreign', dict(rivals=[Proposal(2, rival, .9)])),
        ('copied', dict(copied=True)),
        ('disputed', dict(reference=xy + 40)),
    ]:
        angles, counts = attempt(xy, **options)
        assert angles == [90, 270]
        assert counts['rf_rotation_trigger_' + reason] == counts['rf_rotation_targeted_box'] == 1
    xy[11] = (28, 12)
    assert attempt(xy)[0] == [90, 270]
    xy[11:13] = xy[5:7]
    assert attempt(xy)[0] == [90, 270]
    xy[6] = xy[11] = (-1, -1)
    assert attempt(xy)[0] == [90, 270]


@pytest.mark.parametrize('vertical', [True, False])
def test_weak_pose_mask_axis_and_budget_are_independent_of_eigenvector_sign(monkeypatch, vertical):
    y, x = np.indices((100, 160))
    mask = (np.abs(x - .1*y - 25) < 10) if vertical else (np.abs(y - .1*x - 25) < 10)
    kwargs = dict(mask=mask, score=.45)
    xy = pose_points()
    adaptive, _ = attempt(xy, rf_rotation='adaptive', **kwargs)
    assert len(adaptive) == 5
    angles, counts = attempt(xy, **kwargs)
    assert len(angles) == (1 if vertical else 2)
    assert all(45 <= angle <= 315 and angle in adaptive for angle in angles)
    assert counts['rf_rotation_targeted_mask'] == counts['rf_rotation_trigger_low_support'] == 1
    original = np.linalg.eigh
    def reverse(matrix):
        values, vectors = original(matrix)
        return values, -vectors
    monkeypatch.setattr(np.linalg, 'eigh', reverse)
    assert attempt(xy, **kwargs)[0] == angles
    limited, counts = attempt(xy, max_retry_jobs_per_cue=1, **kwargs)
    assert limited == angles[:1]
    assert counts.get('refinement_budget_skipped_rf_rotation', 0) == int(not vertical)


def test_weak_unoriented_silhouette_uses_only_box_fallback():
    mask = np.zeros((100, 160), bool)
    mask[10:60, 10:60] = True
    assert attempt(pose_points(), mask=mask, score=.1, box=TALL)[0] == [180]
    assert attempt(pose_points(), mask=mask, score=.1)[0] == [90, 270]


@pytest.mark.parametrize('better', [False, True])
def test_only_selected_retries_increment_the_win_counter(better):
    xy = pose_points() + [30, 0]
    xy[[11, 12]] = xy[[5, 6]] + [25, 0]
    first = prediction(xy, .65)
    retry = prediction(xy, .9 if better else .65)
    trace = {}
    with Image.new('RGB', (160, 100)) as image, profiling.pipeline_scope(True):
        args = (image, WIDE, 0, first, None, [], None, settings(), ([], None), trace)
        assert rf_rotation.plan(*args) == [270]
        rf_rotation.choose(None, image, image, *args[1:], trials=[(270, retry)])
        counts = profiling.pipeline_snapshot()['counts']
    assert counts['rf_rotation_evaluated_people'] == 1
    assert counts.get('rf_rotation_selected_people', 0) == int(better)
    assert trace['angle'] == (270 if better else 0)


def test_sapiens_pipeline_keeps_mask_first_and_skips_unnecessary_rolls():
    from stash_ai.recognition.pose_masks import PoseMasks
    from stash_ai.recognition.rf_workflow import wrap
    from tests.test_recognition_rfdetr_mask_admission import Instances, mask

    def run(mode):
        options = settings(rf_rotation=mode, pose_second_pass=False, rf_local_retry=False)
        calls = []
        def estimate(frames):
            calls.append(len(frames))
            return [prediction(pose_points())[:2] for _ in frames]
        raw = ConfidencePose(SimpleNamespace(batch_size=4, predict_many=estimate))
        owner = PoseMasks(raw, Instances([(1, mask(10, 145), .95)], options), options)
        pipeline = wrap(owner, owner, None, 'cpu')
        with Image.new('RGB', (160, 100)) as a, Image.new('RGB', (160, 100)) as b:
            rows = pipeline.predict_many([(a, [WIDE]), (b, [WIDE])])
        return calls, rows, owner.segmenter.frames

    calls, targeted, frames = run('targeted')
    previous, adaptive, _ = run('adaptive')
    _, upright, _ = run('off')
    assert calls == [2] and len(previous) > 1 and frames == 2
    for row, sweep, original in zip(targeted, adaptive, upright, strict=True):
        trace = row[3][0]['rf_pose']
        assert trace['query'] == 1 and trace['angle'] == 0
        assert trace['variants'] == sweep[3][0]['rf_pose']['variants'][:1]
        assert len(sweep[3][0]['rf_pose']['variants']) > 1
        np.testing.assert_array_equal(row[0], original[0])


def test_tuner_and_cache_contract_only_change_for_explicit_mask_first():
    from stash_ai.recognition.config import load
    from stash_ai.recognition.detection_parameters import apply_edits
    from stash_ai.recognition.tune_editor import CHOICES, Settings

    config, _ = apply_edits(load(Path(__file__).resolve().parents[1] / 'facial_recognition.yml'),
                            {'pose.estimator.backend': 'sapiens', 'pose.mask.backend': 'rfdetr_seg_large',
                             'pose.mask.rf_mask_first': True})
    editor = Settings(config)
    assert 'targeted' in CHOICES['pose.mask.rf_rotation']
    editor.edit('pose.mask.rf_rotation', 'targeted')
    updated, _ = apply_edits(config, editor.differences())
    before = config.data['sapiensid']['pose']['refinement']
    after = updated.data['sapiensid']['pose']['refinement']
    assert before['rf_rotation'] == 'adaptive'
    assert after['rf_rotation'] == 'targeted' and contract(before) != contract(after)
    assert contract(dict(before, rf_mask_first=False)) == contract(dict(after, rf_mask_first=False))


def test_sweep_across_camera_roll_never_requests_a_full_search():
    # The torso gives a signed direction. Mask geometry alone cannot resolve
    # upside down vs upright. Exercise both cases around the entire circle.
    y, x = np.indices((100, 160))
    upright = pose_points()
    upright[[11, 12], 0] = upright[[5, 6], 0]
    for angle in range(0, 360, 5):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        points = (upright - [38, 48]) @ np.array([[c, s], [-s, c]]) + [80, 50]
        expected = [angle] if 45 <= angle <= 315 else []
        assert attempt(points)[0] == expected
        silhouette = (np.abs((x - 80)*c + (y - 50)*s) < 9) & (np.abs((y - 50)*c - (x - 80)*s) < 41)
        rolls, _ = attempt(points, score=.4, mask=silhouette)
        assert 1 <= len(rolls) <= 2 and len(rolls) == len(set(rolls))
        assert all(45 <= roll <= 315 for roll in rolls)


def test_cli_profile_tracks_rotation_and_sapiens_stages():
    torch = pytest.importorskip('torch')
    from stash_ai.recognition.command_profile import Capture
    from stash_ai.recognition.pose_crop_policy import CropPolicy
    from stash_ai.recognition.sapiens_pose import SapiensPose
    from tests.test_recognition_command_profile import Probe

    def heatmaps(inputs):
        return torch.zeros((len(inputs), 17, 256, 192))

    pose = SapiensPose(heatmaps, device='cpu', batch_size=4, compact_head=True,
                       first_pass=CropPolicy('fit', 'white'))
    capture = Capture(Probe())
    with Image.new('RGB', (160, 100)) as image, capture.recording('test'), profiling.pipeline_scope(True):
        trace = {}
        raw = prediction(pose_points(), score=.3)
        rf_rotation.choose(ConfidencePose(pose), image, image, WIDE, 0, raw, None, [], None,
                           settings(), ([], None), trace)
    counts = capture.inference_profile['counts']
    assert counts['rf_rotation_candidates'] == counts['rf_rotation_evaluated_people'] == 1
    assert counts['rf_rotation_trigger_low_support'] == counts['rf_rotation_trigger_wide'] == 1
    assert counts['refinement_retry_jobs_rf_rotation'] == 2
    assert not counts.get('rf_rotation_selected_people')
    for stage in ('rf_rotation_predict', 'sapiens_pose_select_maps', 'sapiens_pose_mask_padding'):
        assert capture.stages[stage].calls == 2
