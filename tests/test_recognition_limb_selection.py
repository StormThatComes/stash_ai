"""Replacements must earn large changes to an already supported limb."""

import numpy as np
import pytest
from PIL import Image

from stash_ai.recognition import rf_rotation
from stash_ai.recognition.pose_refinement import RefinedPMPose
from stash_ai.recognition.pose_refinement_config import defaults
from stash_ai.recognition.rf_instances import Proposal


BOX = (0, 0, 320, 160)


def pose(score=.90):
    # A horizontal subject. The straight left leg runs from x=152 to x=290.
    points = np.array([[
        (28, 80), (19, 90), (19, 70), (36, 98), (36, 62),
        (70, 111), (70, 49), (116, 126), (116, 34), (163, 130), (163, 30),
        (152, 101), (152, 59), (222, 101), (222, 59), (290, 101), (290, 59),
    ]], dtype=np.float32)
    scores = np.full((1, 17), score, dtype=np.float32)
    return points, scores, dict(presence=np.ones_like(scores), visibility=np.ones_like(scores),
                               flip_agreement=np.ones_like(scores), alt_strength=scores.copy())


def drift():
    retry = pose(.91)
    retry[0][0, 13] = (125, 101)
    retry[1][0, 13] = .80
    retry[2]['alt_strength'][:] = 0
    return retry


def rotate(first, retry, *, mask=None, rivals=(), reference=None, extra=(), **options):
    settings = dict(defaults(), rf_mask_first=True, **options)
    target = Proposal(1, mask, .95) if mask is not None else None
    trace = {}
    with Image.new('RGB', BOX[2:]) as image:
        args = (image, BOX, 0, first, target, rivals, reference, settings, ([], None), trace)
        assert 270 in rf_rotation.plan(*args)
        selected = rf_rotation.choose(None, image, image, *args[1:], trials=[(270, retry), *extra])
    return selected, trace


def test_whole_pose_gain_cannot_buy_a_97px_knee_error():
    from stash_ai.recognition.detection_phases import Person, _details

    first, retry = pose(), drift()
    mask = np.ones(BOX[2:][::-1], bool)
    selected, trace = rotate(first, retry, mask=mask)
    assert [row['quality'] for row in trace['variants']] == [19.7, 19.76]
    assert trace['angle'] == 270
    np.testing.assert_array_equal(selected[0][0, 13], first[0][0, 13])
    assert trace['limb_angles'] == {'left_leg': 0}
    note = _details(Person('D0', BOX), dict(rf_pose=trace)).note
    assert 'roll=270°' in note and 'left_leg=0°' in note
    for array, original, rotated in zip((*selected[:2], *selected[2].values()),
                                         (*first[:2], *first[2].values()), (*retry[:2], *retry[2].values())):
        np.testing.assert_array_equal(array[0, [13, 15]], original[0, [13, 15]])
        np.testing.assert_array_equal(array[0, [9, 14]], rotated[0, [9, 14]])
    assert retry[0][0, 13, 0] == 125 and first[1][0, 9] == pytest.approx(.90)


@pytest.mark.parametrize('filtering', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
def test_masked_pass_keeps_good_first_leg_and_new_wrist(filtering, enabled):
    settings = dict(defaults(), pose_second_pass=True, mask_keypoint_filtering=filtering)
    if not enabled:
        settings['limb_drift_fraction'] = 0
    owner = RefinedPMPose(None, None, settings)
    original, refined, result = pose(), drift(), pose()
    refined[0][0, 9] += (4, 0)
    records = [dict(detector_bounds=BOX)]
    pending = [(0, BOX, np.ones(BOX[2:][::-1], bool), [5, 6, 11, 12])]
    owner._apply_second_pass(pending, result, records, original, refined)
    assert records[0]['status'] == 'refined'
    assert result[0][0, 9, 0] == 167
    if not enabled:
        assert result[0][0, 13].tolist() == [125, 101]
        assert 'restored_first_pass_joints' not in records[0]
        return
    assert result[0][0, 13].tolist() == [222, 101]
    assert records[0]['restored_first_pass_joints'] == [13, 15]
    assert result[1][0, 13] == pytest.approx(.90)
    assert result[2]['alt_strength'][0, 13] == pytest.approx(.90)


def test_expanded_mask_can_recover_a_knee_beyond_the_detector_crop():
    settings = dict(defaults(), pose_second_pass=True, mask_keypoint_filtering=True)
    owner = RefinedPMPose(None, None, settings)
    first, retry, result = pose(), pose(.8), pose()
    first[0][0, 15] = (208, 48)
    retry[0][0, 13] = (252, 101)
    pending = [(0, BOX, np.ones(BOX[2:][::-1], bool), [5, 6, 11, 12])]
    records = [dict(detector_bounds=(0, 0, 235, 160))]
    owner._apply_second_pass(pending, result, records, first, retry)
    assert records[0]['box_expanded']
    np.testing.assert_array_equal(result[0][0, [13, 15]], retry[0][0, [13, 15]])


def test_different_legs_can_come_from_different_admitted_views():
    first, retry, third = pose(.85), drift(), pose(.80)
    retry[0][0, 14] = (120, 59)
    third[0][0, 13] = (222, 104)
    third[1][0, 13] = .98
    selected, trace = rotate(first, retry, extra=[(90, third)])
    assert trace['angle'] == 270
    assert trace['limb_angles'] == {'left_leg': 90, 'right_leg': 0}
    assert selected[0][0, 13].tolist() == [222, 104]
    assert selected[0][0, 14].tolist() == [222, 59]
    assert selected[1][0, 15] == pytest.approx(.80)
    assert selected[1][0, 16] == pytest.approx(.85)
    assert selected[1][0, 5] == pytest.approx(.91)
    assert trace['selected']['supported'] == 17


def test_consistent_bent_leg_can_win_despite_large_motion():
    first, retry = pose(), pose(.94)
    first[1][0, 13] = .60
    retry[0][0, 13] = (197, 50)
    retry[0][0, 15] = (250, 96)
    selected, trace = rotate(first, retry)
    assert trace['angle'] == 270 and 'limb_angles' not in trace
    assert selected is retry


def test_correcting_swapped_sides_must_not_duplicate_the_winning_right_leg():
    first, retry = pose(.85), pose(.91)
    first[0][0, [13, 15]] = retry[0][0, [14, 16]]
    first[1][0, [13, 15]] = .96
    selected, trace = rotate(first, retry)
    assert trace['angle'] == 270 and selected is retry
    assert selected[0][0, 13, 1] != selected[0][0, 14, 1]


def test_ankle_motion_alone_cannot_replace_a_stable_knee_even_if_the_other_leg_moves():
    first, retry = pose(), drift()
    retry[0][0, 14] += (2, 0)
    retry[0][0, 16] = (265, 22)
    first[2]['visibility'][0, 14] = .8
    selected, trace = rotate(first, retry)
    assert trace['limb_angles'] == {'left_leg': 0}
    np.testing.assert_array_equal(selected[0][0, [14, 16]], retry[0][0, [14, 16]])
    assert selected[2]['visibility'][0, 14] == 1


def test_independent_verification_can_correct_a_confident_first_pass():
    first, retry = pose(), pose(.92)
    retry[0][0, 13] = (214, 55)
    retry[1][0, 13] = .81
    selected, trace = rotate(first, retry, reference=retry[0][0])
    assert trace['angle'] == 270 and selected is retry


def test_length_change_can_outweigh_higher_confidence():
    first, retry = pose(), drift()
    first[1][0, 13] = .60
    retry[1][0, 13] = .99
    selected, trace = rotate(first, retry)
    assert trace['angle'] == 270
    assert selected[0][0, 13, 0] == 222


def test_missing_ankle_is_not_required_or_fabricated():
    first, retry = pose(), drift()
    for row in (first, retry):
        row[0][0, 15] = -1
        row[1][0, 15] = 0
    selected, trace = rotate(first, retry, mask=np.ones(BOX[2:][::-1], bool))
    assert trace['limb_angles'] == {'left_leg': 0}
    assert selected[0][0, 13, 0] == 222
    assert selected[1][0, 15] == 0 and selected[2]['alt_strength'][0, 15] == 0


def test_other_roll_cannot_introduce_a_new_jump_at_a_stable_ankle():
    first, retry, third = pose(.85), drift(), pose(.8)
    third[1][0, 13] = .99
    third[0][0, 15] = (227, 33)
    selected, trace = rotate(first, retry, extra=[(90, third)])
    assert trace['limb_angles'] == {'left_leg': 0}
    assert selected[0][0, 15].tolist() == [290, 101]


def test_adjacent_evidence_can_confirm_an_elbow_correction():
    from stash_ai.recognition.limb_selection import View, select

    first, retry = pose(), pose()
    retry[0][0, 7] = (117, 78)
    retry[1][0, 7] = .8
    views = {0: View(first), 90: View(retry)}
    assert select(views, 90, BOX, None, defaults()) == {'left_arm': (0, [7, 9])}
    views[90] = View(retry, adjacent=(7,))
    assert select(views, 90, BOX, None, defaults()) == {}


@pytest.mark.parametrize('filtering', [False, True])
def test_batched_refinement_never_restores_a_competing_persons_knee(filtering):
    settings = dict(defaults(), pose_second_pass=True, mask_keypoint_filtering=filtering)
    owner = RefinedPMPose(None, None, settings)

    def batch(row):
        return (np.repeat(row[0], 2, axis=0), np.repeat(row[1], 2, axis=0),
                {k: np.repeat(v, 2, axis=0) for k, v in row[2].items()})

    # Person 1 copied the first person's left knee, with separate hips.
    original = batch(pose())
    original[0][0, 11] = (202, 45)
    original[0][0, 15] = (263, 57)
    result = batch(pose())
    records = [dict(detector_bounds=BOX) for _ in range(2)]
    pending = [(1, BOX, np.ones(BOX[2:][::-1], bool), [5, 6, 11, 12])]
    owner._apply_second_pass(pending, result, records, original, drift())
    assert records[1]['status'] == 'refined'
    assert 13 not in records[1].get('restored_first_pass_joints', ())
    assert result[0][1, 13, 0] == 125
    assert result[0][0, 13, 0] == 222


@pytest.mark.parametrize('case', ['weak', 'absent', 'flip', 'off_mask', 'disconnected', 'rival', 'hip_drift'])
def test_unreliable_or_unrelated_chain_cannot_overrule_a_retry(case):
    first, retry = pose(.83), drift()
    mask = np.ones(BOX[2:][::-1], bool)
    rival = np.zeros_like(mask)
    if case == 'weak':
        first[1][0, 13] = .1
    elif case == 'absent':
        first[2]['presence'][0, 13] = .1
    elif case == 'flip':
        first[2]['flip_agreement'][0, 13] = .1
    elif case == 'off_mask':
        mask[101, 222] = False
    elif case == 'disconnected':
        mask[101, 170:210] = False
    elif case == 'rival':
        rival[101, 222] = True
    elif case == 'hip_drift':
        retry[0][0, 11] += (22, 0)
    selected, trace = rotate(first, retry, mask=mask, rivals=[Proposal(2, rival, .98)])
    assert trace['angle'] == 270 and selected is retry


@pytest.mark.parametrize('fraction', [0., .3])
def test_disabled_and_subthreshold_motion_preserve_the_selected_view(fraction):
    retry = drift()
    selected, _ = rotate(pose(), retry, limb_drift_fraction=fraction)
    assert selected is retry


def test_drift_setting_editor_validation_and_cache_scope():
    from stash_ai.recognition.config import load
    from stash_ai.recognition.pose_refinement_config import contract
    from stash_ai.recognition.tune_editor import Settings

    editor = Settings(load())
    field = 'pose.mask.limb_drift_fraction'
    assert editor.value(field) == .08
    editor.edit(field, '0.12')
    assert editor.effective().data['sapiensid']['pose']['refinement']['limb_drift_fraction'] == .12
    for bad in ('1.01', '-0.01', 'nan'):
        with pytest.raises(ValueError):
            editor.edit(field, bad)
    plain = dict(defaults(), enabled=True, pose_second_pass=False)
    rf = dict(plain, backend='rfdetr_seg_large', rf_mask_first=True)
    for settings in (plain, dict(rf, rf_rotation='off')):
        assert contract(settings) == contract(dict(settings, limb_drift_fraction=0))
    for settings in (rf, dict(plain, pose_second_pass=True)):
        off = dict(settings, limb_drift_fraction=0)
        old = {k: v for k, v in settings.items() if k != 'limb_drift_fraction'}
        assert contract(old) == contract(off) != contract(settings)
        assert contract(settings) != contract(dict(settings, limb_drift_fraction=.12))


@pytest.mark.parametrize('backend', ['pmpose', 'vitpose_plus_large', 'sapiens'])
def test_prior_evidence_is_a_frozen_rival_and_never_a_cache_hit(backend):
    from types import SimpleNamespace
    from stash_ai.recognition import body_observations, inference_contracts
    from stash_ai.recognition.config import defaults as config_defaults

    config = SimpleNamespace(data=config_defaults())
    settings = config.data['sapiensid']['pose']
    settings['backend'] = backend
    mask = settings['refinement']
    mask.update(enabled=True, backend='rfdetr_seg_large', rf_mask_first=True, pose_second_pass=False)
    mask.pop('limb_drift_fraction')
    old = body_observations.contract(config)
    cached = inference_contracts.pose(config)
    mask['limb_drift_fraction'] = .08
    current = body_observations.contract(config)
    assert cached != inference_contracts.pose(config) and old != current
    assert body_observations.compatible_contracts(config)[:2] == [current, old]
    assert mask['limb_drift_fraction'] == .08


@pytest.mark.parametrize('backend', ['vitpose_plus_large', 'sapiens'])
def test_generic_masked_pass_cache_tracks_joint_score_floor(backend):
    from types import SimpleNamespace
    from stash_ai.recognition import inference_contracts
    from stash_ai.recognition.config import defaults as config_defaults

    config = SimpleNamespace(data=config_defaults())
    settings = config.data['sapiensid']['pose']
    settings['backend'] = backend
    settings['refinement'].update(enabled=True, pose_second_pass=True, mask_keypoint_filtering=False)
    previous = inference_contracts.pose(config)
    settings['keypoint_score_threshold'] += .1
    assert inference_contracts.pose(config) != previous
