"""The ear axes must bracket the face on both readings before resolving sparse views."""
import numpy as np
import pytest

from stash_ai.recognition import rf_head_retry as retry
from stash_ai.recognition.limb_selection import View
from stash_ai.recognition.models import checked_detection
from stash_ai.recognition.pose_refinement_config import defaults
from tests.test_rf_exclusive_head import FACE, BOX, packed, pose_points, prediction


def attempt(*, score=.98, head=(0,1,2), body=(5,6,7,9,11), shift=0,
            reverse=False, hole=False, move_ear=False, visible=True, contested=False):
    points = pose_points()
    points[1:5] = points[[2,1,4,3]]
    base = prediction(points.copy())
    base[1][:] = .01
    base[1][0, [3,4,*body]] = .95
    trial = prediction(points.copy())
    trial[1][:] = .01
    trial[1][0, [3,4,*body,*head]] = .95
    trial[0][0,11,0] += shift
    if reverse:
        trial[0][0,3:5] = points[[4,3]]
    if move_ear:
        trial[0][0,3,1] += 5
    if not visible:
        trial[1][0,4] = .01
    mask = np.ones((80,40), bool)
    if hole:
        mask[50,13:15] = False
    record = dict(bounds=list(BOX), rf_pose=dict(variants=[{}]), status='masked',
                  mask_valid=True, overlap_mask=packed(mask))
    if contested:
        record["point_exclusions"] = {"near_peer": 1 << 3}
    row = (*base, [record])
    cfg = defaults()
    face = checked_detection([*FACE.row[:-1], score])
    old = base[0].copy()
    candidates = list(retry._candidates(row, [face], cfg))
    if not candidates:
        return []
    retry._apply(row, candidates[0], View(trial), cfg, 'rotation', 90, [face])
    np.testing.assert_array_equal(base[0][:,3:], old[:,3:])
    return record['rf_pose']['head_retry']['joints']


def test_repeated_ears_and_both_shoulders_support_measured_eyes():
    assert attempt(head=(1,2), body=(5,6)) == [1,2]


def test_both_ears_and_full_head_corroborate_lower_detector_confidence():
    assert attempt(score=.87) == [0,1,2]
    assert not attempt(score=.82)
    assert not attempt(score=.87, head=(0,1))
    assert not attempt(score=.87, body=(5,6))


def test_long_torso_requires_a_stable_arm_and_foreground_between_hip_readings():
    assert attempt(shift=7) == [0,1,2]
    assert not attempt(shift=8)
    assert not attempt(shift=7, hole=True)
    assert not attempt(shift=7, body=(5,6,7,11))


@pytest.mark.parametrize('bad', [dict(reverse=True), dict(visible=False), dict(move_ear=True), dict(contested=True)])
def test_wrong_or_missing_ear_is_not_support(bad):
    assert not attempt(head=(1,2), body=(5,6), **bad)
    assert not attempt(score=.87, **bad)
    assert not attempt(shift=7, **bad)
