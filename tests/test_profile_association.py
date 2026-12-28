"""Preserve original measurements when a masked side view has a common offset."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from stash_ai.recognition import body_observations, person_association
from stash_ai.recognition.config import defaults
from stash_ai.recognition.detection_associations import explain_associations
from stash_ai.recognition.models import checked_detection
from stash_ai.recognition.sapiensid_backend import associate, association_rejection
from tests.test_face_mask_ownership import collect, face
from tests.test_recognition_contact_upper_body import set_mask


def profile(mirror=False):
    marks = [[70, 88], [84, 83], [70, 96], [77, 109], [89, 105]]
    points = [[88, 99], [102, 86], [79, 90], [135, 90], [69, 104], [154, 150], [59, 161]]
    if mirror:
        marks = [[188-marks[i][0], marks[i][1]] for i in (1, 0, 2, 4, 3)]
        points = [[188-points[i][0], points[i][1]] for i in (0, 2, 1, 4, 3, 6, 5)]
    detection = checked_detection([64, 60, 60, 70, *np.ravel(marks), .98])
    person = dict(bounds=[30, 40, 190, 210], score=.98, keypoints=points+[[-1., -1.]]*10,
                  pose_refinement=dict(separated=True, mask_applied={}))
    mask = np.zeros((170, 160), bool)
    mask[12:100, 31:108] = True
    mask[95:, 10:135] = True
    if mirror:
        # Reflect the silhouette about x=94 in the crop starting at x=30.
        mask[:, :129] = mask[:, 128::-1].copy()
    set_mask(person, mask)
    return detection, person, mask


@pytest.mark.parametrize('mirror', [False, True])
def test_profile_requires_mask_and_keeps_raw_distances_in_audit_and_collection(mirror):
    detection, owner, _ = profile(mirror)
    before = deepcopy(owner)
    assert association_rejection(detection, owner) == 'head_landmark_mismatch'
    matches = associate([detection], [owner])
    assert matches == [0] and owner == before
    audit, = explain_associations([detection], [owner], matches)
    assert audit['reason'] is None and audit['candidates'] == [0]
    proof = audit['mask_face_association']
    assert proof['reason'] == 'masked_profile_offset' and proof['head_error'] > .30
    assert proof['residual'] < .12 and proof['face_fraction'] == 1
    linked, quality, unavailable = collect(owner, [detection])
    assert linked == '0' and not unavailable
    assert quality['mask_face_association'] == proof
    assert owner['pose_refinement']['mask_applied']['contact_confirmation']
    assert owner['keypoints'] == before['keypoints']


@pytest.mark.parametrize('block', ['frontal', 'swapped', 'drift', 'no_anchor', 'extreme',
                                   'borrowed', 'occluded', 'no_nose', 'mask_gap', 'partial',
                                   'no_mask', 'disabled', 'conflicted', 'duplicate', 'peer_face',
                                   'peer_box', 'stale_bounds', 'unseparated', 'wrong_direction'])
def test_profile_cannot_hide_ambiguous_or_incomplete_measurements(block):
    detection, owner, mask = profile()
    pts, details = owner['keypoints'], owner['pose_refinement']
    extra_faces, extra_people = [], []
    if block == 'frontal':
        detection = checked_detection([*detection.row[:8], 79, 96, *detection.row[10:]])
    elif block == 'swapped':
        pts[1], pts[2] = pts[2], pts[1]
    elif block == 'drift':
        pts[2] = [72, 90]
    elif block == 'no_anchor':
        pts[2] = [85, 90]
    elif block == 'extreme':
        pts[0] = [91, 99]
    elif block == 'borrowed':
        details['temporal_prompts'] = [[0, pts[0]]]
    elif block == 'occluded':
        owner['keypoint_visibility'] = [1.]*6+[.2]
    elif block == 'no_nose':
        pts[0] = [-1., -1.]
    elif block == 'mask_gap':
        mask[97] = False
        set_mask(owner, mask)
    elif block == 'partial':
        owner['bounds'][0] = 67
        set_mask(owner, mask[:, 37:])
    elif block == 'no_mask':
        del details['overlap_mask']
    elif block == 'disabled':
        details['mask_usage'] = dict(contact_confirmation=False)
    elif block == 'conflicted':
        details['pose_ownership_blocked'] = True
    elif block == 'duplicate':
        extra_people.append(deepcopy(owner))
    elif block == 'peer_face':
        extra_faces.append(face(161))
    elif block == 'peer_box':
        extra_people.append(dict(bounds=[119, 90, 240, 190], keypoints=[]))
    elif block == 'stale_bounds':
        details['bounds'][1] += 1
    elif block == 'unseparated':
        details['separated'] = False
        extra_people.append(dict(bounds=[200, 30, 300, 240], keypoints=[]))
    elif block == 'wrong_direction':
        pts[1] = [93, 86]
        pts[2] = [67, 87]
    assert associate([detection, *extra_faces], [owner, *extra_people])[0] is None


def test_strict_limit_and_standard_matches_take_precedence():
    detection, owner, _ = profile()
    for limit in (0, .15, .199):
        assert associate([detection], [owner], limit) == [None]
    assert associate([detection], [owner], .32) == [0]
    assert 'mask_face_association' not in explain_associations([detection], [owner], [0], .32)[0]
    strict = deepcopy(owner)
    strict['keypoints'][:3] = [[70, 96], [84, 83], [70, 88]]
    assert associate([detection], [owner, strict]) == [1]
    assert associate([detection], [strict, owner]) == [0]


def test_profile_version_recollects_the_previous_mask_only_links():
    cfg = SimpleNamespace(data=defaults())
    with person_association.previous_version('contact-head-ownership-v21'):
        old = body_observations.contract(cfg)
        assert person_association.policy()['max_head_distance'] == .20
    current, *prior = body_observations.compatible_contracts(cfg)
    assert current != old and old in prior
