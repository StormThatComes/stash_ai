"""A clipped shoulder can leave an intact measured head, shoulder and torso."""
from copy import deepcopy
import json
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from stash_ai.recognition.body_collection import collect
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.body_overlap import measure as overlap
from stash_ai.recognition.config import load
from stash_ai.recognition.contact_anchors import clean_witness, questionable_links
from stash_ai.recognition.contact_diagnostics import describe
from stash_ai.recognition.contact_face_evidence import measure, retained
from tests.test_contact_body_claims import body
from tests.test_recognition_contact_confirmation import row
from tests.test_recognition_contact_upper_body import get_mask, set_mask


def clipped_shoulder(supported=6):
    # Synthetic cue with one missing shoulder endpoint and an intact ipsilateral hip.
    face = SimpleNamespace(box=(98., 78., 46.375, 53.), score=.99,
                           landmarks=[[111., 95.], [126., 96.], [123.+.0446614*46.375, 109.],
                                      [113., 117.], [128., 117.]])
    points = [[-1., -1.] for _ in range(17)]
    points[:5] = [[123., 109.], [126., 96.], [111., 95.], [136., 100.], [101., 101.]]
    other_shoulder = 5 if supported == 6 else 6
    points[other_shoulder], points[supported] = [162.6, 142.8], [90., 142.8]
    points[supported+6] = [109., 236.]
    own = dict(bounds=[0, 0, 320, 320], keypoints=points)
    mask = np.zeros((320, 320), bool)
    mask[80:131, 98:144] = True
    mask[115:152, 108:137] = True
    mask[136:153, 82:146] = True
    mask[148:245, 87:137] = True
    set_mask(own, mask)
    peer = dict(bounds=[0, 0, 320, 320], keypoints=[[-1., -1.]]*17)
    return face, own, peer


@pytest.mark.parametrize('supported', [5, 6])
def test_cue_25_recovers_only_the_local_link(tmp_path, supported):
    face, own, peer = clipped_shoulder(supported)
    people = [peer, own]
    records = []
    measurements = [(dict(detected_people=2, view_shot=0, **overlap(p, people)), None) for p in people]
    collect(SimpleNamespace(collect_items=lambda db, image, batch: records.extend(batch)), None,
            SimpleNamespace(person_geometry=lambda *args: None), load(root=tmp_path), str(uuid.uuid4()),
            25, 25., None, [dict(id='face', rejected=None)], [face], captured=(people, [1], measurements))
    quality = records[1][0][1]['quality']
    assert quality['overlap'] == quality['box_overlap'] == 1.
    proof = quality['contact_face_evidence']
    upper = proof['upper_body']
    assert proof['full_body_reason'] == upper['connected_path']['reason'] == 'disconnected_head_shoulder'
    assert proof['own_mask_support'] == 11/12
    assert upper['head_error'] == pytest.approx(.0446614)
    assert upper['mask']['anatomy_support'] == 7/8
    assert upper['mask']['corridor_support'] == 11/21
    assert upper['mask']['max_gap'] == pytest.approx(.39134, abs=.0001)
    assert upper['peers'][0]['reason'] == 'peer_mask_unavailable'
    candidate = row(cue=25, local=False)
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    candidate['quality'] = json.dumps(dict(quality=quality))
    adjacent = body('previous', 24, 50, 'A', view_shot=1)
    checks = {}
    blocked = questionable_links([adjacent, candidate], defaults(), None, evidence=checks)
    check = checks['contact']
    assert check['temporal']['reason'] == 'no_eligible_witness'
    assert check['temporal']['neighbours'][0]['rejected'] == {'different_shot': 1}
    assert not blocked
    assert check['reason'] == 'same_frame_shoulder_hip_mask'
    recovery = upper['shoulder_hip_path']
    assert (recovery['shoulder_point'], recovery['hip_point']) == (supported, supported+6)
    assert 'same-side hip' in '\n'.join(describe(check))

    # A decisive temporal rival still vetoes local recovery.
    rival = body('rival', 26, 50, 'B')
    rival['geometry'] = candidate['geometry']
    assert questionable_links([candidate, rival], defaults(), SimpleNamespace(face_similarity=np.dot),
                              evidence=checks) == {'contact'}
    assert checks['contact']['reason'] == 'temporal_identity_conflict'


@pytest.mark.parametrize('change', [
    'cut_neck', 'cut_torso', 'unsupported_both', 'shoulder_island', 'mouth_island',
    'wrong_side_hip', 'borrowed_hip', 'conflicted_hip', 'collapsed_same_side_torso',
    'rival_face', 'rival_pose', 'rival_mask_shoulder', 'rival_mask_crosses_torso', 'loose_head',
])
def test_local_shoulder_recovery_rejects_missing_or_competing_evidence(change):
    face, own, peer = clipped_shoulder()
    mask = get_mask(own)
    faces = [face]
    if change == 'cut_neck':
        mask[131] = False
    elif change == 'cut_torso':
        mask[197] = False
    elif change == 'unsupported_both':
        mask[141:145, 88:93] = False
    elif change == 'shoulder_island':
        mask[142, 162] = True
    elif change == 'mouth_island':
        mask[116:119, 112:115] = False
        mask[117, 113] = True
    elif change == 'wrong_side_hip':
        own['keypoints'][11], own['keypoints'][12] = own['keypoints'][12], [-1., -1.]
    elif change == 'borrowed_hip':
        own['pose_refinement']['temporal_prompts'] = [[12, own['keypoints'][12]]]
    elif change == 'conflicted_hip':
        own['pose_refinement']['joint_ownership_withheld'] = [12]
    elif change == 'collapsed_same_side_torso':
        own['keypoints'][11], own['keypoints'][12] = own['keypoints'][12], [126., 143.]
    elif change == 'rival_face':
        faces.append(deepcopy(face))
    elif change == 'rival_pose':
        peer['keypoints'][1:3] = deepcopy(own['keypoints'][1:3])
    elif change.startswith('rival_mask'):
        peer['bounds'] = [60, 115, 180, 250]
        foreign = np.zeros((135, 120), bool)
        if change == 'rival_mask_shoulder':
            foreign[142-115, 162-60] = True
        else:
            foreign[197-115] = True
        set_mask(peer, foreign)
    else:
        face.landmarks[2][0] = 123.+.11*46.375
    set_mask(own, mask)
    proof = measure(face, own, [own, peer], face_id='face', faces=faces, head_error=.25)
    assert not proof['confirmed'], proof
    if change == 'rival_mask_shoulder':
        assert proof['reason'] == 'peer_mask_contact'
    if change == 'loose_head':
        assert proof['upper_body']['shoulder_hip_path'] == dict(reason='head_landmark_mismatch', head_error_limit=.10)
    if change == 'rival_pose':
        assert proof['reason'] == 'competing_pose_head'
        assert proof['upper_body']['peers'][0]['competing_head']


def test_foreign_pixels_off_the_torso_path_leave_a_local_assignment_only():
    face, own, peer = clipped_shoulder()
    peer['bounds'] = [60, 115, 180, 250]
    foreign = np.zeros((135, 120), bool)
    foreign[197-115, 115-60] = True  # A single foreign pixel leaves a path on either side.
    set_mask(peer, foreign)
    own_mask = get_mask(own)
    own['bounds'] = [72, 60, 210, 280]
    set_mask(own, own_mask[60:280, 72:210])
    before = deepcopy(own)
    for people in ([own, peer], [peer, own]):
        proof = measure(face, own, people, face_id='face')
        assert proof['reason'] == 'same_frame_shoulder_hip_mask'
        quality = dict(detected_people=2, overlap=0., box_overlap=1., contact_face_evidence=proof)
        assert not clean_witness({'face': 'face'}, quality)
    assert own == before


def test_v9_proof_keeps_its_recorded_mask_decision():
    old = dict(version='same-cue-head-torso-v9-face-base-measured-hips', face='face',
               confirmed=False, reason='disconnected_head_shoulder')
    assert retained({'face': 'face'}, {'contact_face_evidence': old}) == old
