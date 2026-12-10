"""Confirm a locally exclusive face when the owner's silhouette is unavailable."""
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
from stash_ai.recognition.sapiensid_backend import associate
from tests.test_contact_body_claims import body
from tests.test_recognition_contact_confirmation import row, sample
from tests.test_recognition_contact_upper_body import set_mask


def cue():
    face, own = sample(148)
    other_face, peer = sample(242)
    own['bounds'] = [0, 0, 288, 256]
    peer['bounds'] = [116, 0, 404, 256]
    own['keypoints'][0] = [148 + .0372319 * face.box[2], 100.]
    # Their cores intersect lower down, but the rival head is well separated.
    peer['keypoints'][11:13] = [[153., 180.], [173., 180.]]
    mask = np.zeros((256, 288), bool)
    mask[65:181, 100:150] = True
    set_mask(peer, mask)
    return [face, other_face], own, peer


def collected_quality(tmp_path, cue_number, faces, people):
    path = tmp_path / 'recognition.yml'
    path.write_text('version: 2\nbody: {collection: {max_head_landmark_error: 0.25}}\n')
    config = load(path)
    matches = associate(faces, people, head_error=.25)
    assert matches == [1, 0]
    records = []
    measurements = [(dict(detected_people=2, view_shot=0, **overlap(p, people)), None) for p in people]
    collect(SimpleNamespace(collect_items=lambda db, image, batch: records.extend(batch)), None,
            SimpleNamespace(person_geometry=lambda *args: None), config, str(uuid.uuid4()),
            cue_number, float(cue_number), None, [dict(id=i, rejected=None) for i in ('face', 'peer-face')], faces,
            captured=(people, matches, measurements))
    return records[1][0][1]['quality'], records[0][0][0]


def test_cue_49_confirms_at_collection_and_rebuild_without_adjacent_anchors(tmp_path):
    faces, own, peer = cue()
    quality, peer_id = collected_quality(tmp_path, 49, faces, [peer, own])
    assert quality['box_overlap'] == pytest.approx(.59722222)
    proof = quality['contact_face_evidence']
    assert proof['full_body_reason'] == 'own_mask_unavailable'
    assert proof['head_error'] == pytest.approx(.0372319)
    assert proof['peers'][0]['observation'] == peer_id
    assert proof['peers'][0]['face_pixels'] == proof['peers'][0]['pose_pixels'] == 0
    candidate = row(cue=49, local=False)
    candidate['quality'] = json.dumps(dict(quality=quality))
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    checks = {}
    assert not questionable_links([candidate], defaults(), None, evidence=checks)
    check = checks['contact']
    assert check['reason'] == 'same_frame_exclusive_head'
    assert check['temporal']['reason'] == 'no_clean_neighbour'
    assert 'head error 0.0372 (limit 0.2500)' in '\n'.join(describe(check))
    assert not clean_witness(candidate, dict(quality, overlap=0.))
    rival = body('rival', 50, 50, 'B')
    rival['geometry'] = candidate['geometry']
    assert questionable_links([candidate, rival], defaults(), SimpleNamespace(face_similarity=np.dot),
                              evidence=checks) == {'contact'}
    assert checks['contact']['reason'] == 'temporal_identity_conflict'


def partial_cue():
    face, own = sample(171)
    other_face, peer = sample(290)
    own['bounds'], peer['bounds'] = [0, 0, 228, 193], [154, 0, 382, 193]
    face.landmarks.extend(([161., 107.], [181., 107.]))
    own['keypoints'][0] = [171 + 40 * .05620180, 100.]
    own['keypoints'][3:5] = [[196., 85.], [152.5, 85.]]
    head = np.mean(own['keypoints'][:3], axis=0)
    own['keypoints'][6] = (head + 40 * np.array([.65319122, .81535497])).tolist()
    own['keypoints'][11:13] = [[-1., -1.], [-1., -1.]]
    own['pose_refinement'] = dict(joint_ownership_withheld=[5])
    return [face, other_face], own, peer


def test_cue_130_links_one_owned_shoulder_without_hips_masks_or_neighbours(tmp_path):
    faces, own, peer = partial_cue()
    quality, peer_id = collected_quality(tmp_path, 130, faces, [peer, own])
    assert quality['box_overlap'] == pytest.approx(.3245614)
    proof = quality['contact_face_evidence']
    assert proof['confirmed'] and proof['reason'] == 'same_frame_exclusive_head'
    assert proof['full_body_reason'] == 'insufficient_torso_points'
    upper = proof['upper_body']
    assert upper['head_error'] == pytest.approx(.0562018)
    assert upper['head_points'] == [0, 1, 2] and upper['shoulder_points'] == [6]
    assert dict(point=5, reason='point_ownership_conflict') in upper['excluded_points']
    assert upper['head_projection'] == pytest.approx(.815355)
    assert upper['neck_distance'] == pytest.approx(1.0447308)
    assert not upper['mask_available']
    other, = upper['peers']
    assert other['observation'] == peer_id and other['reason'] == 'peer_mask_unavailable'
    assert not other['local_box_separated'] and not other['competing_head']
    candidate = row(cue=130, local=False)
    candidate['quality'] = json.dumps(dict(quality=quality))
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    checks = {}
    assert not questionable_links([candidate], defaults(), None, evidence=checks)
    check = checks['contact']
    assert check['reason'] == 'same_frame_exclusive_head'
    assert check['temporal']['reason'] == 'insufficient_torso_points' and not check['temporal']['neighbours']
    assert not clean_witness(candidate, dict(quality, overlap=0.))
    assert 'Hips and masks are optional' in '\n'.join(describe(check))


@pytest.mark.parametrize('change', ['overlapping_face', 'maskless_peer', 'within_yaml', 'borrowed_eye',
                                    'excluded_hips', 'disabled_masks', 'no_mouth', 'two_points_no_mouth'])
def test_local_match_does_not_depend_on_unrelated_or_missing_evidence(change):
    faces, own, peer = partial_cue()
    people = [own, peer]
    if change == 'overlapping_face':
        # The second box clips this face. Its measured features still belong to the other pose.
        faces[1].box = (185., 70., 125., 45.)
    elif change == 'maskless_peer':
        people.append(dict(bounds=peer['bounds'], keypoints=[]))
    elif change == 'within_yaml':
        own['keypoints'][0] = [171 + .19 * 40, 100.]
    elif change == 'borrowed_eye':
        own['pose_refinement']['face_prompt'] = [1, own['keypoints'][1]]
    elif change == 'excluded_hips':
        own['keypoints'][11:13] = [[161., 60.], [181., 60.]]
        own['pose_refinement']['joint_ownership_withheld'].extend((11, 12))
    elif change == 'disabled_masks':
        for person in people:
            person['mask_usage'] = dict(contact_confirmation=False)
    else:
        faces[0].landmarks = faces[0].landmarks[:3]
        if change == 'two_points_no_mouth':
            own['keypoints'][1] = [-1., -1.]
    proof = measure(faces[0], own, people, face_id='face', faces=faces, head_error=.25)
    assert proof['confirmed'] and proof['reason'] == 'same_frame_exclusive_head'
    if change == 'borrowed_eye':
        assert proof['head_points'] == [0, 2]


@pytest.mark.parametrize('change,reason', [
    ('rival_pose', 'competing_pose_head'), ('rival_face', 'competing_face_claim'),
    ('one_original_point', 'insufficient_head_points'), ('coincident_eyes', 'need_two_distinct_head_points'),
    ('missing_face_list', 'cue_faces_unavailable'), ('stolen_shoulder', 'head_shoulder_mismatch'),
])
def test_local_match_reports_the_measured_blocker(change, reason):
    faces, own, peer = partial_cue()
    if change == 'rival_pose':
        peer['keypoints'][:3] = deepcopy(own['keypoints'][:3])
        assert associate([faces[0]], [own, peer], head_error=.25) == [None]
    elif change == 'rival_face':
        faces.append(deepcopy(faces[0]))
    elif change == 'one_original_point':
        own['pose_refinement']['joint_ownership_withheld'].extend((0, 1))
    elif change == 'coincident_eyes':
        own['keypoints'][1] = own['keypoints'][2]
        faces[0].landmarks[1] = faces[0].landmarks[0]
    elif change == 'stolen_shoulder':
        own['keypoints'][6] = [220., 180.]
    proof = measure(faces[0], own, [own, peer], face_id='face',
                    faces=[] if change == 'missing_face_list' else faces, head_error=.25)
    assert not proof['confirmed'] and proof['reason'] == reason
    if change == 'rival_pose':
        other, = proof['upper_body']['peers']
        assert other['competing_head'] and other['head_error'] == pytest.approx(.0562018)
        candidate = row(cue=130, local=False)
        # A previous clean cue cannot give a second pose the same measured head.
        quality = json.loads(candidate['quality'])
        quality['quality']['contact_face_evidence'] = proof
        candidate['quality'] = json.dumps(quality)
        checks = {}
        assert questionable_links([candidate, body('own', 129, 50, 'A')], defaults(),
                                  SimpleNamespace(face_similarity=np.dot), evidence=checks) == {'contact'}
        assert checks['contact']['reason'] == reason and checks['contact']['temporal']['reason'] == 'confirmed'


@pytest.mark.parametrize('rival_error, confirmed', [(.15, False), (.19, True)])
def test_comparable_maskless_pose_requires_a_measured_error_advantage(rival_error, confirmed):
    faces, own, peer = partial_cue()
    peer['keypoints'][:3] = [[x + rival_error * 40, y] for x, y in reversed(faces[0].landmarks[:3])]
    proof = measure(faces[0], own, [peer, own], face_id='face', faces=faces, head_error=.25)
    other, = proof['upper_body']['peers']
    assert other['head_error'] == pytest.approx(rival_error)
    assert proof['confirmed'] is confirmed and other['competing_head'] is not confirmed


@pytest.mark.parametrize('veto', ['peer_face_pixel', 'peer_shoulder_pixel', 'own_mask_conflict',
                                  'unsupported_own_mask', 'strict_yaml'])
def test_exclusive_head_preserves_existing_vetoes(veto):
    faces, own, peer = cue()
    limit = .03 if veto == 'strict_yaml' else .25
    if veto.startswith('peer_'):
        mask = np.zeros((256, 288), bool)
        x, y = (145, 75) if veto == 'peer_face_pixel' else (168, 120)
        mask[y, x-peer['bounds'][0]] = True
        set_mask(peer, mask)
    elif veto == 'own_mask_conflict':
        own['pose_refinement'] = dict(mask_conflict=True)
    elif veto == 'unsupported_own_mask':
        mask = np.zeros((256, 288), bool)
        mask[220, 148] = True
        set_mask(own, mask)
    proof = measure(faces[0], own, [own, peer], face_id='face', faces=faces, head_error=limit)
    assert not proof['confirmed']
    assert 'exclusive_head' not in proof['upper_body']


@pytest.mark.parametrize('version', ['same-cue-head-torso-v10-shoulder-hip-mask', 'same-cue-head-torso-v11-exclusive-head'])
def test_previous_proof_keeps_its_recorded_decision(version):
    old = dict(version=version, face='face',
               confirmed=False, reason='own_mask_unavailable')
    assert retained({'face': 'face'}, {'contact_face_evidence': old}) == old
