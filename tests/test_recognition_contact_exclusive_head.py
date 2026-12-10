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
from stash_ai.recognition.person_association import resolve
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


def test_cue_49_confirms_at_collection_and_rebuild_without_adjacent_anchors(tmp_path):
    faces, own, peer = cue()
    people = [peer, own]
    matches = resolve(faces, people, [[0, 1], [0, 1]], head_error=.25)
    assert matches == [1, 0]
    records = []
    measurements = [(dict(detected_people=2, view_shot=0, **overlap(p, people)), None) for p in people]
    collect(SimpleNamespace(collect_items=lambda db, image, batch: records.extend(batch)), None,
            SimpleNamespace(person_geometry=lambda *args: None), load(root=tmp_path), str(uuid.uuid4()),
            49, 49., None, [dict(id=i, rejected=None) for i in ('face', 'peer-face')], faces,
            captured=(people, matches, measurements))
    quality = records[1][0][1]['quality']
    assert quality['box_overlap'] == pytest.approx(.59722222)
    proof = quality['contact_face_evidence']
    assert proof['full_body_reason'] == 'own_mask_unavailable'
    assert proof['head_error'] == pytest.approx(.0372319)
    assert proof['peers'][0]['observation'] == records[0][0][0]
    assert proof['peers'][0]['face_pixels'] == proof['peers'][0]['pose_pixels'] == 0
    candidate = row(cue=49, local=False)
    candidate['quality'] = json.dumps(dict(quality=quality))
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    checks = {}
    assert not questionable_links([candidate], defaults(), None, evidence=checks)
    check = checks['contact']
    assert check['reason'] == 'same_frame_exclusive_head'
    assert check['temporal']['reason'] == 'no_clean_neighbour'
    assert 'head error 0.0372 (limit 0.1000)' in '\n'.join(describe(check))
    assert not clean_witness(candidate, dict(quality, overlap=0.))
    rival = body('rival', 50, 50, 'B')
    rival['geometry'] = candidate['geometry']
    assert questionable_links([candidate, rival], defaults(), SimpleNamespace(face_similarity=np.dot),
                              evidence=checks) == {'contact'}
    assert checks['contact']['reason'] == 'temporal_identity_conflict'


@pytest.mark.parametrize(('change', 'reason'), [
    ('overlapping_face', 'overlapping_face_box'), ('rival_pose', 'competing_pose_head'),
    ('maskless_peer', 'peer_mask_unavailable'), ('loose_match', 'head_landmark_mismatch'),
    ('borrowed_eye', 'need_three_distinct_head_points'), ('coincident_eyes', 'need_three_distinct_head_points'),
    ('missing_face_list', 'cue_faces_unavailable'),
])
def test_exclusive_head_reports_ambiguous_or_incomplete_evidence(change, reason):
    faces, own, peer = cue()
    people = [own, peer]
    if change == 'overlapping_face':
        # A second box clips this face even though its landmarks do not claim this pose.
        faces[1].box = (167., 70., 95., 45.)
    elif change == 'rival_pose':
        peer['keypoints'][:3] = deepcopy(own['keypoints'][:3])
    elif change == 'maskless_peer':
        people.append(dict(bounds=peer['bounds'], keypoints=[]))
    elif change == 'loose_match':
        own['keypoints'][0][0] = 148 + .101 * faces[0].box[2]
    elif change == 'borrowed_eye':
        own['pose_refinement'] = dict(face_prompt=[1, own['keypoints'][1]])
    elif change == 'coincident_eyes':
        own['keypoints'][1] = own['keypoints'][2]
        faces[0].landmarks[1] = faces[0].landmarks[0]
    proof = measure(faces[0], own, people, face_id='face',
                    faces=[] if change == 'missing_face_list' else faces, head_error=.25)
    assert not proof['confirmed']
    assert proof['upper_body']['exclusive_head']['reason'] == reason


@pytest.mark.parametrize('veto', ['peer_face_pixel', 'peer_shoulder_pixel', 'own_mask_conflict',
                                  'unusable_torso', 'unsupported_own_mask', 'disabled', 'strict_yaml'])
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
    elif veto == 'unusable_torso':
        own['pose_refinement'] = dict(joint_ownership_withheld=[11, 12])
    elif veto == 'unsupported_own_mask':
        mask = np.zeros((256, 288), bool)
        mask[220, 148] = True
        set_mask(own, mask)
    elif veto == 'disabled':
        own['mask_usage'] = dict(contact_confirmation=False)
    proof = measure(faces[0], own, [own, peer], face_id='face', faces=faces, head_error=limit)
    assert not proof['confirmed']
    assert 'exclusive_head' not in proof['upper_body']


def test_previous_proof_keeps_its_recorded_decision():
    old = dict(version='same-cue-head-torso-v10-shoulder-hip-mask', face='face',
               confirmed=False, reason='own_mask_unavailable')
    assert retained({'face': 'face'}, {'contact_face_evidence': old}) == old
