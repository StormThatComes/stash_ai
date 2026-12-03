"""Peer foreground is the veto for a locally supported crowded face/body link."""
from copy import deepcopy
import json
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from stash_ai.recognition.body_collection import collect
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.body_overlap import measure as overlap_evidence
from stash_ai.recognition.config import load
from stash_ai.recognition.contact_anchors import clean_witness, questionable_links
from stash_ai.recognition.contact_diagnostics import describe
from stash_ai.recognition.contact_face_evidence import measure, retained
from stash_ai.recognition.person_association import resolve
from tests.test_contact_body_claims import body
from tests.test_recognition_contact_confirmation import row, sample
from tests.test_recognition_contact_mask_path import paired_scene
from tests.test_recognition_contact_upper_body import get_mask, set_mask


@pytest.mark.parametrize('mask_case,peer_reason', [
    ('absent', 'peer_mask_unavailable'), ('invalid', 'peer_mask_unavailable'),
    ('lower_body', 'peer_mask_clear'),
    ('face', 'peer_mask_contact'), ('shoulder_band', 'peer_mask_contact'),
])
def test_cue_96_from_collection_to_contact_assignment(tmp_path, mask_case, peer_reason):
    face, own, _ = paired_scene()
    own['keypoints'][0] = [80. + 40. * .136327, 100.]
    peer = dict(bounds=[80, 0, 240, 238], keypoints=[[-1., -1.]] * 17)
    if mask_case != 'absent':
        # The silhouettes can overlap lower down with a completely clear head and shoulders.
        mask = np.zeros((238, 160), bool)
        mask[165:180, :16] = True
        if mask_case == 'face':
            mask[76, 96-80] = True  # Inside the face box, between landmarks.
        elif mask_case == 'shoulder_band':
            mask[124, 95-80] = True  # Outside the face, four pixels off the shoulder line.
        set_mask(peer, mask)
        if mask_case == 'invalid':
            peer['pose_refinement']['mask_valid'] = False

    people = [own, peer]
    settings = load(root=tmp_path)
    assignments = resolve([face], people, [[0, 1]], head_error=.25)
    assert assignments == [0]
    records = []
    measurements = [(dict(width=320, height=320, keypoints=5, detected_people=2,
                          **overlap_evidence(person, people)), None) for person in people]
    collect(SimpleNamespace(collect_items=lambda db, image, batch: records.extend(batch)), None,
            SimpleNamespace(person_geometry=lambda *args: None), settings, str(uuid.uuid4()), 96, 0.,
            None, [dict(id='face', rejected=None)], [face], captured=(people, assignments, measurements))
    quality = records[0][0][1]['quality']
    assert quality['box_overlap'] == pytest.approx(.3714, abs=.001)
    proof = quality['contact_face_evidence']
    upper = proof['upper_body']
    assert upper['head_error'] == pytest.approx(.136327)
    assert all(value == 'confirmed' for value in upper['checks'].values())
    assert upper['mask_probes']['inside'] == [True] * 5 and upper['shoulder_points'] == [5, 6]
    rival = upper['peers'][0]
    assert rival['observation'] == records[1][0][0] and rival['reason'] == peer_reason
    if rival['mask_available']:
        assert rival['face_pixels'] == int(mask_case == 'face')
        assert rival['pose_pixels'] == int(mask_case == 'shoulder_band')

    candidate = row(cue=96, local=False)
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    candidate['quality'] = json.dumps(dict(quality=quality))
    checks = {}
    blocked = questionable_links([candidate], defaults(), None, evidence=checks)
    expect_conflict = peer_reason == 'peer_mask_contact'
    assert blocked == ({'contact'} if expect_conflict else set())
    check = checks['contact']
    assert check['reason'] == ('peer_mask_contact' if expect_conflict else 'same_frame_upper_body')
    assert check['temporal']['reason'] == 'insufficient_torso_points'
    assert check['temporal']['neighbours'] == []
    details = '\n'.join(describe(check))
    assert ('No usable competing mask' if peer_reason == 'peer_mask_unavailable' else 'Competing foreground covers') in details


def test_corrupt_packed_mask_cannot_supply_a_contact_veto():
    face, own, peer = paired_scene()
    peer['pose_refinement']['overlap_mask'] = 'truncated'
    proof = measure(face, own, [own, peer], face_id='face')
    assert proof['confirmed'] and proof['upper_body']['peers'][0]['reason'] == 'peer_mask_unavailable'


@pytest.mark.parametrize('order', [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_one_mask_hit_among_multiple_peers_vetoes_even_with_separate_full_torso_cores(order):
    face, own = sample()
    _, masked = sample(220)
    mask = np.zeros((125, 195), bool)
    mask[76-65, 96-75] = True
    masked['bounds'] = [75, 65, 270, 190]
    set_mask(masked, mask)
    maskless = deepcopy(own)
    people = [own, masked, maskless]
    proof = measure(face, own, [people[i] for i in order], face_id='face')
    assert not proof['confirmed'] and proof['reason'] == 'peer_mask_contact'
    assert {peer['reason'] for peer in proof['peers']} == {'peer_mask_unavailable', 'peer_mask_contact'}


def test_peer_foreground_on_the_face_outside_the_own_crop_is_still_counted():
    face, own, peer = paired_scene()
    mask = get_mask(own)
    # The left two pixels of the face extend beyond both the owner's crop and its shoulder.
    face.box = (58., 70., 42., 45.)
    own['bounds'][0] = 60
    set_mask(own, mask[:,60:])
    foreign = get_mask(peer)
    foreign[72, 59] = True
    set_mask(peer, foreign)
    proof = measure(face, own, [own, peer], face_id='face')
    assert not proof['confirmed'] and proof['upper_body']['peers'][0]['face_pixels'] == 1


def test_temporal_support_cannot_override_a_measured_mask_conflict():
    face, own, peer = paired_scene()
    mask = get_mask(peer)
    mask[76, 96] = True
    set_mask(peer, mask)
    proof = measure(face, own, [own, peer], face_id='face')
    candidate = row(cue=1, local=False)
    q = json.loads(candidate['quality'])
    q['quality']['contact_face_evidence'] = proof
    candidate['quality'] = json.dumps(q)
    rows = [body('first', 0, 50, 'A'), candidate, body('last', 2, 50, 'A')]
    checks = {}
    blocked = questionable_links(rows, defaults(), SimpleNamespace(face_similarity=np.dot),
                                 graph=[(rows, [.99, .99])], evidence=checks)
    assert blocked == {'contact'}
    assert checks['contact']['reason'] == 'peer_mask_contact'
    assert checks['contact']['temporal']['reason'] == 'confirmed'


def test_local_mask_hit_triggers_verification_below_the_box_threshold_for_the_recorded_link():
    face, own, peer = paired_scene()
    mask = get_mask(peer)
    peer['bounds'] = [85, 65, 110, 125]
    small = mask[65:125,85:110].copy()
    small[76-65, 96-85] = True
    set_mask(peer, small)
    proof = measure(face, own, [own, peer], face_id='face')
    quality = dict(detected_people=2, contact_face_evidence=proof, **overlap_evidence(own, [own, peer]))
    assert max(quality['overlap'], quality['box_overlap']) < .25
    candidate = row(cue=96, local=False)
    candidate['quality'] = json.dumps(dict(quality=quality))
    checks = {}
    assert questionable_links([candidate], defaults(), None, evidence=checks) == {'contact'}
    assert checks['contact']['reason'] == 'peer_mask_contact'
    assert checks['contact']['crowding']['mask_contact']
    assert not clean_witness(candidate, quality)
    candidate['face'] = 'another-face'
    assert not questionable_links([candidate], defaults(), None)


def test_unmeasured_peer_is_neutral_for_assignment_and_cannot_supply_a_clean_witness():
    face, own, peer = paired_scene()
    peer.pop('pose_refinement')
    proof = measure(face, own, [own, peer], face_id='face')
    assert proof['confirmed']
    quality = dict(detected_people=2, overlap=0., box_overlap=.37, contact_face_evidence=proof)
    assert not clean_witness({'face': 'face'}, quality)
    legacy = dict(version='same-cue-head-torso-v6-local-peer-mask', face='face',
                  confirmed=False, reason='insufficient_torso_points')
    assert retained({'face': 'face'}, dict(contact_face_evidence=legacy)) == legacy
