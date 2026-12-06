"""Both shoulders can corroborate a tilted head beside the measured torso axis."""
from copy import deepcopy
import json
from types import SimpleNamespace
import uuid

import numpy as np
from PIL import Image, ImageDraw
import pytest

from stash_ai.recognition.body_collection import collect
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.body_overlap import measure as overlap
from stash_ai.recognition.config import load
from stash_ai.recognition.contact_anchors import questionable_links
from stash_ai.recognition.contact_diagnostics import describe
from stash_ai.recognition.contact_face_evidence import measure, retained
from tests.test_contact_body_claims import body
from tests.test_recognition_contact_confirmation import row
from tests.test_recognition_contact_upper_body import get_mask, set_mask


def tilted_pose(only_hip=None):
    # Synthetic silhouette. Set the torso length and angle independently of the face.
    points = [[-1., -1.] for _ in range(17)]
    points[:5] = [[157., 84.], [153., 73.], [140., 83.], [166., 76.], [126., 89.]]
    if only_hip is None:  # Two-hip measurement in cue 159.
        torso_axis = np.array([.485052, -.182385])
        lateral_limit, nose_error = .426285, .06051
        across = np.array([.739007, -.533965])
        peer_bounds = [84, 0, 276, 240]
    else:  # One-hip measurement in cue 158.
        torso_axis = np.array([.505410, -.173612])
        lateral_limit, nose_error = .492242, .06520
        across = np.array([.750779, -.315119])
        peer_bounds = [60, 0, 290, 286]
    face = SimpleNamespace(box=(125., 55., 49., 61.), score=.99,
                           landmarks=[[140., 83.], [153., 73.], [157.+49.*nose_error, 84.],
                                      [145., 103.], [162., 99.]])
    shoulder = np.array([150., 150.6])
    length = 70.6 / np.linalg.norm(torso_axis)
    hip = shoulder - length * torso_axis / np.linalg.norm(torso_axis)
    half_span = length * lateral_limit / .75 / 2
    half = half_span * across / np.linalg.norm(across)
    points[5:7] = [(shoulder - half).tolist(), (shoulder + half).tolist()]
    if only_hip is None:
        points[11:13] = [(hip - [10, 0]).tolist(), (hip + [10, 0]).tolist()]
    else:
        points[only_hip] = hip.tolist()
    own = dict(bounds=[0, 0, 320, 320], keypoints=points)
    canvas = Image.new('1', (320, 320))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse((120, 55, 180, 119), fill=1)
    draw.line([(150, 79), tuple(shoulder)], fill=1, width=26)
    draw.polygon([tuple(points[i]) for i in (5, 6, 12, 11) if points[i][0] >= 0], fill=1)
    draw.line([tuple(points[5]), tuple(points[6])], fill=1, width=15)
    for x, y in points[5:7]:
        draw.ellipse((x-8, y-8, x+8, y+8), fill=1)
    set_mask(own, np.asarray(canvas, bool))
    peer = dict(bounds=peer_bounds, keypoints=[[-1., -1.]] * 17)
    return face, own, peer


@pytest.mark.parametrize('only_hip', [None, 11, 12])
def test_tilted_pose_confirms_without_a_same_shot_witness(tmp_path, only_hip):
    face, own, peer = tilted_pose(only_hip)
    cue = 159 if only_hip is None else 158
    people = [own, peer]
    records = []
    measurements = [(dict(detected_people=2, view_shot=0, **overlap(p, people)), None) for p in people]
    collect(SimpleNamespace(collect_items=lambda db, image, batch: records.extend(batch)), None,
            SimpleNamespace(person_geometry=lambda *args: None), load(root=tmp_path), str(uuid.uuid4()),
            cue, float(cue), None, [dict(id='face', rejected=None)], [face], captured=(people, [0], measurements))
    quality = records[0][0][1]['quality']
    proof = quality['contact_face_evidence']
    hips = [11, 12] if only_hip is None else [only_hip]
    assert proof['torso_points'] == [5, 6, *hips]
    assert quality['box_overlap'] == pytest.approx(.45 if cue == 159 else .64184, abs=.001)
    assert proof['head_lateral'] == pytest.approx(.485052 if cue == 159 else .505410, abs=1e-5)
    assert proof['head_lateral_limit'] == pytest.approx(.426285 if cue == 159 else .492242, abs=1e-5)
    assert proof['head_projection'] == pytest.approx(.182385 if cue == 159 else .173612, abs=1e-5)
    assert proof['full_body_reason'] == 'head_torso_mismatch'
    upper = proof['upper_body']
    assert upper['head_error'] == pytest.approx(.06051 if cue == 159 else .06520, abs=1e-5)
    assert upper['peers'][0]['reason'] == 'peer_mask_unavailable'
    assert upper['mask']['corridor_support'] == 1.
    candidate = row(cue=cue, local=False)
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    candidate['quality'] = json.dumps(dict(quality=quality))
    checks = {}
    neighbours = [body('next', 160, 50, 'A', view_shot=1)] if cue == 159 else []
    blocked = questionable_links([candidate, *neighbours], defaults(), None, evidence=checks)
    check = checks['contact']
    if cue == 159:
        assert check['temporal']['reason'] == 'no_eligible_witness'
        assert check['temporal']['neighbours'][1]['rejected'] == {'different_shot': 1}
    else:
        assert check['temporal']['reason'] == 'no_clean_neighbour'
        assert [n['candidates'] for n in check['temporal']['neighbours']] == [0, 0]
    assert not blocked and proof['confirmed']
    assert check['reason'] == 'same_frame_face_base_torso'
    assert upper['face_base_torso']['hip_points'] == hips
    assert upper['face_base_torso']['head_lateral'] < proof['head_lateral_limit']
    assert 'all five landmarks required' in '\n'.join(describe(check))

    rival = body('rival', cue-1, 50, 'B')
    rival['geometry'] = candidate['geometry']
    assert questionable_links([candidate, rival], defaults(), SimpleNamespace(face_similarity=np.dot),
                              evidence=checks) == {'contact'}
    assert checks['contact']['reason'] == 'temporal_identity_conflict'


@pytest.mark.parametrize('version', ['same-cue-head-torso-v7-peer-foreground', 'same-cue-head-torso-v8-face-base'])
def test_previous_proof_retains_its_original_decision(version):
    old = dict(version=version, confirmed=False,
               reason='head_torso_mismatch', face='face')
    assert retained({'face': 'face'}, {'contact_face_evidence': old}) == old


@pytest.mark.parametrize('change', ['mouth_outside_torso', 'reversed_projection', 'bad_head',
                                    'borrowed_nose', 'mask_gap', 'missing_own_mask',
                                    'missing_landmark', 'mouth_outside_mask', 'disconnected_mouth',
                                    'peer_face_pixel', 'competing_face'])
@pytest.mark.parametrize('only_hip', [None, 11])
def test_tilted_pose_still_requires_an_uncontested_local_connection(change, only_hip):
    face, own, peer = tilted_pose(only_hip)
    faces = [face]
    if change == 'mouth_outside_torso':
        face.landmarks[3:] = [[146., 79.], [161., 76.]]
    elif change == 'reversed_projection':
        own['keypoints'][11] = [150., 92.]
        if only_hip is None:
            own['keypoints'][12] = [165., 89.]
    elif change == 'bad_head':
        face.landmarks[2][0] = 166.5  # Within the configured .25 but outside the connected-path limit.
    elif change == 'borrowed_nose':
        own['pose_refinement']['temporal_prompts'] = [[0, own['keypoints'][0]]]
    elif change == 'mask_gap':
        mask = get_mask(own)
        mask[128:136] = False
        set_mask(own, mask)
    elif change in ('mouth_outside_mask', 'disconnected_mouth'):
        mask = get_mask(own)
        x, y = map(int, face.landmarks[3])
        mask[y-1:y+2, x-1:x+2] = False
        mask[y, x] = change == 'disconnected_mouth'
        set_mask(own, mask)
    elif change == 'missing_own_mask':
        own.pop('pose_refinement')
    elif change == 'missing_landmark':
        face.landmarks.pop()
    elif change == 'peer_face_pixel':
        left, top, right, bottom = peer['bounds']
        mask = np.zeros((bottom-top, right-left), bool)
        mask[65-top, 130-left] = True
        set_mask(peer, mask)
    else:
        faces.append(deepcopy(face))
    proof = measure(face, own, [own, peer], face_id='face', faces=faces, head_error=.25)
    assert not proof['confirmed']
    if change == 'peer_face_pixel':
        assert proof['reason'] == 'peer_mask_contact'


@pytest.mark.parametrize('excluded_by', ['temporal_prompt', 'ownership_conflict'])
def test_fallback_uses_the_same_independent_hips_as_the_failed_torso_check(excluded_by):
    face, own, peer = tilted_pose(only_hip=11)
    if excluded_by == 'temporal_prompt':
        # The full-body check also ignores this off-axis borrowed coordinate.
        own['keypoints'][12] = [299., 75.]
        own['pose_refinement']['temporal_prompts'] = [[12, own['keypoints'][12]]]
    else:
        x, y = own['keypoints'][11]
        own['keypoints'][12] = [x+4, y+5]
        own['pose_refinement']['joint_ownership_withheld'] = [12]
    proof = measure(face, own, [own, peer], face_id='face')
    base = proof['upper_body']['face_base_torso']
    assert base['hip_points'] == [11] and base['connected']
    assert proof['confirmed'] == (excluded_by == 'temporal_prompt')
    assert proof['reason'] == ('same_frame_face_base_torso' if proof['confirmed'] else 'head_torso_mismatch')
