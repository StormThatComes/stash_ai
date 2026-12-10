"""One-shoulder recovery needs independent landmarks and a local continuous mask."""
from copy import deepcopy
import json

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition.contact_face_evidence import measure
from stash_ai.recognition.inspection_contact import contact_geometry
from stash_ai.recognition.inspection_overlays import render
from tests.test_recognition_contact_single_shoulder import single_shoulder
from tests.test_recognition_contact_upper_body import get_mask, set_mask


def partial_pose():
    face, own, _ = single_shoulder(shoulder=6, two_eyes=True)
    own['keypoints'][0] = [83., 100.]
    face.landmarks[2] = [80., 100.]
    mask = get_mask(own)
    mask[107, 90] = False  # One mouth corner lies just outside the mask.
    mask[109:119, :] = False
    mask[109:119, 82:85] = True
    set_mask(own, mask)
    peer = dict(bounds=[142, 65, 320, 320], keypoints=[[-1., -1.]] * 17)
    return face, own, peer


def test_separated_partial_pose_uses_connected_foreground_and_retains_failed_strict_probes():
    face, own, peer = partial_pose()
    proof = measure(face, own, [peer, own], face_id='face', faces=[face])
    upper = proof['upper_body']
    assert proof['confirmed'] and proof['reason'] == 'same_frame_single_shoulder_connected_mask'
    assert proof['full_body_reason'] == 'insufficient_torso_points'
    assert upper['head_error'] == pytest.approx(.075)
    assert upper['checks']['mask'] == 'mask_upper_body_gap'
    assert upper['face_landmark_mask_support'] == .8 and upper['mask']['corridor_support'] < .9
    assert upper['mask_probes']['inside'] == [True, True, True, True, False]
    assert upper['mask_probes']['longest_gap']
    assert json.loads(json.dumps(proof)) == proof


@pytest.mark.parametrize('change', [
    'cut', 'distant_detour', 'two_outside', 'far_landmark', 'disconnected_landmark',
    'missing_nose', 'borrowed_eye', 'large_error', 'low_configured_limit', 'near_peer',
    'rival_face', 'foreign_shoulder', 'mask_conflict', 'missing_mask',
])
def test_local_mask_recovery_preserves_conflicts_and_real_gaps(change):
    face, own, peer = partial_pose()
    faces, limit = [face], .25
    mask = get_mask(own)
    if change == 'cut':
        mask[115, :] = False
    elif change == 'distant_detour':
        mask[115, :] = False
        mask[108:121, 106] = True
        mask[108, 80:107] = mask[120, 80:107] = True
    elif change == 'two_outside':
        mask[107, 70] = False
    elif change == 'far_landmark':
        mask[103:111, 86:95] = False
    elif change == 'disconnected_landmark':
        mask[104:111, 87:94] = False
        mask[107, 90] = True
    elif change == 'missing_nose':
        own['keypoints'][0] = [-1., -1.]
    elif change == 'borrowed_eye':
        own['pose_refinement']['face_prompt'] = [1, own['keypoints'][1]]
    elif change == 'large_error':
        own['keypoints'][0][0] = 86.
    elif change == 'low_configured_limit':
        limit = .05
    elif change == 'near_peer':
        peer['bounds'] = [59, 65, 150, 200]
    elif change == 'rival_face':
        faces.append(deepcopy(face))
    elif change == 'foreign_shoulder':
        own['keypoints'][6] = [153., 120.]
    elif change == 'mask_conflict':
        own['pose_refinement']['mask_conflict'] = True
    set_mask(own, mask)
    if change == 'missing_mask':
        del own['pose_refinement']['overlap_mask']
    proof = measure(face, own, [own, peer], face_id='face', faces=faces, head_error=limit)
    assert proof['confirmed'] == (change in ('near_peer', 'missing_mask')), (change, proof)
    if change == 'missing_mask':
        assert proof['reason'] == 'same_frame_exclusive_head'


def test_crop_local_mask_and_inspection_layer_agree_on_outside_landmark_and_gap():
    face, own, peer = partial_pose()
    mask = get_mask(own)
    own['bounds'] = [41, 52, 200, 190]
    set_mask(own, mask[52:190, 41:200])
    proof = measure(face, own, [own, peer], face_id='face')
    assert proof['confirmed']
    face_row = [*face.box, *np.asarray(face.landmarks).ravel(), face.score]
    contact = contact_geometry(proof, 'face', face_row, own, body_id='body')
    geometry = dict(bounds=[40, 50, 140, 150], contact_landmarks=contact, shapes=[], notes=[])
    with Image.new('RGB', (200, 100)) as source:
        shown, caption = render(source, geometry, dict(contact_mask_probes=True))
        assert 'outside: mouth corner 2' in caption and shown.getpixel((100, 57)) == (255, 75, 58)
        colors = {color for _, color in shown.getcolors()}
        assert {(245, 50, 180), (255, 195, 50)} <= colors
        hidden, _ = render(source, geometry, dict(contact_mask_probes=False))
        assert hidden.tobytes() == source.tobytes()
        del proof['upper_body']['mask_probes']
        geometry['contact_landmarks'] = contact_geometry(proof, 'face', face_row, own, body_id='body')
        legacy, label = render(source, geometry, dict(contact_mask_probes=True))
        assert 'rerun recognition' in label and legacy.tobytes() == hidden.tobytes()


@pytest.mark.parametrize('paired', [False, True])
def test_collector_and_assignment_use_connected_path_without_temporal_support(tmp_path, paired):
    import uuid
    from types import SimpleNamespace
    from stash_ai.recognition.body_collection import collect
    from stash_ai.recognition.body_identity import defaults
    from stash_ai.recognition.config import load
    from stash_ai.recognition.contact_anchors import questionable_links
    from stash_ai.recognition.person_association import resolve
    from tests.test_recognition_contact_confirmation import row

    face, own, peer = paired_scene(bent=True) if paired else partial_pose()
    people = [own, peer]
    assignments = resolve([face], people, [[0, 1]])
    assert assignments == [0]
    records = []
    pipeline = SimpleNamespace(collect_items=lambda db, image, items: records.extend(items))
    measurements = [(dict(width=320, height=320, keypoints=4), None) for _ in people]
    collect(pipeline, None, SimpleNamespace(person_geometry=lambda *args: None), load(root=tmp_path),
            str(uuid.uuid4()), 128, 0., None, [dict(id='face', rejected=None)], [face],
            captured=(people, assignments, measurements))
    proof = records[0][0][1]['quality']['contact_face_evidence']
    candidate = row(cue=128, local=False)
    candidate['geometry'] = json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints']))
    quality = json.loads(candidate['quality'])
    quality['quality'].update(contact_face_evidence=proof, overlap=.627, box_overlap=.627)
    candidate['quality'] = json.dumps(quality)
    evidence = {}
    assert not questionable_links([candidate], defaults(), None, evidence=evidence)
    expected = 'same_frame_paired_shoulders_connected_mask' if paired else 'same_frame_single_shoulder_connected_mask'
    assert evidence['contact']['reason'] == expected
    assert evidence['contact']['temporal']['reason'] == 'insufficient_torso_points'


@pytest.mark.parametrize('paired', [False, True])
def test_inspect_scene_reads_probe_mask_for_body_and_linked_face(tmp_path, paired):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.retained_body_masks import compress_mask
    from tests.test_recognition_inspection_overlays import linked_fixture

    config, reader, face_id = linked_fixture(tmp_path)
    face, own, peer = paired_scene(bent=True) if paired else partial_pose()
    face_row = [*face.box, *np.asarray(face.landmarks).ravel(), face.score]
    proof = measure(face, own, [own, peer], face_id=face_id)
    with FaceDatabase(config.database) as state:
        db = state.connection
        db.execute("UPDATE observations SET geometry=?,quality=json_set(quality,'$.crop_bounds',json(?)) WHERE id=?",
                   (json.dumps(face_row), json.dumps(own['bounds']), face_id))
        db.execute("UPDATE body_observations SET geometry=?,quality=json_set(quality,"
                   "'$.quality.contact_face_evidence',json(?)) WHERE id='accepted-body'",
                   (json.dumps(dict(bounds=own['bounds'], keypoints=own['keypoints'])), json.dumps(proof)))
        db.execute("INSERT OR REPLACE INTO body_quality_masks VALUES ('accepted-body',?)",
                   (compress_mask(own['pose_refinement']['overlap_mask']),))
        db.commit()
    with Image.new('RGB', (320, 320)) as source:
        for kind, address in [('body', 'accepted-body'), ('face', face_id)]:
            geometry = reader.preview(kind, address)['geometry']
            shown, caption = render(source, geometry, dict(contact_mask_probes=True), database=config.database)
            assert 'Recorded quality mask' in caption
            if paired:
                probes = proof['upper_body']['mask_probes']
                assert probes['worst_segment'] in caption and probes['gap_segment'] in caption
                assert shown.getpixel((90,107)) == (70, 235, 235)
            else:
                assert 'outside: mouth corner 2' in caption and shown.getpixel((90,107)) == (255, 75, 58)
            assert shown.getpixel((82,150)) != source.getpixel((82,150))


def test_new_collection_contract_keeps_previous_association_versions_recognizable(tmp_path):
    from stash_ai.recognition.body_observations import compatible_contracts, contract
    from stash_ai.recognition.config import load
    from stash_ai.recognition.person_association import previous_version
    from stash_ai.recognition.person_signal import contract as person_contract

    config = load(root=tmp_path)
    current = person_contract(config)
    compatible = compatible_contracts(config)
    for version in ('contact-head-ownership-v16', 'contact-head-ownership-v15', 'contact-head-ownership-v14', 'contact-head-ownership-v13', 'contact-head-ownership-v12', 'contact-head-ownership-v11', 'contact-head-ownership-v10', 'contact-head-ownership-v9', 'contact-head-ownership-v8'):
        with previous_version(version):
            assert person_contract(config) != current
            assert contract(config) != compatible[0] and contract(config) in compatible[1:]


def paired_scene(*, hips=False, bent=False):
    from tests.test_recognition_contact_upper_body import masked_profile

    face, own = masked_profile(80, hips=hips, two_eyes=True)
    _, peer = masked_profile(220, hips=hips, two_eyes=True)
    own['keypoints'][0] = [84.5, 100.]
    peer['keypoints'][0] = [220., 100.]
    face.landmarks[2] = [80., 100.]
    face.landmarks.extend(([70., 107.], [90., 107.]))
    if bent:
        for x, person in ((80, own), (220, peer)):
            mask = get_mask(person)
            mask[109:119] = False
            mask[109:119, x+2:x+5] = True
            set_mask(person, mask)
    return face, own, peer


@pytest.mark.parametrize('case', ['incomplete_peer', 'bent_masks', 'cut_and_incomplete'])
def test_paired_contact_decides_from_local_evidence(case):
    face, own, peer = paired_scene(hips=case != 'bent_masks', bent=case != 'incomplete_peer')
    if case != 'bent_masks':
        peer['keypoints'][5] = [-1., -1.]
    if case == 'cut_and_incomplete':
        mask = get_mask(own)
        mask[115] = False
        set_mask(own, mask)
        peer['keypoints'][:5] = [[-1., -1.]] * 5
    proof = measure(face, own, [peer, own], face_id='face')
    assert json.loads(json.dumps(proof)) == proof
    if case == 'incomplete_peer':
        assert proof['confirmed'] and proof['reason'] == 'same_frame_head_torso'
        assert proof['own_mask_support'] == 1. and proof['peers'][0]['reason'] == 'peer_mask_clear'
        return
    upper = proof['upper_body']
    assert upper['peers'][0]['reason'] == 'peer_mask_clear'
    assert upper['connected_path']['scope'] == 'candidate_mask'
    if case == 'cut_and_incomplete':
        assert not proof['confirmed'] and proof['full_body_reason'] == 'disconnected_head_shoulder'
        assert upper['connected_path']['reason'] == 'disconnected_head_shoulder'
        return
    assert proof['confirmed'] and proof['reason'] == 'same_frame_paired_shoulders_connected_mask'
    assert upper['checks']['mask'] == 'mask_upper_body_gap'
    probes = upper['mask_probes']
    assert probes['worst_segment'] and probes['gap_segment'] and probes['hits'] < probes['samples']


@pytest.mark.parametrize('failure', ['missing_mask', 'mask_disabled', 'unsupported_peer', 'foreign_face',
    'foreign_shoulder', 'competing_point', 'unmeasured_shoulder', 'cut_neck', 'cut_shoulder',
    'nearby_detour_through_peer', 'third_body', 'foreign_face_claim'])
def test_paired_path_distinguishes_rival_foreground_from_missing_peer_evidence(failure):
    face, own, peer = paired_scene(bent=True)
    peer['keypoints'][5] = [-1., -1.]
    others, faces = [peer], [face]
    if failure == 'missing_mask':
        del peer['pose_refinement']['overlap_mask']
    elif failure == 'mask_disabled':
        peer['mask_usage'] = dict(contact_confirmation=False)
    elif failure == 'unsupported_peer':
        mask = get_mask(peer)
        mask[115] = False
        set_mask(peer, mask)
    elif failure in ('foreign_face', 'foreign_shoulder', 'nearby_detour_through_peer'):
        mask = get_mask(peer)
        if failure == 'foreign_face':
            mask[83, 87] = True
        elif failure == 'foreign_shoulder':
            mask[120, 100] = True
        else:
            mask[116, 82:85] = True
        set_mask(peer, mask)
    elif failure == 'competing_point':
        peer['keypoints'][0] = [80., 100.]
    elif failure == 'unmeasured_shoulder':
        own['pose_refinement']['temporal_prompts'] = [[5, own['keypoints'][5]]]
    elif failure in ('cut_neck', 'cut_shoulder'):
        mask = get_mask(own)
        if failure == 'cut_neck':
            mask[115] = False
        else:
            mask[118:123, 58:63] = False
        set_mask(own, mask)
    elif failure == 'third_body':
        others.append(dict(bounds=[42, 63, 180, 195], keypoints=[[-1., -1.]]*17))
    else:
        faces.append(deepcopy(face))
    proof = measure(face, own, [own, *others], face_id='face', faces=faces)
    assert proof['confirmed'] == (failure in ('missing_mask', 'mask_disabled', 'unsupported_peer',
                                              'competing_point', 'third_body'))
    if failure in ('foreign_face', 'foreign_shoulder', 'nearby_detour_through_peer'):
        assert proof['reason'] == 'peer_mask_contact'


@pytest.mark.parametrize('island', [False, True])
def test_one_eye_outside_edge_needs_direct_entry_to_its_original_pose_point(island):
    face, own, peer = partial_pose()
    face.box = (60., 70., 39.55, 45.)
    face.landmarks[1] = [93.18, 85.]
    mask = get_mask(own)
    mask[107, 90] = True
    mask[82:89, 91:98] = False
    if island:
        mask[85, 92] = True
    set_mask(own, mask)
    proof = measure(face, own, [own, peer], face_id='face')
    path = proof['upper_body']['connected_path']
    assert path['outside_landmark_index'] == 1
    assert path['landmark_distance_pixels'] == 3 and path['landmark_edge_pixels'] == pytest.approx(1.9775)
    assert path['pose_distance_pixels'] == pytest.approx(3.18)
    assert proof['confirmed'] == (not island)
    if not island:
        assert path['landmark_support'] == 'corresponding_pose_point'


def test_shoulderless_peer_with_clear_foreground_needs_no_measured_hips():
    face, own, peer = paired_scene(hips=True)
    peer['keypoints'][5:7] = [[-1., -1.], [-1., -1.]]
    assert measure(face, own, [own, peer], face_id='face')['confirmed']
    peer['keypoints'][11] = [-1., -1.]
    proof = measure(face, own, [own, peer], face_id='face')
    assert proof['confirmed'] and proof['peers'][0]['reason'] == 'peer_mask_clear'


def test_foreign_mask_exclusion_aligns_distinct_crop_origins_and_peer_order():
    face, own, peer = paired_scene(bent=True)
    peer['keypoints'][5] = [-1., -1.]
    for person, bounds in ((own, [40, 50, 270, 205]), (peer, [60, 65, 280, 212])):
        mask = get_mask(person)
        person['bounds'] = bounds
        l, t, r, b = bounds
        set_mask(person, mask[t:b, l:r])
    for people in ([own, peer], [peer, own]):
        assert measure(face, own, people, face_id='face')['reason'] == 'same_frame_paired_shoulders_connected_mask'
    # The foreign mask occupies only the narrow remaining bridge on this row.
    original = np.zeros((147, 220), dtype=bool)
    original[:, 132:189] = True
    original[116-65, 82-60:85-60] = True
    set_mask(peer, original)
    assert not measure(face, own, [own, peer], face_id='face')['confirmed']
