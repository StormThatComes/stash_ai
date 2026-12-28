"""A second accepted head in a loose person box need not share its mask."""
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from stash_ai.recognition import body_collection, body_observations, person_association
from stash_ai.recognition.config import defaults
from stash_ai.recognition.models import checked_detection
from stash_ai.recognition.sapiensid_backend import associate
from tests.test_recognition_contact_upper_body import set_mask


def face(x):
    return checked_detection([x-20, 70, 40, 50, x-10, 86, x+10, 86, x, 98,
                              x-8, 109, x+8, 109, .99])


def scene():
    person = dict(bounds=[30, 40, 190, 210], score=.98,
                  keypoints=[[92, 98], [102, 86], [82, 86], [115, 93], [69, 93],
                             [130, 153], [54, 153]] + [[-1., -1.]]*10)
    mask = np.zeros((170, 160), bool)
    mask[20:90, 38:88] = True
    mask[90:, 15:115] = True
    return person, mask


def collect(person, faces, *, reverse=False, extra=()):
    people = [person, *extra]
    rows = [dict(id=str(i), rejected=None) for i in range(len(faces))]
    if reverse:
        rows, faces = rows[::-1], faces[::-1]
    matches = associate(faces, people)
    captured = []
    config = SimpleNamespace(data=defaults())
    config.data['sapiensid']['collection']['measure_kim_blur'] = False
    body_collection.collect(SimpleNamespace(collect_items=lambda db, im, items: captured.extend(items)),
                            None, SimpleNamespace(person_geometry=lambda *args: None), config,
                            str(uuid.uuid4()), 0, 0., None, rows, faces, expected='test',
                            captured=(people, matches, [({}, None) for _ in people]))
    records = [entry for entry, _ in captured if '_body_cue' not in entry[1]]
    body = next(entry[1] for entry in records if '_body' in entry[1])
    unavailable = {entry[0] for entry in records if '_body' not in entry[1]}
    return body['_body']['face'], body['quality'], unavailable


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('edge', [0, 1])
def test_one_measured_owner_keeps_its_link_and_the_neighbour_stays_unavailable(reverse, edge):
    person, mask = scene()
    mask[30:80, 105:105+edge] = True
    set_mask(person, mask)
    person['mask_usage'] = dict(contact_confirmation=True, body_admission=False)
    linked, quality, unavailable = collect(person, [face(92), face(155)], reverse=reverse)
    assert linked == '0' and unavailable == {'1'}
    proof = quality['mask_face_association']
    assert proof['neighbour'] == '1' and proof['neighbour_fraction'] == edge/40
    assert quality['query_only'] and quality['query_only_reason'] == 'unmasked_neighbour'
    assert quality['expected_people'] == 2


@pytest.mark.parametrize('block', ['both', 'one_landmark', 'gap', 'borrowed', 'missing_ear',
                                   'conflict', 'disabled', 'no_mask', 'third_head', 'peer_pose'])
def test_ambiguous_heads_keep_the_original_two_face_veto(block):
    person, mask = scene()
    faces, extra = [face(92), face(155)], []
    if block == 'both':
        mask[:] = True
    elif block == 'one_landmark':
        mask[86-40, 145-30] = True
    elif block == 'gap':
        mask[86, :] = False
    elif block == 'borrowed':
        person['pose_refinement'] = dict(face_prompt=[1, [102, 86]])
    elif block == 'missing_ear':
        person['keypoints'][4] = [-1., -1.]
    elif block == 'conflict':
        person['pose_refinement'] = dict(mask_conflict=True)
    elif block == 'disabled':
        person['mask_usage'] = dict(contact_confirmation=False)
    elif block == 'third_head':
        faces.append(face(53))
        mask[58, 23] = True
    elif block == 'peer_pose':
        extra.append(dict(bounds=[110, 75, 120, 135], keypoints=[[114., 93.]] + [[-1., -1.]]*16))
    if block != 'no_mask':
        set_mask(person, mask)
    linked, quality, unavailable = collect(person, faces, extra=extra)
    assert linked is None and {'0', '1'} <= unavailable
    assert quality['query_only_reason'] == 'unresolved_partner'
    assert 'mask_face_association' not in quality


def test_pre_mask_associations_remain_frozen_competitors():
    cfg = SimpleNamespace(data=defaults())
    with person_association.previous_version('contact-head-ownership-v20'):
        old = body_observations.contract(cfg)
        assert person_association.policy()['max_head_distance'] == .20
    current, *prior = body_observations.compatible_contracts(cfg)
    assert current != old and old in prior
