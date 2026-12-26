import json
from types import SimpleNamespace

import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.foreground_profile import profile, support
from tests.test_foreground_identity import sample, change


def query():
    row, d = sample(1, name='profile')
    row.update(status='withheld', proof={'reason': 'body_anchor_keypoint_rules'}, face='f',
               linked_geometry='[15,20,250,300]', _face_vector=2, face_quality='{}')
    pose = json.loads(row['geometry'])
    pose['pose_refinement'].update(mask_score=.8)
    row['geometry'] = json.dumps(pose)
    return row


@pytest.mark.parametrize('bad', [None, 'eye', 'nose', 'far', 'relative', 'unmeasured', 'foreign', 'conflict',
                                 'nose_path', 'empty', 'nonprofile', 'approved', 'other_face'])
def test_profile_support_is_one_peripheral_landmark_only(bad):
    row = query()
    index = 0 if bad == 'nose' else 1 if bad == 'eye' else 3
    path = dict(outside_landmark_index=index, scope='candidate_mask', reason='landmark_far_from_mask_edge',
                landmark_distance_pixels=7. if bad == 'far' else 5.)
    probes = dict(hits=12 if bad != 'nose_path' else 5, samples=12, inside=[i != index for i in range(5)])
    upper = dict(mask=dict(confirmed=True), connected_path=path, mask_probes=probes,
                 checks=dict(head='confirmed', shoulders='confirmed', mask='confirmed', faces='confirmed'))
    if bad == 'relative':
        row['linked_geometry'] = '[0,0,100,100]'
    if bad == 'foreign':
        upper['peers'] = [dict(competing_head=True)]
    if bad == 'conflict':
        upper['competing_face'] = True
    if bad == 'empty':
        probes.update(hits=0, samples=0)
    if bad == 'approved':
        row['status'] = 'accepted'
    if bad == 'nonprofile':
        row['proof']['reason'] = 'body_copresence_conflict'
    if bad == 'unmeasured':
        change(row, contact_review={})
    change(row, contact_face_evidence=dict(version=VERSION, face='other' if bad == 'other_face' else 'f',
                                           head_error=.08, reason='face_landmarks_outside_mask', upper_body=upper))
    assert bool(profile(row)) == (bad is None)


@pytest.mark.parametrize('bad', [None, 'rival', 'owner', 'weak', 'time', 'repeated', 'query', 'veto', 'low_body', 'reset', 'positive', 'tied'])
def test_profile_needs_two_independent_agreeing_faces(bad):
    row = query()
    a, d = sample(0, person='p')
    a.update(d, face='a', _face_vector=1, face_quality='{}', proof=d)
    change(a, contact_face_evidence=dict(version=VERSION, face='a', confirmed=True))
    bank = {k: dict(id=k, person='p', _face_vector=v, scan='scene', seconds=t, quality='{}')
            for k, v, t in [('a', 1, 0), ('b', 3, 2)]}
    if bad == 'rival':
        bank['c'] = dict(bank['b'], id='c', person='other', _face_vector=4)
    if bad == 'owner':
        bank['b']['person'] = 'other'
    if bad == 'time':
        bank['b']['seconds'] = 30
    if bad == 'repeated':
        bank['b']['quality'] = bank['a']['quality'] = json.dumps({'evidence_pixel_sha256': 'c' * 64})
    if bad == 'query':
        change(a, query_only=True)
    values = {(1, 2): .28, (1, 3): .1 if bad == 'weak' else .45, (2, 3): .38, (2, 4): .4}
    scores = SimpleNamespace(compare_query=lambda *a: (.14 if bad == 'low_body' else .3,),
                             face_similarity=lambda x, y: values[tuple(sorted((x, y)))])
    guard = SimpleNamespace(floor=.3, allows=lambda *args: bad != 'veto')
    cfg = dict(recognition=dict(match_threshold=.25, ambiguity_margin=.02), clustering=dict(cohesion_threshold=.22))
    settings = dict(match_threshold=.36, cohesion_threshold=.31, scene_match_bonus=.09, min_appearance_distance=0)
    if bad in ('reset', 'positive', 'tied'):
        origin = 42. if bad == 'positive' else 0.
        row.update(cue=0, seconds=origin, scan='second')
        bank['a'].update(cue=0, seconds=origin)
        bank['b'].update(scan='second', cue=1, seconds=origin if bad == 'tied' else origin + 1.)
    plans = list(support(row, a, bank, settings, scores, guard, cfg))
    assert bool(plans) == (bad in (None, 'reset', 'positive'))
    if plans:
        assert plans[0]['face_witnesses'] == ['a', 'b']
