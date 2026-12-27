import json

import pytest

from stash_ai.recognition.assignment_explanation import references
from tests.test_foreground_identity import sample, trial, change


def items(limit=2):
    rows = [sample(i, score=.5) for i in range(limit)]
    for i in range(1, limit):
        peer, d = sample(i, name=f'p{i}', person=None)
        d.update(status='withheld', reason='body_anchor_keypoint_rules')
        peer['scores'] = {'r0': .65}
        box = [430, 80, 590, 460]
        pose = json.loads(peer['geometry'])
        pose['bounds'] = pose['pose_refinement']['bounds'] = box
        peer['geometry'] = json.dumps(pose)
        rows.append((peer, d))
    return rows


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('size', [2, 3])
def test_every_partner_has_a_stronger_visible_alternative(size, reverse):
    rows = items(size)
    result = trial(rows[::-1] if reverse else rows)
    d = result['r0']
    assert d['reason'] == 'pending_body_competition'
    assert d['status'] == 'withheld' and d['person'] is None
    assert d['previous_attempts'][-1]['reason'] == 'contact_birth_pending'
    assert d['mask_competition']['margin'] == pytest.approx(.15)
    assert {ref['observation'] for ref in references(d, 'body')} == set(result) - {'r0'}
    for i in range(1, size):
        assert result[f'r{i}']['person'] == 'p'
        assert result[f'p{i}']['person'] is None


@pytest.mark.parametrize('guard', ['tie', 'narrow', 'unclean', 'alias', 'duplicate_box',
                                   'protected', 'known', 'face', 'one_support', 'below', 'bad_source'])
def test_a_competing_view_never_grants_a_match_or_revokes_independent_support(guard):
    rows = items(3 if guard == 'one_support' else 2)
    query, d = rows[0]
    peer, _ = rows[-1]
    if guard in ('tie', 'narrow', 'one_support'):
        peer['scores'] = {'r0': .52 if guard == 'narrow' else .5}
    if guard == 'alias':
        change(peer, pixel_digest=query['id'])
    if guard == 'unclean':
        change(peer, contact_review={})
    if guard == 'bad_source':
        change(query, contact_review={})
    if guard == 'duplicate_box':
        peer['geometry'] = rows[1][0]['geometry']
    if guard == 'known':
        rows[1][1].update(status='accepted', reason='body_scene_core', role='anchor')
    if guard == 'face':
        rows[1][0]['face_anchor'] = True
    if guard == 'below':
        query['score'] = .18
        peer['scores'] = {'r0': .27}
    trial(rows, record={'protected_turn_owners': ['p'] if guard == 'protected' else []})
    assert d.get('person') == 'p'
    assert rows[-1][1]['person'] is None


@pytest.mark.parametrize('distinct', [True, False, None])
def test_overlapping_detections_require_separate_measured_torsos(distinct):
    rows = items()
    for (row, _), left, x in zip(rows[1:], [80, 275], [185, 494 if distinct else 190]):
        pose = json.loads(row['geometry'])
        pose['bounds'] = pose['pose_refinement']['bounds'] = [left, 80, left + 330, 460]
        if distinct is not None:
            pose['keypoints'] = [[x, 200] for _ in range(17)]
        row['geometry'] = json.dumps(pose)
    d = trial(rows)['r0']
    assert (d['status'] == 'withheld') == bool(distinct)


def test_inspect_explains_the_final_comparison_separately():
    from stash_ai.recognition.assignment_explanation import body
    d = trial(items())['r0']
    item, = body(d, linked_face=None, role=d['role'], status=d['status'], policy={},
                 current=True, merges=[], target=None)['decisions']
    assert item['reason'] == 'pending_body_competition'
    assert item['metrics']['mask_scores_1'] == .5
    assert item['metrics']['mask_rivals_1'] == .65
    assert item['previous_attempts'][-1]['person'] == 'p'
    assert 'different visible person' in item['summary']
