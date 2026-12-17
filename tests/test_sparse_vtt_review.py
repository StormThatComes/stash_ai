import json

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.sparse_vtt_review import review, export, neighbour_status
from tests.test_contact_body_claims import body


def anchor():
    return dict(status='accepted', person='p', role='anchor', reason='measured_face_association')


@pytest.mark.parametrize('case,reason', [
    ('supported', 'auxiliary_candidate'), ('repeat', 'dependent_samples'), ('dense', 'dense'),
    ('cut', 'different_shot'), ('shot', 'different_shot'), ('score', 'insufficient_scores'),
    ('missing', 'missing_neighbour')])
def test_sparse_endpoints_never_change_membership(case, reason):
    rows = [body(i, j, 20, 'p' if i in 'ad' else None) for j, i in enumerate('abcd')]
    for row in rows:
        row['seconds'] *= 1 if case == 'dense' else 9
    if case in ('repeat', 'shot'):
        q = json.loads(rows[-1]['quality'])
        q['quality'].update(dict(pixel_digest='a') if case == 'repeat' else dict(view_shot=1))
        rows[-1]['quality'] = json.dumps(q)
    if case == 'score':
        rows[-1]['_vector'] *= -1
    if case == 'missing':
        rows.pop()
    d = dict(a=anchor(), d=anchor())
    for i in 'bc':
        d[i] = dict(status='withheld', person=None, reason='body_owner_unconfirmed',
                    previous_attempts=[dict(status='accepted', person='p', role='auxiliary',
                        reason='frozen_face_body_bank', score=.10)])
    review(rows, d, {}, {}, defaults(), {2} if case == 'cut' else set())
    assert d['b']['sparse_review']['reason'] == reason
    assert d['b']['person'] is None and d['c']['status'] == 'withheld'
    assert export(d['b']['sparse_review'])['diagnostic_only']


@pytest.mark.parametrize('case,expected', [('clean','auxiliary_candidate'), ('occupied','disputed'),
    ('contested','disputed'), ('single','insufficient_anchors'), ('rival','competing_anchor')])
def test_contact_requires_independent_clean_anchors(case, expected):
    rows = [body(i, j, 20, 'p') for j, i in enumerate('abc')]
    d = dict(a=anchor(), c=anchor(), b=dict(reason='unconfirmed_contact_face', person=None))
    check = dict(attachment_review=dict(calibration=dict(blockers=['independent_neighbour'])))
    if case == 'occupied':
        d['x'] = anchor()
        rows.append(body('x', 1, 25, 'p'))
    if case == 'contested':
        check['competing_body'] = 'another'
    if case == 'single':
        rows.pop()
    if case == 'rival':
        rows.append(body('x', 3, 25, 'other'))
        d['x'] = dict(anchor(), person='other')
    review(rows, d, {'b': check}, {'p': 'p'}, defaults(), set())
    assert d['b']['sparse_review']['reason'] == expected
    assert d['b']['person'] is None


def test_neighbour_failures_are_distinct():
    assert neighbour_status(dict(candidates=1, rejected={'different_shot':1})) == 'different_shot'
    assert neighbour_status(dict(candidates=1, gap_seconds=8)) == 'long_gap'
    assert neighbour_status(dict(candidates=0)) == 'missing_neighbour'


@pytest.mark.parametrize('cuts,continuity', [(set(), 'same_shot'), ({1}, 'different_shot')])
def test_contact_replay_keeps_cuts_and_disputes_as_vetoes(cuts, continuity):
    from benchmarks.replay_sparse_contacts import replay
    rows = [body(i, j, 20, 'p') for j, i in enumerate('abc')]
    d = dict(a=anchor(), c=anchor(), b=dict(reason='unconfirmed_contact_face', person=None))
    check = dict(attachment_review=dict(calibration=dict(blockers=['independent_neighbour'])))
    review(rows, d, {'b': check}, {'p': 'p'}, defaults(), cuts)
    result = export(d['b']['sparse_review'])
    assert result['continuity'] == continuity
    assert result['required_margin'] == defaults()['ambiguity_margin']
    items = [dict(id='face', kind='face', scene='s', cue=1, member='p'),
             dict(id='b', kind='body', scene='s', cue=1, face='face',
                  decision=dict(reason='unconfirmed_contact_face', sparse_review=result))]
    items.extend(dict(id=oid, kind='body', member='p', scene='s', cue=cue, decision=anchor())
                 for oid, cue in zip(result['witnesses'], (0, 2)))
    def trial():
        return replay(items, {}, set())['cases'][0]
    assert trial()['outcome'] == ('blocked' if cuts else 'review_auxiliary')
    result['rival'] = 1.1
    assert 'competing_anchor' in trial()['blockers']
    result['reason'] = 'disputed'
    assert trial()['outcome'] == 'blocked'
    assert d['b']['person'] is None


def test_local_pair_survives_cut_but_retains_distant_competitors():
    rows = [body(i, j, 20, 'p') for j, i in enumerate('abcd')]
    decisions = dict(a=anchor(), b=anchor(), c=dict(reason='unconfirmed_contact_face', person=None), d=anchor())
    checks = dict(c=dict(attachment_review=dict(calibration=dict(blockers=['independent_neighbour']))))
    def run(cut):
        review(rows, decisions, checks, {'p':'p'}, defaults(), {cut})
        return decisions['c']['sparse_review']
    proof = run(1)
    assert proof['continuity'] == 'different_shot'
    assert proof['same_shot']['witnesses'] == ['b', 'd']
    assert export(proof)['same_shot']['continuity'] == 'same_shot'
    assert run(2)['same_shot']['missing_anchors'] == 1
    decisions['a'] = dict(anchor(), person='other')
    assert run(1)['same_shot']['reason'] == 'competing_anchor'
    assert decisions['c']['person'] is None


def test_replay_checks_rival_against_final_ownership_and_exclusions():
    from benchmarks.replay_sparse_contacts import replay
    local = dict(reason='insufficient_anchors', missing_anchors=1, rival=.3, rival_witness='x')
    proof = dict(route='contact', reason='auxiliary_candidate', rival=.3, rival_witness='x', same_shot=local)
    rows = [dict(id='f', scene='s', cue=2, kind='face', member='a'),
            dict(id='b', scene='s', cue=2, kind='body', face='f',
                 decision=dict(reason='unconfirmed_contact_face', sparse_review=proof)),
            dict(id='x', scene='s', cue=1, kind='body', member='c', decision=anchor())]
    case = replay(rows, {'a':1, 'c':1}, {'x'})['cases'][0]
    assert {'excluded_rival','same_group_rival'} <= set(case['blockers'])
    assert 'missing_second_anchor' in case['same_shot']['blockers']
    assert case['outcome'] == 'blocked'
