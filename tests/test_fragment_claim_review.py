import json
from types import SimpleNamespace

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.fragment_claim_review import recheck
from tests.test_contact_body_claims import body


def path(n):
    rows = [body(str(i), i, 50) for i in range(n)]
    d = {r['id']: dict(person='P', role='auxiliary', status='accepted', fragment_support=n,
                       reason='fragment_body_attachment', fragment='group', score=.99) for r in rows}
    bank = [body('a', 10, 50), body('b', 11, 50)]
    frozen = SimpleNamespace(seeds={'P': bank}, support={id(bank): 2},
                             rank=lambda row, guard: [(.95,.92,'P',bank,True,.95)])
    return rows, d, frozen


def test_separated_sides_do_not_share_votes_or_stale_scores():
    rows, d, frozen = path(4)
    d['1'].update(person=None, reason='body_copresence_conflict')
    recheck(rows, d, {}, {}, frozen, None, defaults(), [], .2)
    assert d['0']['person'] is d['1']['person'] is None
    assert d['0']['previous_attempts'][0]['score'] == .99
    for i in ('2', '3'):
        assert d[i]['fragment_support'] == 2 and d[i]['score'] == .95


def test_disputed_end_is_not_a_vote_after_a_copresence_conflict():
    rows, d, frozen = path(3)
    d['0'].update(person=None, reason='body_copresence_conflict')
    rows.append(body('peer', 2, 120, 'face'))
    d['peer'] = dict(person=None, reason='unconfirmed_contact_face')
    checks = dict(peer=dict(same_frame=dict(upper_body=dict(head_error=.125, head_points=[0,1,2],
                                                            checks=dict(head='confirmed', faces='confirmed')))))
    recheck(rows, d, checks, {'face':'P'}, frozen, None, defaults(), [], .2)
    assert d['2']['claim_review'] == 'disputed_fragment_head'
    assert d['1']['claim_review'] == 'fragment_lost_support'
    assert not any(v['person'] for v in d.values())


def test_unlinked_face_veto_requires_measured_mismatch():
    rows, d, frozen = path(2)
    for outcome in d.values():
        outcome.update(reason='frozen_face_body_bank')
    pose = json.loads(rows[0]['geometry'])
    pose['keypoints'][:2] = [[51,15],[54,11]]
    rows[0]['geometry'] = json.dumps(pose)
    face = SimpleNamespace(box=(100,0,30,30), landmarks=[(107,10),(120,10),(114,16)])
    recheck(rows, d, {}, {}, frozen, None, defaults(), [(i,'P',face) for i in (0,1)], .2)
    assert d['0']['claim_review'] == 'unlinked_face_head_mismatch'
    assert d['1']['person'] == 'P'
