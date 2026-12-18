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

def bank_path(n):
    rows, decisions, frozen = path(n)
    for d in decisions.values():
        d.pop('fragment_support')
        d.update(reason='frozen_face_body_bank', anonymous_fragment=d.pop('fragment'),
                 independent_support=21, witness_ids=['a', 'b'], query_owner='P')
    return rows, decisions, frozen


def veto(d):
    from stash_ai.recognition.fragment_claim_review import _withdraw
    _withdraw(d, 'unlinked_face_missing_head')


def test_direct_claim_loses_local_support_despite_large_bank():
    rows, d, frozen = bank_path(4)
    veto(d['1'])
    d['0'].update(retry_when='confirmed_core_changes', rooted_view=True)
    recheck(list(reversed(rows)), d, {}, {}, frozen, None, defaults(), [], .2)
    assert d['0']['status'] == 'withheld' and d['0']['person'] is None
    assert d['0']['claim_review'] == 'bank_lost_local_support'
    assert d['0']['track_blocker']['reason'] == 'competing_transition'
    assert not {'retry_when', 'rooted_view', 'independent_support', 'witness_ids'} & d['0'].keys()
    previous, = d['0']['previous_attempts']
    assert previous['person'] == 'P' and previous['independent_support'] == 21
    assert previous['score'] == .99 and previous['witness_ids'] == ['a', 'b']
    assert d['1']['claim_review'] == 'unlinked_face_missing_head'
    for i in ('2', '3'):
        assert d[i]['claim_review'] == 'bank_rechecked' and d[i]['fragment_support'] == 2
        assert d[i]['reason'] == 'frozen_face_body_bank' and d[i]['score'] == .99


def test_recheck_never_switches_bank_owner_or_counts_duplicate_crops():
    for duplicate in (True, False):
        rows, d, frozen = bank_path(3)
        veto(d['2'])
        if duplicate:
            rows[1]['quality'] = rows[0]['quality']
        else:
            bank = frozen.seeds['P']
            frozen.rank = lambda row, guard: [(.99, .99, 'other', bank, True, .99)]
        recheck(rows, d, {}, {}, frozen, None, defaults(), [], .2)
        assert all(not outcome['person'] for outcome in d.values())


def test_no_bank_review_across_unrelated_owners_cuts_gaps_or_paths():
    for case in ('owner', 'cut', 'gap', 'path', 'measured', 'no_veto', 'unknown_owner'):
        rows, d, frozen = bank_path(2)
        if case == 'owner':
            d['1'].update(person='other', query_owner='other')
        if case == 'gap':
            rows[1]['cue'] = 2
        if case == 'path':
            d['1']['anonymous_fragment'] = 'another'
        if case == 'measured':
            d['0'].update(role='anchor', reason='measured_face_association')
        if case != 'no_veto':
            veto(d['1'])
        if case == 'unknown_owner':
            d['1'].pop('previous_attempts')
        original = d['0'].copy()
        recheck(rows, d, {}, {}, frozen, None, defaults(), [], .2, cuts=[1] if case == 'cut' else [])
        assert d['0'] == original, case


def test_direct_and_fragment_claims_do_not_vote_for_each_other():
    rows, d, frozen = bank_path(4)
    d['0'].update(reason='fragment_body_attachment')
    veto(d['2'])
    rows[3]['cue'] = 6
    recheck(rows, d, {}, {}, frozen, None, defaults(), [], .2)
    assert d['0']['claim_review'] == 'fragment_lost_support'
    assert d['1']['claim_review'] == 'bank_lost_local_support'
    assert d['3']['person'] == 'P' and 'claim_review' not in d['3']
