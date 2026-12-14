from types import SimpleNamespace
import pytest
from stash_ai.recognition.body_retry import commit, failures, retryable, locked
from stash_ai.recognition.fragmentation_records import comparison


def test_all_failures_and_private_owners():
    p = dict(score=.6, threshold=.8, minimum=.5, cohesion_threshold=.7, runner=.59,
             required_margin=.1, independent_support=1, required_support=2, query_owner='private')
    p['failed_checks'] = failures(p)
    assert p['failed_checks']==['score','minimum','support','margin']
    assert comparison(p)['query_owner']!='private'
    assert comparison(p)['failed_checks']==p['failed_checks']


def test_only_measured_owner_unlocks_alternative():
    claims = dict(a=dict(person='A', status='accepted', reason='measured_face_association'))
    _,certain = locked([dict(id='a',cue=1)],claims)
    proof = dict(status='withheld',reason='body_copresence_conflict',previous_attempts=[dict(person='A')])
    assert retryable(dict(cue=1),proof,certain)
    assert not retryable(dict(cue=2),proof,certain)
    assert not retryable(dict(cue=1,face='f'),proof,certain)


@pytest.mark.parametrize('owners,success',[(('a','a'),True),(('a','b'),False),(('a',),False)])
def test_fragment_commits_only_in_full(owners,success):
    rows = [dict(id=str(i),scan='s',cue=i,seconds=i,quality='{}') for i in range(2)]
    decisions = {r['id']:dict(person='fragment', status='provisional',reason='anonymous_body_track') for r in rows}
    updates = {str(i):dict(person=p,status='accepted',role='auxiliary',reason='body_confirmed_core_attachment')
               for i,p in enumerate(owners)}
    commit(rows, decisions, updates,dict(attach_min_support=2,cohesion_threshold=.8,min_appearance_distance=0),
           SimpleNamespace(compare=lambda *a:(.9,.9)))
    assert all(d['person']==('a' if success else 'fragment') for d in decisions.values())
    if success:
        assert decisions['0']['previous_attempts'][0]['reason']=='anonymous_body_track'
