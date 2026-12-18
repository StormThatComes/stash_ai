from types import SimpleNamespace
import json
import numpy as np

from stash_ai.recognition.paired_body_banks import rank, export, disputed
from stash_ai.recognition.fragmentation_records import negative_mask
from stash_ai.recognition.mask_candidates import _joint_outcome


def row(i, full, masked, reverse=False):
    a,b = [np.array(x,dtype='<f4') for x in (full,masked)]
    if reverse:
        a,b = b,a
    return dict(id=str(i),scan='one',cue=i,pixel_digest=str(i),quality=json.dumps({'quality':{'pixel_digest':str(i)}}),_vector=a,_paired_input=b.tobytes(),
                embedding_foreground='masked' if reverse else 'full')


def test_same_reference_set_no_mixed_penalty_or_partial_owner():
    x,y=[1,0],[0,1]
    bank = SimpleNamespace(settings={'mixed_mask_score_penalty':.9},modes={
        'alice':[[row(1,x,y), row(2,x,y,True)]], 'bob':[[row(3,y,x),row(4,y,x)]]})
    q = row(0,x,x)
    proof = rank(q,bank,{})
    assert proof['status']=='changed'
    assert proof['full']['owner']=='alice' and proof['masked']['owner']=='bob'
    assert proof['masked']['margin']==proof['full']['score']==1
    assert 'alice' not in json.dumps(export(proof))
    r = bank.modes['bob'][0][0]
    r['geometry'] = json.dumps(dict(pose_refinement=dict(rf_negative=dict(supported_joints=4, retained_joints=3))))
    assert rank(q,bank,{})['status']=='incomplete'
    q['cue']=2
    assert rank(q,bank,{})['status']=='no_paired_support'


def test_disputed_only_and_no_new_owner_for_disagreement():
    x,y=[1,0],[0,1]
    q=row(0,x,x)
    d=dict(status='accepted',person='a',role='auxiliary')
    bank=SimpleNamespace(settings={},modes={'a':[[row(1,x,y),row(2,x,y)]],'b':[[row(3,y,x),row(4,y,x)]]})
    disputed([q], {'0':d}, bank)
    assert 'paired_banks' not in d
    d['track_blocker'] = dict(reason='unresolved_partner')
    disputed([q], {'0':d}, bank)
    assert d['paired_banks']['status']=='changed' and d['person']=='a'


def test_skipped_joint_evaluation_has_an_explicit_reason():
    for blocked,rejected,expected in [(True,False,'blocked_peer'),(False,True,'rejected_peer'),
                                     (False,False,'not_isolated_pair')]:
        record=dict(rf_negative_check=dict(result='applied',source='peer_keypoints'))
        _joint_outcome({},[record],set(),blocked,rejected)
        report = negative_mask(dict(pose_refinement=record))
        assert report['joint_check']['result']==expected
        assert 'rf_original_fallback' not in record

def test_high_support_agreement_still_records_both_domains_and_original_owner():
    x, y = [1, 0], [0, 1]
    bank = SimpleNamespace(settings={'attach_min_support': 4}, modes={
        'alice': [[row(i, x, y) for i in range(1, 5)]],
        'bob': [[row(i, y, x) for i in range(5, 9)]]})
    q = row(0, x, x)
    claim = dict(status='accepted', person='alice', role='auxiliary',
                 reason='frozen_face_body_bank', independent_support=21,
                 required_support=4, owner_probe=dict(status='same'))
    d = claim.copy()
    disputed([q], {'0': d}, bank)
    proof = export(d.pop('paired_banks'))
    assert d == claim
    assert proof['high_support'] and proof['status'] == 'changed'
    assert proof['full']['matches_claim'] and not proof['masked']['matches_claim']
    assert proof['full']['support'] == proof['masked']['support'] == 4
    assert all(value not in json.dumps(proof) for value in ('alice', 'bob', '_vector'))


def test_audit_threshold_counts_independent_votes_and_keeps_unavailable_inputs_explicit():
    x = [1, 0]
    bank = SimpleNamespace(settings={'attach_min_support': 2},
                           modes={'a': [[row(i, x, x) for i in range(1, 5)]]})
    q = row(0, x, x)
    claim = dict(status='accepted', person='a', role='auxiliary', reason='frozen_face_body_bank',
                 independent_support=4, reference_count=30)
    for change in (dict(independent_support=3), dict(required_support=5), dict(status='withheld'),
                   dict(role='anchor'), dict(reason='body_core_attachment')):
        d = dict(claim, **change)
        disputed([q], {'0': d}, bank)
        assert 'paired_banks' not in d
    disputed([q], {'0': claim}, bank)
    assert claim.pop('paired_banks')['status'] == 'unopposed'
    del q['_paired_input']
    disputed([q], {'0': claim}, bank)
    assert 'paired_banks' not in claim
    claim['owner_probe'] = dict(status='input_unavailable')
    disputed([q], {'0': claim}, bank)
    assert claim['paired_banks'] == dict(status='query_unavailable', high_support=True)


def test_cached_witnesses_cannot_leak_across_query_cues_or_duplicate_pixels():
    x = [1, 0]
    bank = SimpleNamespace(settings={'attach_min_support': 4},
                           modes={'a': [[row(i, x, x) for i in range(1, 5)]]})
    queries = [row(i, x, x) for i in (0, 1, 7, 8)]
    queries[2]['pixel_digest'] = '3'
    decisions = {r['id']: dict(status='accepted', person='a', role='auxiliary',
                               reason='frozen_face_body_bank', independent_support=4) for r in queries}
    disputed(queries, decisions, bank)
    assert [d['paired_banks']['status'] for d in decisions.values()] == [
        'unopposed', 'no_paired_support', 'no_paired_support', 'unopposed']
