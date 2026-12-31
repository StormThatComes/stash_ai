import json
from types import SimpleNamespace

import numpy as np
import pytest

from stash_ai.recognition.auxiliary_ownership import review
from stash_ai.recognition.body_retry import retryable


def sample(key='q', cue=0, vector=(1, 0), **data):
    return dict(id=key, cue=cue, _vector=np.asarray(vector, dtype='<f4'),
                quality=json.dumps(dict(quality=dict(embedding_foreground='full', keypoints=5, **data))))


def claim(**data):
    return dict(dict(status='accepted', person='a', reason='frozen_face_body_bank', role='auxiliary',
                     score=.12, minimum=.025, retry_when='confirmed_core_changes'), **data)


def test_lone_rival_and_weak_contact_are_both_required():
    row = sample(box_overlap=.8)
    for count, held in [(1, True), (2, False)]:
        proof = claim(rival_evidence=dict(independent_support=count))
        review([row], {'q':proof}, {}, None)
        assert (proof['person'] is None) == held
        if held:
            assert proof['previous_attempts'][0]['person'] == 'a'
            assert proof['previous_attempts'][0]['score'] == .12
            assert 'retry_when' not in proof and not retryable(row, proof, {})


@pytest.mark.parametrize('route', ['body_core_attachment', 'joint_body_claim'])
def test_large_contested_bank_cannot_self_confirm_an_unlinked_face(route):
    query = claim(reason=route, score=.31, shot_stability=dict(
        evaluated=True, local=False, collisions=3, anchors=4, attachments=20))
    for local, face, expected in [(False, None, 'withheld'), (True, None, 'accepted'), (False, 'f', 'accepted')]:
        proof = dict(query, shot_stability=dict(query['shot_stability'], local=local))
        review([dict(sample(), face=face)], {'q':proof}, dict(face_regions={0:[[1,2,3,4]]}), None)
        assert proof['status'] == expected


def test_foreign_unlinked_face_does_not_evict_an_anchor_or_a_measured_link():
    rows = [sample(k) for k in 'abcd']
    decisions = dict(a=claim(), b=claim(role='anchor'), c=claim(reason='measured_face_association'),
                     d=claim(minimum=.09))
    review(rows, decisions, dict(unlinked_faces=[(0, 'b', None)]), None)
    assert decisions['a']['reason'] == 'unlinked_face_competition'
    assert all(decisions[k]['person'] == 'a' for k in 'bcd')


def test_audit_probe_cannot_change_a_joint_claim():
    frozen = SimpleNamespace(settings={}, modes={'a':[[sample('a',1)]], 'b':[[sample('b',2,(0,1))]]})
    q = sample()
    q['_owner_probe'] = np.asarray([0,1], dtype='<f4').tobytes()
    for durable in (False, True):
        if durable:
            q['_paired_input'] = q['_owner_probe']
        d = claim(reason='joint_body_claim')
        review([q], {'q':d}, {}, frozen)
        assert (d['reason'] == 'disputed_body_input') == durable


def test_measured_peer_occupies_cue_even_when_no_face_is_unlinked():
    query, peer = sample(), dict(sample('peer'), face_person='other')
    claims = dict(q=claim(), peer=claim(person='other', reason='measured_face_association'))
    review([query, peer], claims, {}, None)
    assert claims['q']['status'] == 'withheld'
    assert claims['peer']['person'] == 'other'


@pytest.mark.parametrize('positions,blocked', [
    ([[1,2,10,12],[11,2,20,12]],True),
    ([[1,2,10,12],[1,14,10,24]],True),
    ([[1,2,10,12],[2,3,11,13]],False),
    ([[1,2,10,12]],False),
])
def test_unresolved_weak_crop_needs_distinct_face_positions_and_an_admitted_rival(positions,blocked):
    for rival in (True,False):
        proof = claim(track_blocker=dict(reason='unresolved_partner'), minimum=.06,
                      rival_evidence=dict(owner_admissible=rival,independent_support=5))
        review([sample()], {'q':proof}, dict(face_regions={0:positions}), None)
        assert (proof['reason'] == 'unresolved_face_positions') == (blocked and rival)


def test_missing_partner_can_be_detected_without_a_track():
    record = dict(face_regions={0:[[0,0,10,10],[20,0,30,10]]})
    for people,score,held in [(2,.14,True),(1,.14,False),(2,.4,False)]:
        proof = claim(score=score, minimum=.1, rival_evidence=dict(owner_admissible=True))
        review([sample(detected_people=people)],dict(q=proof),record,None)
        assert (proof['reason']=='unresolved_face_positions') == held


@pytest.mark.parametrize('owner,cue,conflict,held', [
    ('prior',0,True,True), ('other',0,True,False), ('prior',1,True,False), ('prior',0,False,False),
])
def test_pending_face_link_blocks_only_a_conflicting_same_owner_claim(owner,cue,conflict,held):
    peer = dict(sample('peer',cue),face_person=owner)
    row = sample(query_only_reason='rf_limb_conflict' if conflict else None)
    proof = claim(score=.7, minimum=.6)
    link = claim(person=None,status='withheld',reason='unconfirmed_contact_face')
    record = dict(face_regions={0:[[0,0,10,10],[20,0,30,10]]})
    review([row,peer],dict(q=proof,peer=link),record,None,roots={'prior':'a'})
    assert (proof['reason']=='contested_face_position') == held
    assert link['reason']=='unconfirmed_contact_face' and link['person'] is None
    if held:
        assert proof['previous_attempts'][-1]['score']==.7 and 'retry_when' not in proof


@pytest.mark.parametrize('quality,extra,held', [
    ({},{},True), ({'keypoints':9,'detected_people':2},{},True),
    ({'keypoints':9},{},False), ({'width':300},{},False), ({'border_edges':2},{},False),
    ({'frame_size':None},{},False), ({'embedding_foreground':'masked'},{},False),
    ({},{'independent_support':5},False), ({},{'required_support':None},False),
    ({},{'endpoint_review':{'scores':[.4,.4]}},False), ({},{'score':.3},False),
    ({},{'runner':.04},False), ({},{'rival':'b'},False), ({},{'role':'anchor'},False),
])
def test_weak_closeup_requires_minimal_unopposed_bank_and_unresolved_pose(quality,extra,held):
    q = dict(embedding_foreground='full',width=390,frame_size=[400,220],border_edges=3,
             keypoints=4,detected_people=1)
    q.update(quality)
    proof = claim(**dict(dict(required_support=4,independent_support=4,score=.14,minimum=.09),**extra))
    review([dict(id='q',cue=0,quality=json.dumps(dict(quality=q)))],{'q':proof},{},None)
    assert (proof['reason']=='unverified_body_closeup') == held
    if held:
        assert proof['person'] is None and proof['previous_attempts'][0]['independent_support']==4
