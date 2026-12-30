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
