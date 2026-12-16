import pytest
from stash_ai.recognition.sparse_claims import review
from tests.test_contact_body_claims import body


@pytest.mark.parametrize('rival,key,owner,temporal,withdraw', [
    (.682, 'b', 'X', 'missing_opposite_endpoint', True),
    (.682, 'b', 'Y', 'no_clean_neighbour', False),
    (.682, 'c', 'X', 'no_clean_neighbour', False),
    (.682, 'b', 'X', 'temporal_identity_conflict', False),
    (.24, 'b', 'X', 'no_clean_neighbour', False),
    (None, 'b', 'X', 'no_clean_neighbour', False),
])
def test_head_against_specific_pose_even_with_retained_face(rival,key,owner,temporal,withdraw):
    rows = [body('a',1,22,'A'), dict(body('b',1,47), face='rejected')]
    d = dict(a=dict(person=None,reason='unconfirmed_contact_face'),
             b=dict(person=owner,role='auxiliary',status='accepted',reason='frozen_face_body_bank',score=.2))
    peer = dict(observation=key,head_error=rival,competing_head=False)
    head = dict(head_points=[0,1,2],head_error=.125,checks=dict(head='confirmed',faces='confirmed'),
                peers=[peer])
    checks = dict(a=dict(same_frame=dict(upper_body=head), temporal=dict(reason=temporal)))
    review(rows,d,checks,{'A':'X'},None,[],{},.25,[])
    assert d['a']['person'] is None
    assert (d['b']['person'] is None) == withdraw
    if withdraw:
        assert d['b']['previous_attempts'][0]['score'] == .2
        assert d['b']['claim_review'] == 'displaced_peer_head'
        assert checks['a']['competing_body'] == 'b'
