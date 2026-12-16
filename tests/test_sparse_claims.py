import json
import pytest
from stash_ai.recognition.sparse_claims import review
from stash_ai.recognition.body_identity import defaults
from tests.helpers.recognition import FACE
from tests.test_contact_body_claims import body


@pytest.mark.parametrize('error,veto', [(.139,True),(.108,True),(.251,False)])
def test_reserve_without_promoting_peer(error,veto):
    rows = [body('a',1,22,'A'),body('b',1,47)]
    d = dict(a=dict(person=None,reason='unconfirmed_contact_face'),
             b=dict(person='X',role='auxiliary',status='accepted',reason='frozen_face_body_bank'))
    head = dict(head_points=[0,1,2],head_error=error,checks=dict(head='confirmed',faces='confirmed'))
    review(rows,d,dict(a=dict(same_frame=dict(upper_body=head))),{'A':'X'},None,[],defaults(),.25,[])
    assert (d['b']['person'] is None)==veto and d['a']['person'] is None


@pytest.mark.parametrize('cuts,head,expected', [([],False,'A'),([2],False,None),([2],True,'A')])
def test_unlinked_face_keeps_independent_lane_or_measured_head(cuts,head,expected):
    rows=[body(str(i),i,36) for i in range(3)]
    d={r['id']:dict(person='A',status='accepted',role='anchor',reason='measured_face_association') for r in rows}
    d['1'].update(role='auxiliary',reason='frozen_face_body_bank')
    if head:
        pose=json.loads(rows[1]['geometry'])
        pose['keypoints'][0]=[36,16]
        rows[1]['geometry']=json.dumps(pose)
    review(rows,d,{}, {},[(rows,[])],[(1,'A',FACE)],dict(defaults(),min_appearance_distance=0),.25,cuts)
    assert d['1']['person']==expected
