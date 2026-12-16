import pytest
from stash_ai.recognition.unopposed_claims import review
from stash_ai.recognition.body_identity import defaults
from tests.test_contact_body_claims import body


@pytest.mark.parametrize('score,rival,unresolved,lane,cuts,ok', [
    (.056,None,False,False,[],False), (.124,None,False,True,[],True),
    (.124,None,False,True,[2],False), (.18,None,False,False,[],True),
    (.11,'other',False,False,[],True), (.5,'other',True,False,[],False),
    (.5,None,True,True,[],True)])
def test_unopposed_queries_keep_only_corroborated_or_strong_matches(score,rival,unresolved,lane,cuts,ok):
    rows = [body('a',0,40,'p'),body('b',1,40,query_only_reason='unresolved_single_box' if unresolved else None),
            body('c',2,40,'p')]
    d = {i:dict(person='p',status='accepted',reason='measured_face_association',role='anchor') for i in 'ac'}
    d['b'] = dict(person='p',status='accepted',reason='frozen_face_body_bank',role='auxiliary',
                  score=score,rival=rival,runner=.05 if rival else -1.,minimum=.003)
    review(rows,d,[(rows,[.5,.5])] if lane else None,dict(defaults(),min_appearance_distance=0),cuts)
    assert (d['b']['person']=='p') == ok
    if not ok:
        assert d['b']['previous_attempts'][0]['minimum']==.003
        assert d['b']['reason']=='body_owner_unconfirmed'
