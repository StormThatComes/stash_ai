import json
from types import SimpleNamespace
import pytest
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.unopposed_claims import review
from tests.test_contact_body_claims import body


@pytest.mark.parametrize('stop',[None,'cut','shot','time','cue','identity','weak','duplicate','query',
                                 'conflict','crowd','anchor','rival','missing'])
def test_weak_links_need_independent_direct_support_in_one_shot(stop):
    rows = [body(str(i),i,45,'p' if i in (0,3) else None) for i in range(4)]
    d = {i:dict(person='p',status='accepted',reason='measured_face_association',role='anchor') for i in '03'}
    for k in '12':
        d[k] = dict(person='p',status='accepted',reason='frozen_face_body_bank',role='auxiliary',
                    score=.08,runner=-1.,minimum=.01)
    q = json.loads(rows[2]['quality'])
    if stop=='shot':q['quality']['view_shot']=1
    if stop=='query':q['quality']['query_only_reason']='unresolved_single_box'
    if stop=='crowd':q['quality']['detected_people']=2
    if stop=='duplicate':q['quality']['pixel_digest']='3'
    rows[2]['quality']=json.dumps(q)
    if stop=='time':rows[3]['seconds']=18
    if stop=='cue':rows[3]['cue']=5
    if stop=='identity':d['3']['person']='someone_else'
    if stop=='conflict':d['2']['contested_by']='x'
    if stop=='anchor':d['3']['role']='auxiliary'
    if stop=='rival':d['2']['rival']='q'
    def score(query,witness):
        if stop=='weak' and query['id']=='2' and witness[0]['id']=='0':
            return .01,.01
        return .6,.6
    settings=dict(defaults(),match_threshold=.05,cohesion_threshold=0.,min_appearance_distance=0)
    review(rows,d,[(rows,[.7,.7,.7])],settings,[2] if stop=='cut' else [],
           scores=None if stop=='missing' else SimpleNamespace(compare_query=score))
    if stop:
        assert d['1']['reason']=='body_owner_unconfirmed'
    else:
        for i in '12':
            assert d[i]['endpoint_review']==dict(endpoints=['0','3'],scores=[.6,.6])
            assert d[i]['person']=='p' and d[i]['role']=='auxiliary'
