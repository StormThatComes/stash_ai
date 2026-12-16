import pytest
from stash_ai.recognition.contact_attachment import assessment, attach
from stash_ai.recognition.body_claim_review import alignment_failure
from tests.test_contact_attachment import evidence


@pytest.mark.parametrize('rival,points,allow',[(.7,[0,1,2],True),(.25,[0,1,2],False),
                                             (None,[0,1,2],False),(.7,[0,1],False)])
def test_measured_rival_changes_only_auxiliary_gate(rival,points,allow):
    check=evidence((76,96))
    upper=check['same_frame']['upper_body']
    upper.update(head_error=.125,head_points=points)
    for stage in (check['same_frame'],upper):
        for p in stage.get('peers',[]):
            p['head_error']=rival
    assert alignment_failure(check)=='head_error_limit'
    assert assessment(check)['eligible']==allow
    assert not check['same_frame']['confirmed']
    check['temporal']['reason']='temporal_identity_conflict'
    assert not assessment(check)['eligible']


def test_displaced_claim_is_not_automatic_transfer():
    check=dict(evidence((76,96)),competing_body='other')
    d={1:dict(person=None,status='withheld',reason='unconfirmed_contact_face')}
    attach([dict(id=1,scan=1,cue=1,face_person='a')],d,{1:check},{'a':'p'})
    assert d[1]['person'] is None
    assert check['attachment_review']['reason']=='disputed_body_claim'
