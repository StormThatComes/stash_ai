from stash_ai.recognition.body_claim_review import review


def test_competing_head_reserves_claim_without_promotion():
    rows = [dict(id=i, scan=1, cue=3, face_person='a' if i == 1 else None) for i in [1,2]]
    local = dict(upper_body=dict(head_points=[0,1],head_error=.03, checks=dict(head='confirmed',faces='confirmed')))
    d = {1:dict(reason='unconfirmed_contact_face',person=None),
         2:dict(person='p',status='accepted',reason='frozen_face_body_bank',role='auxiliary',score=.9)}
    check = {1:dict(same_frame=local)}
    review(rows,d,check,{'a':'p'},None)
    assert d[1]['person'] is d[2]['person'] is None
    assert d[2]['previous_attempts'][0]['score'] == .9
    assert check[1]['competing_body'] == 2


def test_continuous_opposing_measured_endpoints():
    rows = [dict(id=i, scan=1, cue=i) for i in range(3)]
    d = {i:dict(person='p',role='anchor',reason='measured_face_association') for i in [0,2]}
    d[1] = dict(person='q',status='accepted',reason='frozen_face_body_bank',role='auxiliary')
    review(rows,d,{}, {},[(rows,[])])
    assert d[1]['claim_review'] == 'opposing_endpoints'
    assert d[0]['person'] == d[2]['person'] == 'p'
