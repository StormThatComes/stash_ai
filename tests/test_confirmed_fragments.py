from types import SimpleNamespace
from stash_ai.recognition.confirmed_fragments import lost_veto, stable
from stash_ai.recognition.body_identity import defaults
from tests.test_contact_body_claims import body


def test_recovery_requires_positive_evidence_of_a_retired_witness():
    d=dict(reason='ambiguous_or_insufficient_face_body_bank',failed_checks=['minimum'],
           query_owner='p',bank_evidence=dict(weakest_id='w'))
    assert not lost_veto(d,{})
    assert not lost_veto(d,{'w':dict(status='accepted',role='auxiliary')})
    assert lost_veto(d,{'w':dict(view_exclusion='held_out_rival')})
    assert not lost_veto(dict(d,failed_checks=['margin']),{'w':dict(view_exclusion=True)})


def test_require_distinct_shots_and_reverse_order_stability():
    rows=[body(str(i),i,55,view_shot=i) for i in range(4)]
    decisions={r['id']:dict(role='anchor',status='accepted',reason='measured_face_association') for r in rows}
    scorer=SimpleNamespace(compare_query=lambda q,refs:(.99,.9))
    def check(refs):
        return stable(rows[0],refs,scorer,dict(defaults(),min_appearance_distance=0),decisions,.2)
    assert check(rows[1:])
    assert not check(rows[1:3])
    scorer.compare_query=lambda q,refs:(.99,.9 if refs[0]['cue']==1 else .2)
    assert not check(rows[1:])
