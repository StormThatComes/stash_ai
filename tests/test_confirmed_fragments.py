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


def test_retired_minimum_recovery_uses_the_confirmed_database_bank(tmp_path):
    import json
    from stash_ai.recognition.database import FaceDatabase, encoded
    from stash_ai.recognition.body_identity import policy
    from stash_ai.recognition.body_recovery import recover
    from tests.test_recognition_body_global import configured, scene
    c = configured(tmp_path)
    c.data['sapiensid']['identities']['attach_min_support'] = 3
    with FaceDatabase(c.database) as state:
        db = state.connection
        item, ids = scene(db, c, vectors=[[1, 0]] * 5)
        db.execute("INSERT INTO people VALUES ('A','scope','ns',0,NULL,'tokenA')")
        for shot, oid in enumerate(ids[:3]):
            db.execute("UPDATE body_observations SET quality=json_set(quality,'$.quality.view_shot',?) "
                       "WHERE id=?", (shot, oid))
            db.execute("INSERT INTO body_members VALUES (?,'A','anchor','accepted',?,?)",
                       (oid, policy(c), encoded(dict(reason='measured_face_association'))))
        veto = dict(reason='body_anchor_quality')
        query = dict(reason='ambiguous_or_insufficient_face_body_bank', failed_checks=['minimum'],
                     query_owner='A', bank_evidence=dict(weakest_id=ids[3]))
        for oid, proof in zip(ids[3:], (veto, query)):
            db.execute("INSERT INTO body_members VALUES (?,NULL,'auxiliary','withheld',?,?)",
                       (oid, policy(c), encoded(proof)))
        recover(state, [item], c)
        assert not db.execute("SELECT person FROM body_members WHERE observation=?", (ids[4],)).fetchone()[0]
        db.execute("UPDATE body_members SET proof=? WHERE observation=?",
                   (encoded(dict(veto, view_exclusion='held_out_rival')), ids[3]))
        recover(state, [item], c)
        person, role, raw = db.execute("SELECT person,role,proof FROM body_members WHERE observation=?",
                                       (ids[4],)).fetchone()
        assert (person, role) == ('A', 'auxiliary')
        proof = json.loads(raw)
        assert proof['reference_scope'] == 'none' and proof['claim_review'] == 'retired_minimum_rechecked'
        assert proof['previous_attempts'][-1]['bank_evidence']['weakest_id'] == ids[3]
