from stash_ai.recognition.merged_rivals import resolved, original_anchor
from stash_ai.recognition.body_retry import commit


def test_margin_requires_a_real_alias_and_never_uses_an_ineligible_rival_as_proof():
    p = dict(reason='ambiguous_or_insufficient_face_body_bank',failed_checks=['margin'],
             query_owner='A',rival='B',rival_evidence=dict(owner_admissible=False))
    root = lambda k: 'A' if k=='B' else k
    assert resolved(p,root)=='A'
    assert resolved(p,lambda k:k) is None
    assert resolved(dict(p,rival='A'),root) is None
    assert resolved(dict(p,failed_checks=['minimum','margin']),root) is None


def test_only_downgraded_original_measured_anchors_can_supplement_frozen_evidence():
    row = dict(status='accepted',role='auxiliary',person='A')
    old = dict(person='B',status='accepted',role='anchor',reason='measured_face_association',
               global_merge=dict(source='B',target='A',route='body_global'))
    def check(p):
        return original_anchor(row,p,{'A','B'},lambda k:'A')
    assert check(old)
    for update in (dict(reason='contact_face_attachment'),dict(role='auxiliary'),dict(view_exclusion=True),
                   dict(status='provisional'),dict(reference_scope='scene'),dict(person='C'),dict(global_merge={})):
        assert not check(dict(old,**update))
    assert not original_anchor(row,old,{'B'},lambda k:k)


def test_coincident_queries_cannot_claim_the_same_merged_identity():
    rows = [dict(id=i, cue=1) for i in (0,1)]
    d = {i:dict(status='withheld',reason='ambiguous_or_insufficient_face_body_bank') for i in (0,1)}
    commit(rows,d,{i:dict(person='A',status='accepted') for i in d},{},None)
    assert all(v['status']=='withheld' for v in d.values())


def test_recovery_can_use_a_downgraded_original_without_promoting_it(tmp_path):
    import json
    from stash_ai.recognition.database import FaceDatabase, encoded
    from stash_ai.recognition.body_identity import policy
    from stash_ai.recognition.body_recovery import recover
    from tests.test_recognition_body_global import configured, scene
    c = configured(tmp_path)
    c.data['sapiensid']['identities']['attach_min_support']=2
    with FaceDatabase(c.database) as state:
        db = state.connection
        item, ids = scene(db,c)
        for owner in ('A','B'):
            db.execute("INSERT INTO people VALUES (?,'scope','ns',0,NULL,?)",(owner,'token'+owner))
        original = dict(person='B',role='anchor',status='accepted',reason='measured_face_association',
                        global_merge=dict(route='body_global',source='B',target='A'))
        query = dict(reason='ambiguous_or_insufficient_face_body_bank',failed_checks=['margin'],
                     query_owner='A',rival='B')
        for oid,owner,role,status,proof in ((ids[0],'A','anchor','accepted',dict(reason='body_scene_core')),
              (ids[1],'A','auxiliary','accepted',original),(ids[2],None,'auxiliary','withheld',query)):
            db.execute('INSERT INTO body_members VALUES (?,?,?,?,?,?)',(oid,owner,role,status,policy(c),encoded(proof)))
        def outcome():
            recover(state,[item],c)
            return db.execute('SELECT * FROM body_members WHERE observation=?',(ids[2],)).fetchone()
        assert outcome()['status']=='withheld'
        db.execute("INSERT INTO identity_merges VALUES ('B','A',0,'{}','pending')")
        assert outcome()['status']=='withheld'
        db.execute("UPDATE identity_merges SET status='local' WHERE source='B'")
        result = outcome()
        assert result['status']=='accepted' and result['person']=='A' and result['role']=='auxiliary'
        assert json.loads(result['proof'])['resolved_bank_rival']
        assert db.execute('SELECT role FROM body_members WHERE observation=?',(ids[1],)).fetchone()[0]=='auxiliary'
