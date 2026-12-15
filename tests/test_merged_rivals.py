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


def test_anonymous_attempt_uses_latest_bank_only_and_requires_confirmed_alias():
    from stash_ai.recognition.merged_rivals import margin_attempt
    bank = dict(reason='ambiguous_or_insufficient_face_body_bank', failed_checks=['margin'],
                query_owner='A', rival='B')
    track = dict(reason='anonymous_body_track', previous_attempts=[bank])
    assert resolved(margin_attempt(track), lambda p:'A') == 'A'
    assert resolved(margin_attempt(track), lambda p:None) is None
    assert resolved(margin_attempt(track), lambda p:p) is None
    assert margin_attempt(dict(track, reason='body_copresence_conflict')) is None
    track['previous_attempts'].append(dict(bank, failed_checks=['support']))
    assert margin_attempt(track) is None


def test_singleton_mode_audit_keeps_other_modes_and_redacts_witness():
    from stash_ai.recognition.body_seed_modes import FrozenSeeds
    from stash_ai.recognition.fragmentation_records import comparison, obs
    from tests.test_contact_body_claims import body
    modes = FrozenSeeds({}, None, dict(match_threshold=.7, cohesion_threshold=.6))
    modes.rival_modes = {'B':dict(independent_support=1)}
    modes.singleton_modes = {'B':(body('original', 11, 50, keypoints=10), .78)}
    ranked = [(0,0,'A',None,True,.80),(0,0,'B',None,False,.91),(0,0,'C',None,False,.77)]
    proof = dict(query_owner='A', rival='B', failed_checks=['margin'], score=.8, required_margin=.03)
    result = modes.rival_proof(proof, ranked)
    assert result['runner_without_mode'] == .78 and not result['would_pass_margin']
    assert modes.rival_modes['B'] == dict(independent_support=1)
    exported = comparison(dict(rival_evidence=result))['rival_evidence']
    assert exported['witness'] == obs('original')
    assert exported['witness_quality']['keypoints'] == 10 and 'pixel_digest' not in exported['witness_quality']


def test_provisional_track_recovers_both_votes_only_after_confirmed_merge(tmp_path):
    import json
    from stash_ai.recognition.database import FaceDatabase, encoded
    from stash_ai.recognition.body_identity import policy
    from stash_ai.recognition.body_recovery import recover
    from tests.test_recognition_body_global import configured, scene
    c = configured(tmp_path)
    c.data['sapiensid']['identities']['attach_min_support'] = 2
    with FaceDatabase(c.database) as state:
        db = state.connection
        item, ids = scene(db, c, vectors=[[1,0]]*4)
        for owner in ('A','B','track'):
            db.execute("INSERT INTO people VALUES (?,'scope','ns',0,NULL,?)",(owner,'token'+owner))
        original = dict(person='B',role='anchor',status='accepted',reason='measured_face_association',
                        global_merge=dict(route='body_global',source='B',target='A'))
        bank = dict(reason='ambiguous_or_insufficient_face_body_bank',failed_checks=['margin'],
                    query_owner='A',rival='B')
        track = dict(reason='anonymous_body_track', anonymous_fragment='track', previous_attempts=[bank])
        for oid,owner,role,status,proof in ((ids[0],'A','anchor','accepted',dict(reason='body_scene_core')),
              (ids[1],'A','auxiliary','accepted',original),
              *((i,'track','auxiliary','provisional',track) for i in ids[2:])):
            db.execute('INSERT INTO body_members VALUES (?,?,?,?,?,?)',(oid,owner,role,status,policy(c),encoded(proof)))
        db.execute("INSERT INTO identity_merges VALUES ('B','A',0,'{}','pending')")
        recover(state,[item],c)
        assert db.execute("SELECT COUNT(*) FROM body_members WHERE status='provisional'").fetchone()[0] == 2
        db.execute("UPDATE identity_merges SET status='local' WHERE source='B'")
        recover(state,[item],c)
        for oid in ids[2:]:
            r = db.execute('SELECT * FROM body_members WHERE observation=?',(oid,)).fetchone()
            assert r['person']=='A' and r['status']=='accepted' and r['role']=='auxiliary'
            assert json.loads(r['proof'])['resolved_bank_rival']
