import json

import pytest

from stash_ai.recognition.body_global import reconcile
from stash_ai.recognition.body_identity import policy
from stash_ai.recognition.consensus_occupancy import withdrawals, apply
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.scene_consensus import Pair, finalize
from tests.test_scene_consensus import add, config
from tests.test_recognition_body_identity import scene


def attach(db, config, oid, owner, reason='fragment_body_attachment', role='auxiliary'):
    payload = dict(person=owner, status='accepted', role=role, reason=reason, score=.45,
                   retry_when='confirmed_core_changes')
    db.execute("INSERT INTO body_members VALUES (?,?,?,'accepted',?,?)",
               (oid, owner, role, policy(config), encoded(payload)))


@pytest.mark.parametrize('block', ['none','selection','evidence','anchor','unknown','other_face','policy'])
def test_withdraw_inferred_claim_only_on_verified_commit(config,block):
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = scene(db, config, vectors=[[1,0]]*14)
        add(db,item,'a',range(10),1.)
        add(db,item,'b',range(10,14),.32 if block!='evidence' else .14)
        attach(db, config, ids[11], 'a', 'unknown' if block=='unknown' else 'fragment_body_attachment',
               'anchor' if block=='anchor' else 'auxiliary')
        if block=='policy':
            db.execute("UPDATE body_members SET policy='obsolete'")
        if block=='other_face':
            db.execute("UPDATE observations SET cue=11 WHERE id='a-1'")
        db.commit()
        selected = set() if block=='selection' else {'1'}
        plans = finalize(db,config,'scope','ns',selected,dict(decisions=[]))
        assert bool(plans) == (block=='none')
        assert db.execute('SELECT status FROM body_members').fetchone()[0]=='accepted'
        if block!='none':
            return
        reconcile(state,[item],config)
        person, status, raw = db.execute('SELECT person,status,proof FROM body_members').fetchone()
        assert person is None and status=='withheld'
        proof = json.loads(raw)
        assert proof['reason']=='consensus_body_conflict'
        assert proof['previous_attempts'][-1]['score']==.45 and 'retry_when' not in proof
        assert db.execute('SELECT count(DISTINCT person) FROM members').fetchone()[0]==1


def test_two_inferred_bodies_cannot_keep_the_same_owner(config):
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = scene(db,config,times=[0,0,1,2])
        for owner, oid in zip('ab',ids):
            db.execute("INSERT INTO people VALUES (?,'scope','ns',1,NULL,?)",(owner,owner))
            attach(db,config,oid,owner,'joint_body_claim')
        pair = Pair(.37,.13,.19,.61,(20,30))
        plan = withdrawals(db,('a','b'),pair,config)
        assert dict(plan)==dict(zip(ids,'ab'))
        db.execute("UPDATE body_members SET role='anchor' WHERE observation=?",(plan[0][0],))
        with pytest.raises(ValueError,match='ownership changed'):
            apply(db,dict(links=[dict(withdrawals=plan)]),'a')
        db.execute("UPDATE body_members SET role='anchor'")
        assert not withdrawals(db,('a','b'),pair,config)
