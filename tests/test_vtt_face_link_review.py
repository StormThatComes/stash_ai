from collections import Counter
import numpy as np
import pytest

from stash_ai.recognition.body_global_search import Evidence
from stash_ai.recognition.face_link_review import adjudicate
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_recognition_body_identity import configuration, scene
from tests.test_recognition_body_face_witnesses import face


@pytest.mark.parametrize('case', ['independent', 'weak_strict', 'linked_twice', 'co_present',
                                  'assigned', 'same_scan', 'history', 'budget', 'repeated'])
def test_only_isolated_unassigned_current_track_can_lose_its_veto(tmp_path,case):
    cfg = configuration(tmp_path)
    cfg.data['sapiensid']['matching']['face_floor'] = .2
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        bank = {}
        for owner in ('a','b'):
            db.execute("INSERT INTO people VALUES (?,'scope','ns',1,NULL,?)",(owner,owner))
            item, _ = scene(db,cfg,scene=owner)
            bank[owner] = dict(faces=[])
            for cue in [0,1]:
                key = owner + str(cue)
                face(db,item['scan'],cue,key)
                db.execute('INSERT INTO members VALUES (?,?)',(key,owner))
                bank[owner]['faces'].append(dict(id=key))
        if case!='same_scan':
            item, _ = scene(db,cfg,scene='c')
        face(db,item['scan'],2,'x')
        db.execute("UPDATE observations SET embedding=? WHERE id='x'",(np.array([-1,0],dtype='<f4').tobytes(),))
        oid = db.execute('SELECT id FROM body_observations WHERE scan=? AND cue=2',(item['scan'],)).fetchone()[0]
        db.execute("UPDATE body_observations SET face='x' WHERE id=?",(oid,))
        db.execute("INSERT INTO body_members(observation,person,role,status,policy,proof) "
                   "VALUES (?,'b','auxiliary','accepted','p',?)",(oid,encoded(dict(reason='local_body_track'))))
        db.execute("INSERT INTO candidates VALUES ('id',?,'p',NULL,'withheld',?)",
                   (item['scan'],encoded(dict(observation='x',reason='auxiliary_insufficient_support'))))
        record = dict(id='x',body_links=[oid])
        bank['b']['faces'].append(record)
        pair = dict(people=['a','b'],blockers=['face_contradiction'])
        if case=='assigned':
            db.execute("INSERT INTO members VALUES ('x','b')")
        if case=='linked_twice':
            record['body_links'].append('other')
        if case=='history':
            record['inherited'] = True
        if case=='co_present':
            pair['blockers'].append('person_copresence')
        if case=='weak_strict':
            bank['a']['faces'].pop()
        if case=='repeated':
            db.execute("UPDATE observations SET embedding=(SELECT embedding FROM observations WHERE id='x') WHERE id='b1'")
        evidence = Evidence(db,cfg,4096,Counter())
        if case=='budget':
            evidence.limit=1
        adjudicate(pair,bank,cfg,evidence)
        assert bool(pair['blockers']) == (case!='independent')
        if case=='independent':
            assert pair['link_review']['independent_matches']==2
            assert pair['face_evidence']=='corroborated_without_weak_link'
        assert bank['b']['faces'][-1] == record
