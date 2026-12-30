import json
import zlib

import numpy as np
import pytest

from stash_ai.recognition.body_identity import policy
from stash_ai.recognition.body_observations import contract
from stash_ai.recognition.clustering import matching_policy
from stash_ai.recognition.connected_attachment import resolve
from stash_ai.recognition.database import FaceDatabase, encoded
from tests.test_fragmentation_heads import FACE, geometry
from tests.test_recognition_body_face_witnesses import face
from tests.test_recognition_body_identity import configuration, scene


@pytest.mark.parametrize('case',['clear','rival','missing_endpoint','attachment_endpoint','weak_minimum',
                                 'query_only','wrong_bank','second_face','disconnected','measured_head','no_mask'])
def test_exact_mask_and_direct_neighbours_do_not_create_detector_or_training_links(tmp_path,case):
    c = configuration(tmp_path)
    c.data['sapiensid']['matching'].update(person_threshold=.08)
    c.data['sapiensid']['identities'].update(match_threshold=.06,attach_min_support=4)
    with FaceDatabase(c.database) as state, state.connection as db:
        item, bodies = scene(db,c)
        scan = item['scan']
        for owner in ('alice','bob'):
            db.execute("INSERT INTO people VALUES (?,'scope','ns',1,NULL,?)",(owner,owner))
        for i,b in enumerate(bodies):
            fid = 'face'+str(i)
            face(db,scan,i,fid)
            db.execute('UPDATE observations SET geometry=? WHERE id=?',(encoded(FACE),fid))
            owner = 'bob' if i==0 and case=='rival' else 'alice'
            db.execute("INSERT INTO members VALUES (?,?)",(fid,owner))
            payload = dict(observation=fid,reason='candidate_group')
            db.execute("INSERT INTO candidates VALUES (?,?,?,?,'accepted',?)",
                       (fid,scan,matching_policy(c),owner,encoded(payload)))
            if i==1 or (i==2 and case=='missing_endpoint'):
                continue
            db.execute('UPDATE body_observations SET face=? WHERE id=?',(fid,b))
            route = 'contact_face_attachment' if i==0 and case=='attachment_endpoint' else 'measured_face_association'
            db.execute("INSERT INTO body_members VALUES (?,?,'anchor','accepted',?,?)",
                       (b,owner,policy(c),encoded(dict(reason=route))))
        if case=='second_face':
            face(db,scan,1,'extra')
        pose = geometry()
        pose['keypoints'][7:10] = [[121,312],[133,315],[140,321]]
        if case=='measured_head':
            pose['keypoints'][0] = [135,234]
        q = dict(quality=dict(detected_people=1,box_overlap=0.,query_only=case=='query_only'))
        mask = np.zeros((240,120),dtype=bool)
        mask[:,:60] = True
        if case=='disconnected':
            mask[60,:] = False
        pose['pose_refinement']['mask_pixels'] = int(mask.sum())
        if case!='no_mask':
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)',(bodies[1],zlib.compress(np.packbits(mask).tobytes())))
        db.execute('UPDATE body_observations SET geometry=?,quality=? WHERE id=?',(encoded(pose),encoded(q),bodies[1]))
        old = dict(reason='frozen_face_body_bank',person='bob' if case=='wrong_bank' else 'alice',score=.46,
                   minimum=.04 if case=='weak_minimum' else .23,runner=.05,independent_support=10)
        proof = dict(reason='body_copresence_conflict',claim_review='unlinked_face_missing_head',
                     previous_attempts=[old],status='withheld',person=None)
        db.execute("INSERT INTO body_members VALUES (?,NULL,'auxiliary','withheld',?,?)",
                   (bodies[1],policy(c),encoded(proof)))
        for _ in range(2):
            resolve(db,[item],c,contract(c),policy(c))
        row = db.execute('SELECT d.*,b.face FROM body_members d JOIN body_observations b ON b.id=d.observation '
                         'WHERE d.observation=?',(bodies[1],)).fetchone()
        assert row['face'] is None and row['role']=='auxiliary'
        if case=='clear':
            result = json.loads(row['proof'])
            assert row['person']=='alice' and result['reference_scope']=='none'
            assert result['connected_face']['face']=='face1' and result['previous_attempts'][0]==old
            from stash_ai.recognition.fragmentation_records import decision, obs
            result['connected_face']['extra'] = 'PRIVATE'
            projected = decision(dict(row,decision_owner='alice',id=bodies[1]),result,policy(c),body=True)
            assert projected['connected_face']['face']==obs('face1')
            assert 'PRIVATE' not in encoded(projected)
        else:
            assert row['person'] is None and row['status']=='withheld'
