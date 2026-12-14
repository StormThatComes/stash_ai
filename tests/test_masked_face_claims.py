import json

from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.masked_face_claims import protect, reliable, reservations


def sample(face):
    return dict(collection_failures=['person_kim_blur_unavailable'], kim_blur=dict(status='mask_unavailable'),
                contact_face_evidence=dict(version=VERSION, face=face, head_points=[0, 1, 2], head_error=.05,
                    upper_body=dict(checks=dict(head='confirmed', faces='confirmed', shoulders='confirmed')),
                    peers=[dict(competing_head=False)]))


def test_rejected_face_reserves_only_its_own_cue_and_owner(tmp_path):
    from stash_ai.recognition.database import FaceDatabase
    from tests.test_recognition_observation_exclusions import linked_fixture
    cfg, faces, bodies, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        body = bodies[0][0]
        scan, contract = db.execute('SELECT scan,contract FROM body_observations WHERE id=?',(body,)).fetchone()
        db.execute("UPDATE body_observations SET embedding=NULL, rejected='person_kim_blur_unavailable', "
                   "quality=? WHERE id=?", (json.dumps(dict(quality=sample(faces[0]))),body))
        assert not reservations(db, scan, 'stale')
        claims = reservations(db, scan, contract)
        assert claims == [(0,owners[0],body)]
        rows = [dict(id=i, cue=int(i==1)) for i in range(5)]
        rows[3]['face_person'] = owners[0]
        d = {i:dict(status='accepted', person=owners[int(i==2)], reason='frozen_face_body_bank',
                    role='anchor' if i==4 else 'auxiliary', score=.99) for i in range(5)}
        protect(rows,d,claims)
        assert d[0]['person'] is None and d[0]['contested_by']==body
        assert d[0]['previous_attempts'][0]['score']==.99
        assert all(d[i]['status']=='accepted' for i in range(1,5))


def test_mask_loss_alone_cannot_reserve_a_face():
    for change in (dict(head_points=[0]),dict(head_error=.11),dict(peers=[dict(competing_head=True)]),
                   dict(peers=[]),dict(upper_body={}),dict(face='stale')):
        q = sample('f')
        q['contact_face_evidence'].update(change)
        assert not reliable(q, 'f')
    q = sample('f')
    q['collection_failures'].append('person_keypoints')
    assert not reliable(q, 'f')
