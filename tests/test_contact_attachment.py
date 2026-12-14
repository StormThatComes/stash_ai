from copy import deepcopy

import numpy as np
from stash_ai.recognition.contact_attachment import attach, eligible
from stash_ai.recognition.contact_face_evidence import measure
from tests.test_recognition_contact_mask_path import paired_scene
from tests.test_recognition_contact_upper_body import set_mask


def evidence(point):
    face, own, _ = paired_scene()
    own['keypoints'][0] = [81.,100.]
    peer = dict(bounds=[0,0,240,238], keypoints=[[-1.,-1.]] * 17)
    mask = np.zeros((238,240),bool)
    mask[point] = True
    set_mask(peer,mask)
    proof = measure(face,own,[own,peer],face_id='f',faces=[face])
    return dict(same_frame=proof,temporal=dict(reason='no_clean_neighbour'))


def test_tiny_contact_is_only_an_attachment():
    check = evidence((76,96))
    assert not check['same_frame']['confirmed'] and eligible(check)
    rows = [dict(id=1,scan=1,cue=1,face_person='a')]
    d = {1:dict(person=None,status='withheld',reason='unconfirmed_contact_face')}
    attach(rows,d,{1:check},{'a':'a'})
    assert (d[1]['person'], d[1]['role'], d[1]['reference_scope']) == ('a','auxiliary','none')
    assert not check['same_frame']['confirmed']


def test_rival_occupancy_and_missing_probes():
    check = evidence((76,96))
    assert not eligible(evidence((100,80)))
    assert not eligible(dict(check,temporal=dict(reason='temporal_identity_conflict')))
    for field, value in [('competing_head', True), ('landmark_contact', None), ('pose_fraction', .2)]:
        other = deepcopy(check)
        other['same_frame']['upper_body']['peers'][0][field] = value
        assert not eligible(other)
    rows = [dict(id=i,scan=1,cue=1,face_person='a') for i in [1,2]]
    d = {1:dict(person=None,reason='unconfirmed_contact_face'),2:dict(person='a')}
    attach(rows,d,{1:check},{'a':'a'})
    assert d[1]['person'] is None


def test_attachment_cannot_be_the_only_physical_veto(tmp_path):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.view_diagnostics import physical_overlap
    from tests.test_recognition_observation_exclusions import linked_fixture
    cfg, faces, bodies, owners = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        db.execute("UPDATE members SET person=? WHERE observation=?", (owners[1],faces[0]))
        db.execute("UPDATE body_observations SET face=NULL WHERE id=?", (bodies[0][0],))
        assert physical_overlap(db,owners[:2]) == 'distinct_or_unresolved'
        db.execute("UPDATE body_members SET role='auxiliary',proof=json_set(proof,'$.reason','contact_face_attachment') "
                   "WHERE observation=?", (bodies[0][0],))
        assert physical_overlap(db,owners[:2]) == 'no_body_overlap'
