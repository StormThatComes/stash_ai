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


def test_light_contact_needs_measured_rival_and_all_own_probes():
    from stash_ai.recognition.contact_attachment import assessment
    check = evidence((76,96))
    upper = check['same_frame']['upper_body']
    peer = upper['peers'][0]
    peer.update(face_fraction=.03, competing_head=False, landmark_contact=False)
    assert eligible(check)
    peer['face_fraction'] = .0301
    assert assessment(check)['reason']=='excessive_contact'
    peer['face_fraction'] = .021
    del peer['competing_head']
    assert not eligible(check)
    peer['competing_head'] = False
    upper['mask_probes']['inside'] = [True]*4+[False]
    assert assessment(check)['inside_count']==4 and not eligible(check)


def test_mask_gap_is_audited_without_inheriting_the_wider_peer_limit():
    from stash_ai.recognition.contact_attachment import assessment
    check = evidence((76,96))
    upper = check['same_frame']['upper_body']
    upper['checks']['mask']='mask_upper_body_gap'
    upper['mask']=dict(anatomy_support=1.,corridor_support=.96,max_gap=.11)
    assert assessment(check)['reason']=='gap_needs_temporal_support'
    check['temporal']['reason']='confirmed'
    upper['peers'][0].update(face_fraction=.02, competing_head=False, landmark_contact=False)
    assert not eligible(check)
    upper['peers'][0]['face_fraction']=.005
    assert eligible(check)


def test_exclusive_head_with_missing_shoulders_needs_connected_body_and_clear_peers():
    from stash_ai.recognition.contact_attachment import assessment
    from tests.test_recognition_contact_upper_body import get_mask
    face, own, peer = paired_scene(hips=True)
    own['keypoints'][0] = [81.,100.]
    own['keypoints'][5:7] = [[-1.,-1.]] * 2

    def assess():
        local = measure(face,own,[own,peer],face_id='f',faces=[face])
        assert not local['confirmed']
        return dict(same_frame=local, temporal=dict(reason='insufficient_torso_points'))

    check = assess()
    assert assessment(check)['reason'] == 'exclusive_head_connected_mask'
    d = {1:dict(person=None, status='withheld',reason='unconfirmed_contact_face')}
    attach([dict(id=1,scan=1,cue=1,face_person='a')], d, {1:check}, {'a':'p'})
    assert d[1]['reference_scope'] == 'none' and d[1]['role'] == 'auxiliary'
    for k in ('competing_head', 'competing_face'):
        bad = deepcopy(check)
        upper = bad['same_frame']['upper_body']
        if k == 'competing_face':
            upper[k] = {'face_index':2}
        else:
            upper['peers'][0][k] = True
        assert not eligible(bad)
    mask = get_mask(own)
    mask[123:126,:] = False
    set_mask(own,mask)
    assert not eligible(assess())


def test_separate_head_failures_keep_their_reason():
    from stash_ai.recognition.contact_attachment import assessment
    for changes, reason in [(dict(head_error=.12),'head_error_limit'),
                            (dict(head_points=[0]),'insufficient_head_points'),
                            (dict(head_error=None),'head_error_unavailable')]:
        check = evidence((76,96))
        check['same_frame']['upper_body'].update(changes)
        assert assessment(check)['reason'] == reason
