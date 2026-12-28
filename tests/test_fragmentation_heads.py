"""Anonymous, read-only measurements of unresolved face / pose pairs."""
import json
import sqlite3
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from stash_ai.recognition.config import defaults
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_heads import _overlap, head_trace, HeadReview
from stash_ai.recognition.fragmentation_records import obs
from stash_ai.recognition.fragmentation_review import export
from stash_ai.recognition.goal_builder_catalogue import Catalogue
from stash_ai.recognition.goal_builder_plan import Plan
from stash_ai.recognition.inspection_diagnostics import pose_landmarks
from stash_ai.recognition.models import checked_detection
from tests.test_recognition_goal_builder import masked_fixture
from tests.test_recognition_fragmentation_review import read


FACE = [115,210,40,44,125,222,145,222,135,234,127,244,143,244,.99]


def geometry():
    points = [[-1,-1]] * 17
    points[5:7] = [[112,268],[152,268]]
    box = [100,200,220,440]
    detail = dict(bounds=box, mask_valid=True, mask_pixels=14400,
                  first_pass_pixels=points, point_exclusions=dict(score=9, visibility=6, secret=7),
                  rf_pose=dict(variants=[dict(head=3),dict(head=0)], contact_reserved_jobs=12))
    return dict(bounds=box, keypoints=points, pose_refinement=detail)


def test_archive_matches_one_pair_and_omits_raw_geometry(tmp_path):
    cfg, faces, bodies, _ = masked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('UPDATE observations SET geometry=? WHERE id=?', (json.dumps(FACE), faces[0]))
        db.execute('UPDATE body_observations SET face=NULL,geometry=? WHERE id=?',
                   (json.dumps(geometry()), bodies[0][0]))
    plan = Plan()
    plan.add_members(['900','901'])
    before = cfg.database.read_bytes()
    path = tmp_path/'audit.zip'
    export(cfg, Catalogue(cfg).context, plan, path)
    result = read(path)
    assert cfg.database.read_bytes() == before
    rows = {r['id']:r for r in result['observations']}
    audit = rows[obs(bodies[0][0])]['face_pose']
    assert audit['candidate_face']==obs(faces[0])
    assert audit['current_pair_check']=='no_valid_head_keypoints'
    assert audit['initial_head']==3 and audit['rotation_trials']==1 and audit['reserved_jobs']==12
    assert audit['usable_head']==[] and audit['usable_shoulders']==2
    assert audit['prompt_exclusions']==dict(score=1, visibility=6)
    assert audit['foreground']==dict(status='measured',face_fraction=1.,center_inside=True,
        landmarks_same=5,joints_same=2,joints_total=2,shoulders_same=2)
    counts = result['summary']['counts']['body']
    assert counts['face_pose.unlinked_pair']==counts['face_pose.unlinked_without_head']==1
    assert counts['face_pose.mask_measured']==1
    assert not any(name in json.dumps(audit) for name in
                   ('private','secret','keypoints":','crop_bounds', 'first_pass_pixels', faces[0], bodies[0][0]))


@pytest.mark.parametrize('state', ['missing','invalid','wrong_crop','area','cut','edge','diagonal','outside'])
def test_mask_measurement_requires_consistent_retained_pixels(state):
    p = geometry()
    r = p['pose_refinement']
    mask = np.zeros((240,120),dtype=bool)
    mask[:,:60] = True
    if state=='cut':
        mask[60]=False
    if state=='diagonal':
        mask[59:61]=False
        mask[59,30]=mask[60,31]=True
    if state=='edge':
        mask[:,:20]=False
    if state=='outside':
        mask[32,35]=False
    r['mask_pixels']=int(mask.sum())+int(state=='area')
    if state=='wrong_crop':
        r['bounds']=[101,200,221,440]
    payload=zlib.compress(np.packbits(mask).tobytes())
    result=_overlap({'missing':None,'invalid':b'broken'}.get(state,payload),p,checked_detection(FACE))
    if state in ('cut','diagonal'):
        assert result['landmarks_same']==5
        assert result['shoulders_same']==(0 if state=='cut' else 2)
    elif state=='edge':
        assert result['face_fraction']==.875
    elif state=='outside':
        assert result['center_inside'] is False and 'joints_same' not in result
    else:
        assert result==dict(status=dict(missing='not_retained',invalid='unreadable',
                                        wrong_crop='invalid_crop',area='area_mismatch')[state])


def test_exclude_rejections_duplicates_other_times_and_already_claimed_faces():
    db=sqlite3.connect(':memory:')
    db.executescript("""
        CREATE TABLE observations (scan, cue, seconds, id, geometry, rejected);
        CREATE TABLE body_observations (scan, cue, seconds, id, face, rejected);
        INSERT INTO body_observations VALUES (1,2,2.,'b',NULL,NULL);
    """)
    row=dict(id='b',cue=2,seconds=2.,rejected=None,face=None)
    def review():
        return HeadReview(db,1,SimpleNamespace(data=defaults())).review(row,geometry())
    def add(scan,time,rejected):
        db.execute('INSERT INTO observations VALUES (?,2,?,?,?,?)',
                   (scan,time,'f',json.dumps(FACE),rejected))
    add(1,2.,'face_visibility_unmeasurable')
    add(1,3.,None)
    add(2,2.,None)
    assert 'candidate_status' not in review()
    add(1,2.,None)
    assert review()['foreground']==dict(status='not_retained')
    db.execute("INSERT INTO body_observations VALUES (1,2,2.,'x','f','person_kim_blur_unavailable')")
    assert review()['candidate_status']=='already_linked'
    db.execute('DELETE FROM body_observations WHERE id=?', ('x',))
    add(1,2.,None)
    assert 'candidate_face' not in review()
    db.close()


def test_retry_is_visible_in_inspect_and_only_known_codes_leave_the_machine():
    p=geometry()
    trace=p['pose_refinement']['rf_pose']
    trace['head_retry']=dict(result='measured', source='crop', joints=[0,2], path='secret')
    assert head_trace(p)['retry_source']=='crop'
    assert 'secret' not in json.dumps(head_trace(p))
    rows=pose_landmarks(dict(shapes=[dict(kind='body',selected=True,geometry=p)]))
    assert rows[0][3]==rows[2][3]=='Remeasured on the final mask' and rows[1][3]=='Unused'
    trace['head_retry']=dict(result='secret', source='private')
    assert 'retry' not in head_trace(p)
    assert head_trace({})=={}


def test_incomplete_legacy_measurements_stay_unknown():
    p = geometry()
    p['keypoints'][0] = None
    p['pose_refinement']['rf_pose']['variants'] = [dict(supported=7)]
    result = head_trace(p)
    assert 'usable_head' not in result and 'initial_head' not in result
    assert result['rotation_trials'] == 0
