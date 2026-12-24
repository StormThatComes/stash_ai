import sqlite3
import json
from types import SimpleNamespace
import pytest
from stash_ai.recognition import final_owner_review as final
from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.small_core_review import review as cores
from stash_ai.recognition.sparse_vtt_review import review, export
from tests.test_sparse_vtt_review import anchor, body


def test_repeated_final_face_counts_distinct_cues_and_scans():
    db = sqlite3.connect(':memory:')
    db.executescript("""
        CREATE TABLE observations (id, cue, geometry, scan);
        CREATE TABLE members (observation, person);
        CREATE TABLE body_observations (id, cue, scan);
        CREATE TABLE body_members (observation, person, status);
    """)
    face = json.dumps([0,0,20,20, 6,8,14,8,10,12,8,14,12,14,.9])
    for key, cue, scan in [(1,1,'a'),(2,1,'a'),(3,2,'b'),(4,3,'a')]:
        db.execute('INSERT INTO observations VALUES (?,?,?,?)',(key,cue,face,scan))
        db.execute("INSERT INTO members VALUES (?, 'p')",(key,))
        db.execute('INSERT INTO body_observations VALUES (?,?,?)',(key,cue,scan))
        db.execute("INSERT INTO body_members VALUES (?, 'q', ?)",(key,'withheld' if key==4 else 'accepted'))
    pose = dict(bounds=[0,0,50,60], keypoints=[[10,12],[14,8],[6,8]])
    assert not final.assess(final.index(db,'a'),1,'q',pose)
    db.execute("UPDATE body_members SET status='accepted'")
    data = final.index(db,'a')
    assert final.assess(data,1,'q',pose)==dict(repeated=1,cues=2,spatial='aligned',diagnostic_only=True)
    assert final.assess(data,1,'q',dict(bounds=[30,30,40,40]))['spatial']=='separate'
    geo = final.contact_geometry(data[0][1][0][1],pose)
    assert geo['pairs']==3 and geo['original']==geo['grid112']==0
    db.close()


@pytest.mark.parametrize('bad',[None,'cut','rival','different_scan','occupied'])
def test_one_sided_endpoint_is_audit_only(bad):
    rows = [body(i, j, 20, 'p') for j, i in enumerate('ab')]
    d = dict(a=anchor(), b=dict(reason='unconfirmed_contact_face', person=None,contact_endpoint='a'))
    check = dict(attachment_review=dict(calibration=dict(blockers=['independent_neighbour'])),
                 same_frame=dict(upper_body=dict(local_path='exclusive')))
    if bad == 'different_scan':
        rows[0]['scan']='old'
    if bad in ('rival','occupied'):
        owner = 'q' if bad=='rival' else 'p'
        rows.append(body('x', 2 if bad=='rival' else 1, 25, owner))
        d['x']=dict(anchor(),person=owner)
    review(rows,d,{'b':check},{'p':'p'},defaults(),{1} if bad=='cut' else set())
    result=export(d['b']['sparse_review'])
    assert (result['contact_endpoint']=='auxiliary_candidate')==(bad is None)
    assert d['b']['person'] is None


def test_short_two_anchor_group_scores_both_without_withdrawal():
    rows = [body(str(i),i,55) for i in range(3)]
    d = {r['id']:dict(reason='body_scene_core',role='anchor',independent_support=2,
                      person='B',status='accepted') for r in rows}
    d['2'].update(reason='body_core_attachment',role='auxiliary')
    cores(rows,d,[('B',rows[:2])],SimpleNamespace(compare_query=lambda r,w:([.99,.01][w[0]['cue']],None)),
          defaults(),[],[])
    dual=d['2']['two_anchor_review']
    assert dual['weak'] and dual['scores']==[.99,.01] and dual['adjacent']==1
    assert d['2']['status']=='accepted'


def test_joint_warning_does_not_count_correlated_votes_twice():
    switch=dict(status='changed',full=dict(owner='a',score=.5),masked=dict(owner='b',score=.6))
    assert not final.joint_warning('joint_body_claim',switch,{})
    note=final.joint_warning('joint_body_claim',switch,switch)
    assert 'shared query' in note and '0.500' in note and '0.600' in note
