"""A mask side must be measured, including interruptions between its joints."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from tests.helpers.mask_point import invalidate

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_body_pair import plans
from tests.test_foreground_identity import sample, change


@pytest.mark.parametrize('bad',[None,'split','background','half','alias','claimed','weak','gap','live','stale',
                                'ear','hip','side','rival','missing','budget','repeat','reset','crowded',
                                'other','source','unbound','hole','signal','time','retained','distance',
                                'conflicted','borrowed','hidden','withheld'])
def test_profile_support_rechecks_torso_ear_and_foreign_faces(bad):
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript("""
        CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB);
        CREATE TABLE observations(scan,cue,id,geometry,rejected);
        CREATE TABLE people(id,performer);
        INSERT INTO people VALUES ('p',NULL);
        CREATE TABLE identity_merges(source,target);
        CREATE TABLE members(person);
        CREATE TABLE body_members(person,observation);
        CREATE TABLE body_observations(id,scan);
        INSERT INTO observations VALUES ('a',0,'f','[8,10,20,20]','visibility');
        """)
        if bad=='alias':
            db.execute("INSERT INTO identity_merges VALUES ('p','t')")
        if bad in ('background','half','live','other'):
            db.execute("INSERT INTO observations VALUES ('a',0,'g',?,?)",
                       ('[10,40,20,20]' if bad=='other' else ('[50,80,20,20]' if bad=='half' else '[52,80,20,20]'),
                        None if bad=='live' else 'visibility'))
        if bad=='stale':
            db.execute("UPDATE observations SET rejected=NULL")
        if bad=='crowded':
            for n in range(32):
                db.execute("INSERT INTO observations VALUES ('a',0,?,'[80,80,10,10]',NULL)",(str(n),))
        pair=[]
        split = bad in ('split','reset','retained')
        for i in range(2):
            r,d = sample(i)
            if i:
                d.update(reason='body_anchor_keypoint_rules',person=None,status='withheld',
                         attachment_blocker='no_eligible_core')
            r.update(scan='b' if i and split else 'a',cue=0 if split else i,selected=bad!='retained' or not i,
                     status=d['status'],person=d['person'],proof=d,face=None if i else 'f',
                     clock_origin=i if split and bad!='reset' else 0,
                     face_rejected=None if i or bad=='unbound' else 'visibility')
            change(r,frame_size=[100,100],mask_overlap_peak=0.,source_gap=False,
                   frame_signature=('80' if i and bad=='distance' else '20')*48)
            mask = np.zeros((100,100),dtype='uint8')
            mask[:,:60]=1
            if i and bad=='hole':
                mask[52:56,:]=0
            bounds=[0,0,100,100]
            points=[[-1,-1] for _ in range(17)]
            points[3],points[5],points[11],points[12]=[20,18],[25,37],[22,70],[45,70]
            if bad=='ear':
                points[3]=[73,15]
            if bad=='hip':
                points[12]=[90,75]
            indices=[3,5,11,12] if not i or bad!='side' else [4,5,11,12]
            r.update(geometry=json.dumps(dict(bounds=bounds,keypoints=points,pose_refinement=dict(
                bounds=bounds,mask_pixels=int(mask.sum()),mask_valid=True,mask_score=.9,
                separated=bool(i),support_indices=indices))))

            if not i:
                invalidate(r, 3, bad)
            if not (bad=='missing' and i):
                db.execute("INSERT INTO body_quality_masks VALUES (?,?)",
                           (r['id'],zlib.compress(np.packbits(mask).tobytes())))
            pair.append(r)
        a,b=pair
        if bad=='claimed':
            a['face_person']='confirmed'
        if bad=='repeat':
            change(a,pixel_digest=b['id'])
        if bad=='source':
            change(a,source_gap=True)
        if bad=='signal':
            b['proof']['contested_by']='other'
        if bad=='time':
            b['seconds']=5
        rival=dict(b,id='other',geometry='{}')
        rows=[b,rival] if bad in ('rival','gap') else [b]
        if split:
            frags=[(dict(selected=r['selected'],total=1),[r],[]) for r in pair]
        else:
            frags=[(dict(selected=True,total=2),[a,*rows],[])]
        cfg=dict(defaults(),min_support=2,contact_birth_support=2,min_appearance_distance=0,
                 match_threshold=.36,cohesion_threshold=.315,ambiguity_margin=.01,scene_match_bonus=.09)
        def compare(r,refs):
            if rival['id'] in (r['id'],refs[0]['id']):
                return (.55 if bad=='rival' else .43,)
            return (.41 if bad=='weak' else .52,)
        scores=SimpleNamespace(compare_query=compare)
        result=list(plans(db,frags,cfg,scores,None,1 if bad=='budget' else 1000000))
        if bad in (None,'split','background'):
            p,=result
            assert p[3]=='mask_body_pair' and p[4]['profile_side']==5
            assert p[0]=={a['id'],b['id']} and p[1]=={'p'}
        else:
            assert not result
