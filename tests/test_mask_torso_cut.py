"""Partial torso return requires two valid bitmaps and independent appearances."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tests.helpers.mask_point import invalidate

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_fragments import context_for
from stash_ai.recognition.foreground_pixel_cut import matches
from tests.test_mask_pair_pixels import retained_pair


@pytest.mark.parametrize('bad', [None,'repeat','rival','weak','gap','face','foreign','missing','budget',
                                 'stale','clock','wrong','frozen','pixel','alias','distance','contact',
                                'conflicted','borrowed','hidden','withheld'])
def test_return_of_separated_body(bad):
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript("""
        CREATE TABLE observations(scan,cue,id,geometry);
        INSERT INTO observations VALUES ('b',0,'f1','[10,10,20,20]');
        CREATE TABLE people(id,performer);
        INSERT INTO people VALUES ('q',NULL);
        CREATE TABLE identity_merges(source,target);
        CREATE TABLE members(person);
        CREATE TABLE body_members(person,observation);
        CREATE TABLE body_observations(id,scan);
        """)
        items, _ = retained_pair(db, 'missing' if bad=='missing' else None)
        groups = []
        for i,(r,d) in enumerate(items):
            owner = 'q' if i else None
            key = 'b' if i else 'a'
            d.update(person=owner, role='anchor' if i else 'auxiliary',
                     status='provisional' if i else 'withheld', independent_support=1,
                     reason='body_scene_core' if i else 'body_anchor_keypoint_rules')
            r.update(scan=key,cue=0,person=owner,proof=d,status=d['status'],selected=i or bad!='frozen',
                     clock_origin=0 if bad=='clock' else i,_face_vector=None,face='f1' if i else None)
            p = json.loads(r['geometry'])
            p['pose_refinement'].update(support_indices=([1,5,11,12] if i else [5,11,12]))
            p['keypoints'] += [[20,45]]*8+[[25,78],[47,78]]
            if bad == 'pixel' and not i:
                p['keypoints'][5] = [80,41]
            r['geometry'] = json.dumps(p)

            if not i:
                invalidate(r, 11, bad)
            groups.append((dict(id=key,total=1),[r],[]))
        a,b = [r for r,d in items]
        if bad=='repeat':
            from tests.test_foreground_identity import change
            change(a,pixel_digest=b['id'])
        if bad=='gap':
            b['seconds'] = 5.
        if bad=='face':
            b['face_rejected'] = None
        if bad=='wrong':
            b['proof']['independent_support'] = 2
        if bad=='alias':
            db.execute("INSERT INTO identity_merges VALUES ('q','t')")
        if bad=='stale':
            b.update(face_person='other')
        if bad=='foreign':
            db.execute("INSERT INTO observations VALUES ('a',0,'f2','[30,30,20,20]')")
        if bad=='rival':
            groups[0][1].append(dict(a,id='competitor'))
        if bad=='contact':
            a['proof']['contested_by'] = 'another'
        if bad=='distance':
            b['seconds'] = .01
        cfg = dict(defaults(), min_support=2, contact_birth_support=2,
                   min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.315,
                   ambiguity_margin=.01, scene_match_bonus=.09)
        scores = SimpleNamespace(compare_query=lambda a,b:(.39 if bad=='weak' else .72,))
        scene,left,right = context_for(groups,cfg,scores,SimpleNamespace())
        got = list(matches(db,scene,left,right,1 if bad=='budget' else 1_000_000))
        if not bad:
            (reason, assignment, proof), = got
            assert assignment[0][0]=='q' and reason=='mask_pixel_return'
            assert proof['witness_ids']==[a['id'],b['id']]
        else:
            assert got == []
