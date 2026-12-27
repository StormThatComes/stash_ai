"""A cut may remove the local veto, never the need for reciprocal observations."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_fragments import context_for
from stash_ai.recognition.foreground_pixel_cut import matches
from tests.test_foreground_identity import sample, change


@pytest.mark.parametrize('bad', [
    None, 'reverse', 'unselected', 'alias', 'published', 'rival', 'missing', 'duplicate', 'clock',
    'gap', 'reset', 'uncertain', 'face', 'contested', 'claimed', 'budget', 'pixel', 'ambiguous', 'single',
])
def test_two_masked_people_with_one_recoverable_root_across_a_cut(bad):
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript("""
        CREATE TABLE observations(scan,cue,id,geometry,rejected);
        CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB);
        CREATE TABLE people(id,performer);
        INSERT INTO people VALUES ('p',NULL);
        CREATE TABLE identity_merges(source,target);
        CREATE TABLE members(person);
        CREATE TABLE body_members(person,observation);
        CREATE TABLE body_observations(id,scan);
        """)
        parts = [(dict(id=k,total=1),[],[]) for k in ('s','t')]
        for i, oid, x, reason in [
            (0,'a',10,'ambiguous_background_motion'), (0,'x',430,'body_anchor_keypoint_rules'),
            (1,'b',430,'body_scene_core'), (1,'y',10,'body_anchor_keypoint_rules'),
        ]:
            if bad == 'single' and oid == 'x':
                continue
            scan = parts[i][0]['id']
            row, d = sample(i, name=oid, person='p' if oid == 'b' else None)
            owner = d['person']
            d.update(reason=reason, role='anchor' if owner else 'auxiliary',
                     status='provisional' if owner else 'withheld', independent_support=1)
            row.update(scan=scan, cue=0, status=d['status'], person=owner, proof=d,
                       selected=bad != 'unselected' or not i, clock_origin=i, score=.4)
            change(row, source_gap=False, mask_overlap_peak=0., frame_signature='22'*48)
            if oid in ('a','b'):
                row.update(face='f'+oid, face_rejected='face_visibility_unmeasurable')
            bounds = [x, 50, x+140, 450]
            ref = dict(bounds=bounds, mask_valid=True, mask_pixels=48000, mask_score=.8,
                       support_indices=[3,4,5,6,11,12])
            pose = dict(bounds=bounds, keypoints=[[x+60,85]]*5 + [[x+22,185],[x+108,187]],
                        pose_refinement=ref)
            row['geometry'] = json.dumps(pose)
            if oid == 'x' and bad == 'duplicate':
                change(row,pixel_digest='b')
            if bad == 'clock':
                row['clock_origin'] = 0
            if i and bad == 'reset':
                row['clock_origin'] = None
            if i and bad == 'gap':
                row['seconds'] = 17
            if oid == 'a' and bad == 'uncertain':
                d.update(reason='incomplete_mask_singleton')
            if oid == 'y' and bad == 'face':
                row['_face_vector'] = .94
            if oid == 'x' and bad == 'contested':
                d.update(contested_by='u')
            if oid == 'a' and bad == 'claimed':
                row.update(face_person='u')
            bits = np.zeros((400,140), dtype='uint8')
            bits[:, :120] = 1
            if oid == 'x' and bad == 'pixel':
                bits[:,22],bits[:,139] = 0,1
            if oid != 'x' or bad != 'missing':
                db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                           (oid,zlib.compress(np.packbits(bits).tobytes())))
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                       (scan,0,'f'+oid,json.dumps([x+40,70,50,68]),
                        None if oid == 'x' and bad == 'ambiguous' else 'face_visibility_unmeasurable'))
            parts[i][1].append(row)
        if bad == 'published':
            db.execute("UPDATE people SET performer='linked' WHERE id='p'")
        if bad == 'alias':
            db.execute("INSERT INTO identity_merges VALUES ('p','t')")
        def compare(a, group):
            key = ''.join(sorted((a['id'], group[0]['id'])))
            v = {'ay':.89, 'bx':.85, 'ab':.8 if bad=='rival' else .4}.get(key,.4)
            return v,v
        cfg = dict(defaults(), min_support=2, contact_birth_support=2, min_appearance_distance=0,
                   match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01, scene_match_bonus=.09)
        scene, left, right = context_for(parts,cfg,SimpleNamespace(compare_query=compare),SimpleNamespace())
        if bad == 'reverse':
            left,right = right,left
        start = db.total_changes
        got = list(matches(db,scene,left,right,1 if bad=='budget' else 2**21))
        assert start == db.total_changes
        if bad not in (None,'reverse'):
            assert not got
            return
        (reason, groups, proof), = got
        assert reason == 'mask_occupant_return' and set(proof['witness_ids']) == set('abxy')
        assert {k: sorted(r['id'] for r in rr) for k,rr in groups} == {
            'p':['b','x'], proof['companion_id']:['a','y']}
