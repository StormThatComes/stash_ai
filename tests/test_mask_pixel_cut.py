"""Preserve original cue addresses and enforce writable boundaries on pixel evidence."""
from contextlib import closing
import sqlite3
from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_fragments import context_for
from tests.test_mask_pair_pixels import retained_pair


@pytest.mark.parametrize('bad',[None,'reversed','duplicate','frozen','clock','late','extra','missing','budget',
                                'long','published','ambiguous','stale','different','alias'])
def test_masks_are_compared_at_original_coordinates_across_cuts(bad):
    from stash_ai.recognition.foreground_pixel_cut import matches
    from tests.test_foreground_identity import change
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript("""
        CREATE TABLE observations(scan,cue,geometry);
        INSERT INTO observations VALUES ('a',0,'[10,10,20,20]'),('b',0,'[10,10,20,20]');
        CREATE TABLE people(id,performer);
        INSERT INTO people VALUES ('p',NULL),('q',NULL);
        CREATE TABLE identity_merges(source,target);
        CREATE TABLE members(person);
        CREATE TABLE body_members(person,observation);
        CREATE TABLE body_observations(id,scan);
        """)
        items, _ = retained_pair(db, 'missing' if bad=='missing' else None)
        groups = []
        for i,(r,d) in enumerate(items):
            owner = 'q' if i else 'p'
            key = 'b' if i else 'a'
            d.update(person=owner)
            r.update(scan=key,cue=0,person=owner,proof=d,status=d['status'],selected=i or bad!='frozen',
                     clock_origin=0 if bad=='clock' else i)
            groups.append((dict(id=key,total=1),[r],[]))
        a,b = [r for r,d in items]
        if bad == 'duplicate':
            change(b,pixel_digest=a['id'])
        if bad == 'late':
            b['seconds'] = 8.
        if bad == 'different':
            change(b,frame_size=[800,600])
        if bad == 'extra':
            db.execute("INSERT INTO observations VALUES ('b',0,'[32,32,20,20]')")
        if bad == 'published':
            db.execute("UPDATE people SET performer='linked' WHERE id='p'")
        if bad == 'alias':
            db.execute("INSERT INTO identity_merges VALUES ('p','t')")
        if bad == 'stale':
            b.update(face_person='wrong')
        if bad == 'ambiguous':
            a['proof']['contested_by'] = 'x'
        cfg = dict(defaults(), min_support=3 if bad=='long' else 2, contact_birth_support=2,
                   min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.315,
                   ambiguity_margin=.01, scene_match_bonus=.09)
        scores = SimpleNamespace(compare_query=lambda a,b:(.72,.72))
        scene,left,right = context_for(groups,cfg,scores,SimpleNamespace())
        if bad == 'reversed':
            left,right = right,left
        before = db.total_changes
        got = list(matches(db,scene,left,right,1 if bad=='budget' else 1_000_000))
        assert db.total_changes == before
        if bad in (None,'reversed'):
            (reason, assignment, proof), = got
            assert proof['iou'] == 1 and reason == 'mask_pixel_return'
            assert len(assignment[0][1]) == 2
        else:
            assert got == []
