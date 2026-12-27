"""Partial bodies need direct bitmap evidence in both views."""
import json
import sqlite3
import zlib
from contextlib import closing

import numpy as np
import pytest

from tests.test_foreground_identity import change, sample, trial


@pytest.mark.parametrize('bad',[None,'overlap','peer','clock','missing','weak','single','face',
                                 'pixels','foreign','duplicate','occupied','rival','budget','support','head'])
def test_torso_pair_cannot_borrow_a_nearby_face_or_drop_a_rival(bad):
    from stash_ai.recognition.foreground_torso_pixels import collect
    items, regions = [], {}
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB)')
        for i in range(2):
            r,d = sample(i, score=.63)
            if not i:
                d.update(person=None, status='withheld', reason='body_anchor_keypoint_rules')
            mask = np.zeros((80,80),dtype='uint8')
            mask[:,40 if i and bad=='pixels' else 0:80 if i and bad=='pixels' else 40] = 1
            g = dict(bounds=[0,0,80,80],pose_refinement=dict(bounds=[0,0,80,80],
                     support_indices=[5,6,11,12],mask_valid=True,mask_pixels=3200,mask_score=.94))
            r['geometry'] = json.dumps(g)
            change(r, mask_overlap_peak=0.,frame_size=[120,120],unverified_box_peak=.04,
                   frame_signature='24'*48, view_shot=0,transition_verified=bool(i))
            regions[i] = [[80,80,96,96]]
            if i or bad != 'missing':
                db.execute("INSERT INTO body_quality_masks VALUES (?,?)",
                           (r['id'],zlib.compress(np.packbits(mask).tobytes())))
            items.append((r,d))
            if bad != 'single':
                items.append(sample(i,person='q',name='q'+str(i),score=.1))
        a,b = [r for r,d in items if r['id'].startswith('r')]
        if bad == 'overlap':
            change(a,mask_overlap_peak=.01)
        if bad == 'peer':
            change(a,unverified_box_peak=.45)
        if bad == 'clock':
            change(b,transition_verified=False)
        if bad == 'weak':
            a['score'] = .41
        if bad == 'face':
            a['face'] = 'another'
        if bad == 'foreign':
            regions[1] = [[15,15,32,32]]
        if bad == 'duplicate':
            change(b,pixel_digest='r0')
        if bad == 'head':
            change(b,contact_review=dict(signals=['extra_head']))
        if bad == 'rival':
            a.update(scores=dict(q1=.62))
        pixels = collect(db,[r for r,d in items],regions,1 if bad == 'budget' else 1_000_000)
        record = dict(torso_pixels=pixels, masked_face_claims=[(0,'p','f')] if bad == 'occupied' else [])
        result = trial(items,record=record, min_support=3 if bad=='support' else 2)
        if bad:
            assert result['r0']['status'] != 'accepted'
        else:
            assert result['r0']['person'] == result['r1']['person'] == 'p'
            for oid in ('r0','r1'):
                assert result[oid]['reason'] == 'mask_torso_pixels'
                assert result[oid]['reference_scope'] == 'scene'
            assert result['q0']['person'] == result['q1']['person'] == 'q'
