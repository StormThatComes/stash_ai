"""Partial, headless subjects seen in independent VTT shots."""
from contextlib import closing
import json
import sqlite3
import zlib

import numpy as np
import pytest

from tests.test_foreground_identity import sample, trial, change


def run(bad=None, reverse=False):
    items = []
    record = dict(scope='unit', namespace='env', scene='1', input_sha='input')
    regions = {}
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB)')
        for i in [0,2]:
            r, d = sample(i, score=.51, person=None)
            d.update(status='withheld', reason='body_anchor_keypoint_rules', attachment_blocker='no_eligible_core')
            r['seconds'] = i*29.
            bounds = [80*i,10,80*i+80,110]
            mask = np.ones((100,80), dtype=np.uint8)
            if i and bad=='gap':
                mask[31:36] = 0
            points = [[-1,-1]] * 17
            for j,x,y in [(5,30,20),(11,30,60),(12,50,60),(13,31,96),(14,51,96)]:
                points[j] = [80*i+x,y]
            pose = dict(bounds=bounds, mask_valid=True, mask_pixels=int(mask.sum()),
                        mask_score=.9, support_indices=[5,11,12], separated=bool(i))
            geom = dict(bounds=bounds, pose_refinement=pose, keypoints=points)
            if i and bad=='knee':
                points[13] = [-1,-1]
            if i and bad=='conflict':
                pose['point_exclusions'] = dict(near_peer=1 << 11)
            if i and bad=='head':
                pose['support_indices'].append(1)
            if i and bad=='corrupt':
                pose['mask_pixels'] -= 1
            r['geometry'] = json.dumps(geom)
            change(r, source_gap=False, frame_size=[250,120], mask_overlap_peak=0.,
                   view_shot=i, detected_keypoints=7)
            if not (i and bad=='absent'):
                db.execute('INSERT INTO body_quality_masks VALUES(?,?)',
                           (r['id'], zlib.compress(np.packbits(mask).tobytes())))
            items.extend([(r,d),sample(i, name=f'p{i}', person='other', score=.10)])
        last, decision = items[2]
        if bad=='pixel':
            change(last, pixel_digest='r0')
        if bad=='time':
            last['seconds'] = 0.
        if bad=='owner':
            last['face_person'] = 'occupied'
        if bad=='face':
            regions[2] = [[200,30,210,40]]
        if bad=='rival':
            last.update(scores={'p0':.45})
        if bad=='score':
            last.update(score=.48)
        if bad=='query':
            change(last, query_only=True)
        if bad=='tie':
            items.append(sample(1, name='extra', score=.51))
        if bad=='masked':
            change(last, mask_overlap_peak=.1)
        if bad=='stronger':
            decision.update(status='accepted', person='linked', reason='body_scene_core')
        from stash_ai.recognition.foreground_torso_pixels import partial_torsos
        record['partial_torsos'] = partial_torsos(db, [r for r,d in items], regions,
                                                   1 if bad=='budget' else 1_000_000)
        return trial(items[::-1] if reverse else items, record=record, min_support=3 if bad=='support' else 2)


def test_confirm_two_exclusive_partial_torsos_across_shots_without_spatial_continuity():
    a, b = run(), run(reverse=True)
    assert a['r0']['person'] and a['r0']['person'] == a['r2']['person'] == b['r0']['person']
    for i in ('r0','r2'):
        d = a[i]
        assert d['reason']=='mask_pair_evidence' and d['mask_pair']['partial_torsos']
        assert d['status']=='accepted' and d['role']=='auxiliary' and d['reference_scope']=='scene'
        assert d['previous_attempts'][-1]['reason']=='body_anchor_keypoint_rules'


@pytest.mark.parametrize('bad', ['gap','knee','conflict','head','corrupt','absent','pixel','time',
                                 'owner','face','rival','score','query','masked','support','tie',
                                 'stronger','budget'])
def test_partial_pair_requires_two_independent_unclaimed_masks_with_no_competition(bad):
    assert run(bad)['r0']['status'] == 'withheld'
