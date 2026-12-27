"""Measure retained bitmap agreement independently of face admission."""
import json
import sqlite3
import zlib
from contextlib import closing

import numpy as np
import pytest

from stash_ai.recognition.contact_face_evidence import VERSION
from tests.test_foreground_identity import change, sample, trial


def retained_pair(db, bad=None):
    db.execute('CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB)')
    items = [sample(i,score=.72) for i in range(2)]
    regions = {}
    for i,(r,d) in enumerate(items):
        box = [0,0,100,100]
        mask = np.zeros((100,100),dtype='uint8')
        mask[:,:70] = 1
        if bad == 'pixels' and i:
            mask = mask[:,::-1]
        if bad == 'hole' and i:
            mask[10:30,10:30] = 0
        data = zlib.compress(np.packbits(mask).tobytes())
        if bad == 'corrupt' and i:
            data = b'bad'
        if not (bad == 'missing' and i):
            db.execute("INSERT INTO body_quality_masks VALUES (?,?)",(r['id'],data))
        pose = dict(bounds=box, keypoints=[[21,21],[14,15],[25,15]],
                    pose_refinement=dict(bounds=box,mask_score=.94,mask_valid=True,separated=True,
                                         mask_pixels=int(mask.sum()),support_indices=[0,1,2,3,5,6,11]))
        if bad == 'outside' and i:
            pose['keypoints'] = [[87,90]]*3
        r.update(geometry=json.dumps(pose), linked_geometry=json.dumps([10,10,20,20]),face='f'+str(i),
                 face_rejected='visibility' if i else None)
        if not i:
            r.update(_face_vector=.6)
            change(r, contact_face_evidence=dict(version=VERSION,face=r['face'],confirmed=bad != 'link',
                                                  reason='same_frame_head_torso'))
        change(r, frame_size=[120,120], mask_overlap_peak=None, box_overlap=.45, overlap=.45,
               unverified_box_peak=.45, source_gap=False)
        regions[i] = [[10,10,30,30]]
    if bad == 'other':
        regions[0].append([32,32,55,55])
    return items, regions


@pytest.mark.parametrize('bad',[None,'missing','corrupt','pixels','outside','hole','other','budget','link',
                                 'repeated','duplicate','weak','blocked','rival','disabled'])
def test_local_support_does_not_promote_the_rejected_face(bad):
    from stash_ai.recognition.foreground_pair_pixels import collect
    with closing(sqlite3.connect(':memory:')) as db:
        items,regions = retained_pair(db,bad)
        r = items[1][0]
        if bad == 'duplicate':
            change(r,pixel_digest='r0')
        if bad == 'repeated':
            r['seconds'] = 0.
        if bad == 'weak':
            r['score'] = .40
        if bad == 'blocked':
            r['face_person'] = 'other'
        if bad == 'rival':
            items.append(sample(1, name='rival', person='q',score=.71))
        pixels = collect(db,[a for a,d in items],regions,1 if bad=='budget' else 1_000_000)
        result = trial(items,record=dict(pair_pixels=pixels),contact_birth_support=3 if bad=='disabled' else 2)
        for oid in ('r0','r1'):
            if bad:
                assert result[oid]['status'] != 'accepted'
            else:
                assert result[oid]['reason'] == 'mask_pixel_pair'
                assert result[oid]['reference_scope'] == 'scene'
                assert result[oid]['mask_pixels_pair']['iou'] == 1.
                assert result[oid]['role'] == 'auxiliary'
        assert r['face_rejected'] == 'visibility'
