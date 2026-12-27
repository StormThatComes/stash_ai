"""The spatial veto alone must never create two people."""
from contextlib import closing
import json
import sqlite3
import zlib

import numpy as np
import pytest

from tests.test_foreground_identity import change, sample, trial


@pytest.mark.parametrize('bad', [
    None, 'reverse', 'claimed', 'foreign', 'repeat', 'rival', 'unmeasured', 'moved', 'gap', 'ambiguous',
    'contact', 'other_face', 'pose', 'budget', 'linked', 'nonfinite', 'support', 'disabled', 'occupied', 'present', 'weak_present', 'overlap', 'overlap_reverse',
])
def test_recover_two_occupants_only_with_independent_person_evidence(bad):
    record = dict(scope='test', namespace='test', scene='1', input_sha='input')
    items = []
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB)')
        db.execute('CREATE TABLE observations(scan TEXT,cue INTEGER,id TEXT,geometry TEXT,rejected TEXT)')
        people = [(0, 'a', 10, 'p'), (0, 'x', 440, None),
                                     (1, 'b', 440, 'p'), (1, 'y', 10, None)]
        if bad in ('overlap', 'overlap_reverse'):
            people.extend([(1,'e',230,'q'),(2,'z',10,'q'),(2,'f',230,None)])
        for cue, name, x, owner in people:
            row, d = sample(cue, person=owner, name=name, score=.4)
            bounds = [x, 50, x+140, 450]
            shoulders = [[x+22, 185], [x+108, 187]]
            ref = dict(bounds=bounds, mask_valid=True, mask_pixels=48000, mask_score=.8,
                       support_indices=[3,4,5,6,11,12] if x == 10 else [5,6])
            pose = dict(bounds=bounds, pose_refinement=ref, keypoints=[[x+60,85]]*5 + shoulders)
            if name == 'x' and bad in ('pose', 'nonfinite'):
                shoulders[0][0] = x+130 if bad == 'pose' else float('nan')
            row.update(geometry=json.dumps(pose), scores={'x': .84} if name == 'b' else
                       {'y': .89} if name == 'a' else {})
            change(row, source_gap=bad == 'gap' and name == 'x', mask_overlap_peak=0.,
                   frame_signature='11'*48, view_shot=0)
            if name in ('e','z'):
                row['scores'] = {'f': .87} if name == 'e' else {'y': .91}
            if owner:
                row.update(face='f'+name, face_rejected='face_visibility_unmeasurable')
                d.update(reason='body_scene_core', role='anchor', status='accepted')
            else:
                d.update(reason='body_anchor_keypoint_rules', status='withheld')
            if name == 'x':
                if bad == 'claimed':
                    row['face_person'] = 'locked'
                if bad == 'repeat':
                    change(row, pixel_digest='b')
                if bad == 'rival':
                    row['scores']['y'] = .77
                if bad == 'contact':
                    change(row, mask_overlap_peak=.16)
                if bad == 'occupied':
                    d.update(person='other', status='accepted')
            bits = np.zeros((400,140), dtype='uint8')
            bits[:, :120] = 1
            if name == 'x' and bad == 'moved':
                bits = bits[:, ::-1]
                bits[:, 20:40] = 0
                bits[:, :20] = 1
            if name != 'x' or bad != 'unmeasured':
                db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                           (name, zlib.compress(np.packbits(bits).tobytes())))
            box = [x+40,70,50,68]
            if name == 'x' and bad == 'foreign':
                box[0] = x+111
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                       ('scene', cue, 'f'+name, json.dumps(box),
                        None if name == 'x' and bad == 'ambiguous' else 'face_visibility_unmeasurable'))
            if name == 'x' and bad == 'other_face':
                db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                           ('scene', cue, 'other', json.dumps(box), 'face_visibility_unmeasurable'))
            items.append((row, d))
        if bad == 'linked':
            row, d = sample(0, person=None, name='third', score=.1)
            row['face'] = 'fx'
            items.append((row,d))
        if bad in ('present', 'weak_present'):
            value = .99 if bad == 'present' else .2
            for i in (3,4):
                row, d = sample(i, person='other', name='old'+str(i), score=.1)
                row.update(scores={'a':value, 'y':value, 'old3':.98})
                d.update(reason='body_scene_core', role='anchor', status='accepted')
                items.append((row,d))
        if bad in ('reverse','overlap_reverse'):
            items.reverse()
        from stash_ai.recognition import foreground_positions
        record['occupant_pairs'] = foreground_positions.collect(
            db, [r for r, _ in items], 1 if bad == 'budget' else 2**21)
        result = trial(items, record=record, min_support=3 if bad == 'support' else 2,
                       scene_match_bonus=0 if bad == 'disabled' else .09)
    if bad in ('present','weak_present'):
        for k in ('old3','old4'):
            assert result.pop(k)['person'] == 'other'
    if bad not in (None, 'reverse', 'weak_present'):
        assert not any(d.get('reason') == 'mask_distinct_occupants' for d in result.values())
        return
    assert {d['reason'] for d in result.values()} == {'mask_distinct_occupants'}
    assert result['a']['person'] == result['y']['person'] != result['x']['person'] == result['b']['person']
    assert all(d['person'] and d['person'] != 'p' and d['reference_scope'] == 'scene'
               and d['status'] == 'accepted' and d['role'] == 'auxiliary' for d in result.values())
    assert result['a']['previous_attempts'][-1]['reason'] == 'conflicting_body_positions'

    from stash_ai.recognition.assignment_explanation import BODY_REASONS, foreground
    assert 'mask_distinct_occupants' in BODY_REASONS
    assert set(foreground(result['a'])['witness_ids']) == {'a', 'y'}
