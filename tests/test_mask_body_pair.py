"""A rejected face may disprove a mask without contributing an identity."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_identity import change, sample


@pytest.mark.parametrize('bad', [
    None, 'ordered', 'no_head', 'outside', 'foreign', 'competition', 'other', 'missing', 'size',
    'repeat', 'score', 'rival', 'support', 'claimed', 'regions', 'cut', 'pixels', 'budget', 'clock',
])
def test_two_masked_torsos_keep_rejected_faces_out_of_the_gallery(bad):
    from stash_ai.recognition.foreground_body_pair import verify

    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB)')
        db.execute('CREATE TABLE observations(scan TEXT,cue INTEGER,id TEXT,geometry TEXT,rejected TEXT)')
        pair = []
        for i in range(2):
            r, d = sample(i)
            off = i if bad in ('ordered', 'clock') else 0
            r.update(scan=str(off), selected=True, scene_offset=off, clock_origin=0 if bad == 'clock' else off,
                     status=d['status'], person=d['person'], proof=d, face_person=None)
            change(r, source_gap=False, mask_overlap_peak=.001, frame_signature='20'*48)
            mask = np.zeros((60,60), dtype='uint8')
            mask[:, :40] = 1
            if i and bad == 'pixels':
                mask = mask[:, ::-1]
            bounds = [0,0,60,60]
            ref = dict(bounds=bounds, mask_valid=True, mask_pixels=2400, mask_score=.8,
                       support_indices=[0,1,2,3,4,5,6,11,12])
            pose = dict(bounds=bounds, keypoints=[[42 if bad == 'outside' else 12, 12]]*5,
                        pose_refinement=ref)
            r['geometry'] = json.dumps(pose)
            if not (i and bad == 'missing'):
                db.execute('INSERT INTO body_quality_masks VALUES (?,?)',
                           (r['id'], zlib.compress(np.packbits(mask).tobytes())))
            if i and bad != 'no_head':
                db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                           (r['scan'], i-off, 'f', '[4,4,18,18]', None if bad == 'foreign' else 'visibility'))
                for _ in range(32 if bad == 'regions' else int(bad == 'other')):
                    db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',
                               (r['scan'], i-off, 'g', '[5,26,10,10]' if bad == 'other' else '[80,80,10,10]', 'small'))
            pair.append(r)
        if bad == 'competition':
            pair[0]['_face_vector'] = .7
        if bad == 'repeat':
            change(pair[0], pixel_digest='r1')
        if bad == 'size':
            change(pair[1], frame_size=[640,640])
        if bad == 'cut':
            change(pair[1], frame_signature='80'*48)
        if bad == 'claimed':
            pair[0]['face_person'] = 'occupied'
        cfg = dict(defaults(), contact_birth_support=2, min_support=3 if bad == 'support' else 2,
                   min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.315,
                   ambiguity_margin=.01, scene_match_bonus=.05)
        scores = SimpleNamespace(compare_query=lambda *args: (.68 if bad == 'score' else .8,))
        scene = Scene(pair, {r['id']: r['proof'] for r in pair}, cfg, scores, None, {})
        if bad == 'rival':
            scene.by_cue[1].append(sample(1, name='rival')[0])
        proof = verify(db, scene, pair, 1 if bad == 'budget' else 1_000_000)
        if bad in (None, 'ordered'):
            assert proof['rejected_head_regions'] == 1 and proof['mask_iou'] == 1
            assert 'face_score' not in proof
        else:
            assert not proof
        assert all(r['status'] == 'provisional' for r in pair)


@pytest.mark.parametrize('route', ['legacy', 'mask_body_pair', 'mask_shoulder_support',
                                   'mask_repeated_upper_body', 'mask_companion_return'])
def test_retained_nomination_simulates_both_scans_and_deduplicates_requests(monkeypatch, route):
    from stash_ai.recognition import foreground_assignment as assignment
    from stash_ai.recognition import foreground_body_pair, foreground_repetition
    from stash_ai.recognition import body_identity, body_guards, body_observations, masked_face_claims

    scans = [dict(id=str(i), selected=bool(i), total=1) for i in range(2)]
    rows = [dict(seconds=float(s['id']), scan=s['id'], id=s['id'], selected=s['selected'], status='provisional') for s in scans]
    monkeypatch.setattr(body_identity, 'Scores', lambda cfg: None)
    monkeypatch.setattr(body_guards, 'FaceGuard', lambda *args, **kw: None)
    monkeypatch.setattr(body_observations, 'contract', lambda cfg: 'c')
    monkeypatch.setattr(masked_face_claims, 'reservations', lambda *args: ())
    def nominate(db, fragments, *args):
        if all(scan['selected'] and group[0]['selected'] for scan, group, _ in fragments):
            yield {'0', '1'}, set(), [], route, {}
    monkeypatch.setattr(foreground_body_pair, 'plans', nominate)
    monkeypatch.setattr(foreground_repetition, 'plans', nominate)
    result = list(assignment.nominate(None, scans, rows, None, {'contact_max_cues': 1}, 10000))
    assert result == ['0']
    direct = set()
    regular = list(assignment.nominate(None, scans, rows, None, {'contact_max_cues': 1}, 10000, body_only=direct))
    assert regular == (['0'] if route == 'legacy' else [])
    assert direct == (set() if route == 'legacy' else {'0'})
    assert scans[0]['selected'] is rows[0]['selected'] is False
