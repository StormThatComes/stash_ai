"""Partial heads need independent, uncontested support before a body can return."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_identity import change, sample


def group_data(db, bad):
    db.execute('CREATE TABLE body_quality_masks(observation TEXT PRIMARY KEY,mask BLOB)')
    db.execute('CREATE TABLE observations(scan TEXT,cue INTEGER,geometry TEXT)')
    group = []
    for i in range(4):
        row, decision = sample(i)
        cut = i >= 2
        face = f'f{i}'
        row.update(face=face, linked_geometry='[5, 5, 15, 15]', _face_vector=.6,
                   scan=str(int(cut)), status='provisional', proof=decision, person='p',
                   scene_offset=2 if cut else 0, selected=True, face_person=None,
                   clock_origin=0 if bad == 'clock' else int(cut)*2)
        clean = i == 1 and bad != 'no_clean'
        edge = dict(reason='peer_mask_contact', mask_available=True, competing_head=False,
                    landmark_contact=i == 3 or (i == 2 and bad == 'two_disputed'),
                    face_fraction=.1, pose_fraction=.05)
        if i == 2 and bad == 'rival_head':
            edge['competing_head'] = True
        checks = dict(head='confirmed', shoulders='confirmed', faces='confirmed', mask='confirmed')
        link = dict(face=face, version=VERSION, confirmed=clean, head_error=.04, head_points=[0, 1, 2],
                    reason='same_frame_upper_body' if clean else 'peer_mask_contact',
                    upper_body=dict(checks=checks, peers=[] if clean else [edge]))
        change(row, source_gap=False, mask_overlap_peak=.003, contact_face_evidence=link, frame_signature='20'*48)
        bits = np.zeros((60, 60), dtype='uint8')
        bits[:, :40] = 1
        if bad == 'overlap' and i == 2:
            bits[:, 23:] = 0
            bits[:, 43:] = 1
        bounds = [0, 0, 60, 60]
        ref = dict(bounds=bounds, mask_valid=True, mask_pixels=int(bits.sum()), support_indices=[0, 5, 6])
        row['geometry'] = json.dumps(dict(bounds=bounds, pose_refinement=ref))
        raw = zlib.compress(np.packbits(bits).tobytes())
        if bad != 'missing' or i != 2:
            db.execute('INSERT INTO body_quality_masks VALUES (?,?)', (row['id'], raw))
        def add(box):
            db.execute('INSERT INTO observations VALUES (?,?,?)', (row['scan'], i % 2, box))
        add(row['linked_geometry'])
        for _ in range(32 if bad == 'overflow' else 17):
            add('[70, 70, 10, 10]')
        if i == 1 and bad == 'other':
            add('[20, 20, 15, 15]')
        group.append(row)
    return group


@pytest.mark.parametrize('bad', [
    None, 'duplicate', 'repeat_face', 'shared_pixels', 'shared_unit', 'no_origin', 'overlap_clock', 'missing', 'overlap', 'no_clean', 'two_disputed', 'clock',
    'other', 'owner', 'rival_head', 'body', 'face', 'budget', 'overflow', 'guard', 'time', 'gap',
])
def test_three_independent_head_links_and_a_veto_only_face(bad):
    from stash_ai.recognition.foreground_repetition import verify
    with closing(sqlite3.connect(':memory:')) as db:
        group = group_data(db, bad)
        if bad == 'duplicate':
            change(group[2], pixel_digest='r0')
        if bad == 'repeat_face':
            group[2]['face'] = 'f0'
        if bad in ('shared_pixels', 'shared_unit'):
            for i in (0, 2):
                group[i]['face_quality'] = json.dumps({
                    'evidence_pixel_sha256': 'c'*64 if bad == 'shared_pixels' else str(i)*64,
                    'evidence_independence_unit': 'a'*64 if bad == 'shared_unit' else str(i+1)*64})
        if bad == 'no_origin':
            group[2]['clock_origin'] = None
        if bad == 'overlap_clock':
            group[2]['clock_origin'] = .5
        if bad == 'owner':
            group[1]['face_person'] = 'other'
        if bad == 'time':
            group[3]['seconds'] = 6.
        if bad == 'gap':
            change(group[2], source_gap=True)
        cfg = dict(defaults(), contact_birth_support=2, min_support=2, min_appearance_distance=0,
                   match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01, scene_match_bonus=.05)
        scores = SimpleNamespace(compare_query=lambda *args: (.4 if bad == 'body' else .8,),
                                 face_similarity=lambda *args: .4 if bad == 'face' else .6)
        guard = SimpleNamespace(floor=.3, allows=lambda *args: bad != 'guard')
        scene = Scene(group, {r['id']: r['proof'] for r in group}, cfg, scores, guard, {})
        proof = verify(db, scene, group, 1 if bad == 'budget' else 500_000)
        if bad:
            assert not proof
        else:
            assert proof['face_witness_ids'] == ['r0', 'r1', 'r2']
            assert len(proof['witness_ids']) == 4
            assert proof['mask_iou'] == proof['minimum_face_occupancy'] == 1
