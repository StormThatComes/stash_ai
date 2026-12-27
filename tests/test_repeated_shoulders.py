"""Rejected face regions can veto a shoulder claim, but never vote."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import Scene
from stash_ai.recognition.foreground_repetition import verify
from tests.test_foreground_identity import change
from tests.test_mask_repetition import group_data


@pytest.mark.parametrize('bad', [
    None, 'peer', 'duplicate', 'missing', 'other', 'owner', 'guard', 'foreign', 'shared',
    'gap', 'ambiguous', 'two_faces', 'unmeasured', 'no_link', 'no_pixels',
    'off_mask', 'off_axis', 'too_weak', 'chain', 'unrelated', 'bad_clock',
])
def test_body_only_with_repeat_shoulders(bad):
    with closing(sqlite3.connect(':memory:')) as db:
        rows = group_data(db, bad)[:3]
        for i, row in enumerate(rows):
            pose = json.loads(row['geometry'])
            pts = [[0, 0]] * 5 + [[5, 28], [31, 28]]
            pose['keypoints'] = pts
            if i == 0:
                link = json.loads(row['quality'])['quality']['contact_face_evidence']
                link.update(reason='mask_upper_body_gap', confirmed=False)
                peers = [dict(reason='separated_peer_box', local_box_separated=True),
                         dict(reason='peer_mask_clear', mask_available=True, pose_fraction=0,
                              face_fraction=.2 if bad == 'peer' else 0)]
                link['upper_body'].update(peers=peers)
                link['upper_body']['checks']['mask'] = 'mask_upper_body_gap'
                if bad == 'no_link':
                    link['upper_body']['checks']['head'] = 'ambiguous'
                change(row, contact_face_evidence=link)
            else:
                change(row, contact_face_evidence=None)
                row.update(face_rejected='face_visibility_unmeasurable', _face_vector=None)
                if bad == 'off_mask':
                    pts[6] = [50, 28]
            if i == 2:
                if bad == 'off_axis':
                    pts[5] = [24, 28]
                if bad == 'foreign':
                    pose['pose_refinement']['foreign_prompt_hits'] = 1
                if bad == 'no_pixels':
                    pose.pop('keypoints')
                if bad == 'owner':
                    row['face_person'] = 'someone'
                if bad == 'duplicate':
                    change(row, pixel_digest='r0')
                if bad == 'shared':
                    row['face'] = rows[0]['face']
                if bad == 'gap':
                    change(row, source_gap=True)
                if bad == 'two_faces':
                    row['_face_vector'] = .8
                if bad == 'unmeasured':
                    row['face_rejected'] = None
                if bad == 'bad_clock':
                    row['clock_origin'] = 0
            row['geometry'] = json.dumps(pose)
        pair = {('r0', 'r1'): .76, ('r0', 'r2'): .54, ('r1', 'r2'): .61}
        if bad == 'too_weak':
            pair['r0', 'r1'] = .63
        if bad == 'chain':
            pair['r0', 'r2'] = .28
        def compare(a, refs):
            return pair[tuple(sorted([a['id'], refs[0]['id']]))],
        cfg = dict(defaults(), contact_birth_support=2, min_support=2, min_appearance_distance=0,
                   match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01, scene_match_bonus=.05)
        guard = SimpleNamespace(floor=.3, allows=lambda *args: bad != 'guard')
        scene = Scene(rows, {r['id']: r['proof'] for r in rows}, cfg, SimpleNamespace(compare_query=compare), guard, {})
        scene.rival = lambda a, b: .55 if bad == 'ambiguous' else .2
        if bad == 'unrelated':
            rows[1]['face_rejected'] = 'face_too_small'
        proof = verify(db, scene, rows, 500_000)
        if bad:
            assert not proof
        else:
            assert not proof['face_witness_ids']
            assert proof['witness_ids'] == ['r0', 'r1', 'r2']
            assert proof['mask_iou'] == 1
