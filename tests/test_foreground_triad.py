import json

import pytest

from tests.test_foreground_identity import sample, change
from tests.test_foreground_partners import context


@pytest.mark.parametrize('bad', [None, 'middle', 'duplicate', 'weak', 'gap', 'different',
                                  'rival', 'clipped', 'incomplete', 'unconfirmed', 'face', 'no_clock'])
def test_partial_local_match_needs_a_full_independent_triad(bad):
    from stash_ai.recognition.foreground_triad import triads
    items = [sample(i) for i in range(3)]
    for i, (row, d) in enumerate(items):
        pose = json.loads(row['geometry'])
        pose['pose_refinement']['support_indices'] = [0, 1, 2, 3, 5, 6, 11]
        row.update(geometry=json.dumps(pose), seconds=1. + 4*i)
        change(row, source_gap=False, border_edges=0, mask_overlap_peak=0.,
               frame_signature='25'*48)
        pending = i == (1 if bad == 'middle' else 2) or (i == 0 and bad == 'unconfirmed')
        d.update(person='p'+str(i) if pending else 'known', reason='body_scene_core',
                 status='provisional' if pending else 'accepted', role='anchor')
    items[0][0]['scores'] = dict(r1=.43, r2=.53)
    last = items[2][0]
    last['scores'] = dict(r1=.30 if bad == 'weak' else .33)
    if bad == 'gap':
        last['seconds'] = 40.
    if bad == 'duplicate':
        change(last, pixel_digest='r0')
    if bad == 'different':
        change(last, frame_size=[800, 600])
    if bad == 'rival':
        items.append(sample(1, name='alternative', person='another'))
        last['scores']['alternative'] = .32
    if bad == 'clipped':
        change(last, border_edges=2)
    if bad == 'incomplete':
        change(last, contact_review={})
    if bad == 'face':
        last['face_person'] = 'another'
    if bad == 'no_clock':
        last['clock_origin'] = items[0][0]['clock_origin'] = 0.
    scene = context(items, 1 if bad == 'middle' else 2)
    plans = list(triads(scene))
    assert bool(plans) == (bad in (None, 'middle'))
    if plans:
        assert plans[0][1][0][0] == 'known'
        assert len(plans[0][2]['witness_ids']) == 3
