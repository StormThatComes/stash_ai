from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.contact_face_evidence import VERSION
from stash_ai.recognition.foreground_identity import Scene
from stash_ai.recognition.foreground_partners import partners
from tests.test_foreground_identity import paired_turn, controls, change, sample


def context(items, split, **kw):
    def compare(row, witnesses):
        other, = witnesses
        return (row.get('scores', {}).get(other['id'], other.get('scores', {}).get(row['id'], .03)),)
    scores = SimpleNamespace(compare_query=compare, face_similarity=min)
    cfg = dict(defaults(), min_support=2, contact_birth_support=2, tracklet_matching=True,
               body_first_matching=True, match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01,
               min_appearance_distance=0, scene_match_bonus=.09)
    cfg.update(kw)
    for r, d in items:
        r.update(scan='left' if r['cue'] < split else 'right', proof=d, selected=True,
                 status=d['status'], person=d['person'])
    return Scene([r for r, d in items], {r['id']: d for r, d in items}, cfg, scores,
                 SimpleNamespace(allows=lambda *args: True, floor=.30), {})


@pytest.mark.parametrize('bad', [None, 'face', 'body', 'swap', 'duplicate', 'same', 'disabled', 'overlap'])
def test_partner_needs_two_modalities_and_separate_masks(bad):
    items = controls()
    if bad == 'face':
        items[2][0]['_face_vector'] = .32
    if bad == 'body':
        items[2][0]['scores']['b1'] = .35
    if bad == 'swap':
        items[1][0]['scores'] = dict(b0=.33)
    if bad == 'duplicate':
        change(items[0][0], pixel_digest='r1')
    if bad == 'overlap':
        change(items[0][0], mask_overlap_peak=.1)
    result = list(partners(context(items, 2 if bad == 'same' else 1, turn_recovery=bad != 'disabled')))
    if bad:
        assert not result
    else:
        (reason, pairs, proof), = result
        assert reason == 'mask_partner_return' and proof['face'] == .52
        assert len({owner for owner, _ in pairs}) == 2


@pytest.mark.parametrize('bad', [None, 'swap', 'rival', 'camera', 'unverified', 'same', 'delay', 'reset', 'frozen_clock'])
def test_returning_partner_needs_distinct_independent_looks(bad):
    items = paired_turn()
    for r, d in items:
        change(r, frame_signature='20' * 48)
        if d['person'] == 'b':
            r.update(face='f' + r['id'], _face_vector=.6)
            change(r, contact_face_evidence=dict(version=VERSION, confirmed=bad != 'unverified', face=r['face']))
    if bad == 'swap':
        items[1][0]['scores']['b3'] = .3
    if bad == 'rival':
        items.append(sample(2, name='rival', person='third'))
        items[3][0]['scores']['rival'] = .62
    if bad == 'camera':
        change(items[0][0], frame_signature='90' * 48)
    if bad == 'delay':
        items[3][0]['seconds'] = 35
    if bad in ('reset', 'frozen_clock'):
        for r, _ in items:
            r.update(local_clock=True, seconds=float(r['cue'] % 2) if bad == 'reset' else 0.)
    results = list(partners(context(items, 4 if bad == 'same' else 2)))
    if bad not in (None, 'reset'):
        assert not results
    else:
        (reason, pairs, proof), = results
        assert reason == 'mask_partner_turn' and len(proof['witness_ids']) == 6
        assert pairs[1][0] == 'b'


@pytest.mark.parametrize('bad', [None, 'delay', 'camera', 'unrelated'])
def test_turn_with_a_single_cue_in_the_middle_needs_all_three_scans(bad):
    items = paired_turn()
    for r, d in items:
        change(r, frame_signature=('80' if bad == 'camera' and r['cue'] == 2 else '20') * 48)
        if d['person'] == 'b':
            r.update(face='f' + r['id'], _face_vector=.6)
            change(r, contact_face_evidence=dict(version=VERSION, confirmed=True, face=r['face']))
    scene = context(items, 2)
    items[2][0].update(scan='middle')
    if bad == 'delay':
        items[2][0]['seconds'] = 30.
    if bad == 'unrelated':
        items[3][0]['scores']['r2'] = .18
    assert bool(list(partners(scene))) == (bad is None)
