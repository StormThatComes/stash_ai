"""Two independent owners separated by an ordered VTT boundary."""
from types import SimpleNamespace
import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import Scene
from stash_ai.recognition.foreground_occluded import cut_plans
from tests.test_foreground_identity import change, sparse_pair


class Records:
    def execute(self, sql, args):
        if 'FROM scans' in sql:
            row = dict(scope='test', scene=args[0], namespace='ns', input_sha='input')
        elif 'SELECT 1 FROM people p' in sql:
            row = (1,)
        else:
            row = None
        return SimpleNamespace(fetchone=lambda: row)


@pytest.mark.parametrize('bad', [
    None, 'three', 'first', 'clock', 'time', 'missing', 'duplicate', 'frozen', 'rival',
    'reserved', 'conflict', 'attached', 'third', 'signature', 'foreign', 'min', 'guard',
])
def test_cut_requires_both_endpoints_and_the_entire_separate_torso_track(bad):
    items = sparse_pair()
    a, b, first, middle, last = [r for r, _ in items]
    for r, d in items:
        i = r['cue']
        cut = 1 if bad == 'first' else 2
        scan = str(i) if bad == 'three' else str(int(i >= cut))
        if i and d['person']:
            d['person'] = 'q'
        r.update(scan=scan, face_person=None, person=d['person'], selected=True, proof=d, status=d['status'],
                 clock_origin=0. if bad == 'clock' else float(i if bad == 'three' else cut if i >= cut else 0))
        change(r, frame_signature='30'*48)
    if bad == 'time':
        b['seconds'] = 1.
    if bad == 'missing':
        items.pop(3)
    if bad == 'duplicate':
        change(last, pixel_digest='b0')
    if bad == 'frozen':
        last['selected'] = False
    if bad == 'rival':
        a['scores']['b2'] = .49
    if bad == 'conflict':
        change(middle, mask_overlap_peak=.1)
    if bad == 'attached':
        b['face_person'] = 'occupied'
    if bad == 'third':
        change(middle, source_gap=True)
    if bad == 'signature':
        change(b, frame_signature='a0'*48)
    if bad == 'foreign':
        last['_face_vector'] = .6
    cfg = dict(defaults(), contact_birth_support=2, min_support=3 if bad == 'min' else 2,
               min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01)
    def score(x, bank):
        y, = bank
        return (x.get('scores', {}).get(y['id'], y.get('scores', {}).get(x['id'], .1)),) * 2
    record = dict(masked_face_claims=[(2, 'p', 'f')]) if bad == 'reserved' else {}
    scene = Scene([r for r, _ in items], {r['id']: d for r, d in items}, cfg,
                  SimpleNamespace(compare_query=score, face_similarity=min),
                  SimpleNamespace(floor=.3, allows=lambda *args: bad != 'guard'), record)
    result = list(cut_plans(Records(), scene))
    if bad in (None, 'three', 'first'):
        (ids, owners, updates, reason, proof), = result
        assert reason == 'mask_companion_return'
        assert len(owners) == 2 and 'p' in owners
        assert len(ids) == len(proof['witness_ids']) == 5
        assert {r['id']: p for p, r in updates} == {
            'r0': 'p', 'r2': 'p', 'b0': proof['companion_id'], 'b1': proof['companion_id']}
    else:
        assert not result
    assert all(d['status'] != 'accepted' for _, d in items)
