"""Camera, face and body controls must survive the cut together."""
from types import SimpleNamespace

import pytest

from stash_ai.recognition.body_identity import defaults
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_identity import change, obscured_pair


@pytest.mark.parametrize('bad', [None,'control','triple','missing','clock','signature','overlap','rival',
                                 'duplicate','different','face','owner','frozen','reserved','interior'])
def test_occlusion_path_rechecks_transition_at_a_real_scan_boundary(bad):
    from stash_ai.recognition.foreground_occluded import cut_paths
    items = obscured_pair()
    cut = 1 if bad == 'control' else 2
    for row,d in items:
        i = row['cue']
        scan = str(i) if bad == 'triple' else str(int(i >= cut))
        row.update(scan=scan, person=d['person'], selected=True, proof=d)
        if i >= cut and row['id'].startswith('b') and bad != 'control':
            d['person'] = row['person'] = 'another'
        change(row, frame_signature='20'*48, transition_verified=bool(i) and i != cut)
    last = items[-1][0]
    if bad == 'clock':
        last['seconds'] = 1.
    if bad == 'signature':
        change(last, frame_signature='80'*48)
    if bad == 'missing':
        change(last, frame_signature=None)
    if bad == 'overlap':
        change(last, mask_overlap_peak=.1)
    if bad == 'rival':
        last['scores']['r1'] = .8
    if bad == 'duplicate':
        change(last, pixel_digest='b1')
    if bad == 'different':
        change(last, view_shot=1)
    if bad == 'face':
        last['_face_vector'] = .1
    if bad == 'owner':
        last.update(face_person='occupied')
    if bad == 'frozen':
        last['selected'] = False
    if bad == 'interior':
        change(items[2][0], transition_verified=False)
    cfg = dict(defaults(), min_support=2, contact_birth_support=2,
               min_appearance_distance=0, match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01)
    def score(a, bank):
        b, = bank
        return (max(a['scores'].get(b['id'],.1), b['scores'].get(a['id'],.1)),) * 2
    scores = SimpleNamespace(compare_query=score, face_similarity=min)
    record = dict(masked_face_claims=[(2,'other','f')]) if bad == 'reserved' else {}
    scene = Scene([r for r,d in items], {r['id']:d for r,d in items}, cfg, scores,
                  SimpleNamespace(floor=.3, allows=lambda *args:True),record)
    results = list(cut_paths(scene))
    if bad in (None,'triple','control'):
        (owner, path, controls, proof), = results
        assert owner == 'other' and len(proof['witness_ids']) == 6
        assert [r['id'] for r in path[:2]] == ['r1','r2']
        assert [r['id'] for r in controls[:2]] == ['b1','b2']
    else:
        assert results == []
    assert all(d['status'] != 'accepted' for _,d in items)
