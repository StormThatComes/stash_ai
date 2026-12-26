import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
import zlib

import pytest

from stash_ai.recognition import foreground_edges as edges
from stash_ai.recognition.foreground_identity import Scene
from tests.test_foreground_identity import change, sample
from tests.test_foreground_scenes import configured_cohort


@pytest.mark.parametrize('bad', [None, 'inside', 'missing', 'invalid', 'size', 'no_budget', 'small'])
def test_boundary_face_is_checked_against_actual_mask_pixels(bad):
    row, _ = sample(0)
    bounds = [80, 90, 144, 154]
    ref = dict(bounds=bounds, mask_pixels=100 if bad == 'size' else 2048)
    row['geometry'] = json.dumps(dict(bounds=bounds, pose_refinement=ref))
    face = dict(geometry=json.dumps([85, 115 if bad == 'inside' else 122, 12 if bad == 'small' else 25, 30]))
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE body_quality_masks (observation TEXT,mask BLOB)')
        if bad != 'missing':
            data = zlib.compress(b'\xff' * 256 + b'\x00' * 256)
            db.execute("INSERT INTO body_quality_masks VALUES ('r0',?)", (data[:4] if bad == 'invalid' else data,))
        assert edges.outside(db, row, face, 1 if bad == 'no_budget' else 16384, 0.) == (bad is None)


@pytest.mark.parametrize('bad', [None, 'peer', 'unknown', 'occluded', 'collision', 'overlap'])
def test_absent_overlap_is_safe_only_for_a_measured_single_subject(bad):
    row, _ = sample(0)
    review = dict(overlap='none', signals=[], peers=dict(total=0))
    if bad == 'unknown':
        review.clear()
    if bad == 'occluded':
        review.update(signals=['extra_head'])
    change(row, box_overlap=.1 if bad == 'collision' else 0., detected_people=2 if bad == 'peer' else 1,
           contact_review=review, mask_overlap_peak=.8 if bad == 'overlap' else None)
    assert edges.isolated(row) == (bad is None)


@pytest.mark.parametrize('bad', [None, 'turn', 'weak', 'time', 'duplicate', 'chaining', 'anchor',
                                 'unconfirmed', 'context', 'control', 'partial', 'frozen', 'replay'])
def test_endpoints_require_complete_tracks_and_separate_context(tmp_path, monkeypatch, bad):
    cfg = configured_cohort(tmp_path)
    settings = dict(cfg.data['sapiensid']['identities'], scene_match_bonus=.09)
    rows = []
    for i in range(4):
        r, d = sample(i, person='known' if i else None)
        pose = json.loads(r['geometry'])
        pose['pose_refinement']['separated'] = True
        pose['pose_refinement']['support_indices'].append(12)
        r.update(geometry=json.dumps(pose), face=None, scan='a' if not i else 'b',
                 selected=i != 0 or bad not in ('frozen', 'replay'), scene_offset=int(i > 0))
        change(r, frame_signature='30' * 48, mask_overlap_peak=0.)
        d.update(status='accepted' if i else 'withheld', role='anchor' if i in (2, 3) else 'auxiliary',
                 reason='body_scene_core' if i in (2, 3) else 'body_core_attachment' if i else 'body_anchor_keypoint_rules')
        if bad in ('turn', 'control') and i:
            d.update(reason='mask_pair_turn', role='auxiliary',
                     mask_turn=dict(witness_ids=list('ab' if bad == 'control' else 'abcd')))
        r.update(d, proof=d)
        rows.append(r)
    if bad == 'weak':
        rows[0]['score'] = .38
    if bad == 'time':
        rows[0]['seconds'] = -5.
    if bad == 'duplicate':
        change(rows[0], pixel_digest='r3')
    if bad == 'chaining':
        rows[3]['proof'].update(reason='mask_edge_support')
    if bad == 'anchor':
        rows[2]['role'] = 'auxiliary'
    if bad == 'unconfirmed':
        rows[2]['status'] = 'provisional'
    scores = SimpleNamespace(compare_query=lambda r, bank: (min(r['score'], bank[0]['score']),))
    scene = Scene(rows, {r['id']: r['proof'] for r in rows}, settings, scores,
                  SimpleNamespace(allows=lambda *args: True), {})
    monkeypatch.setattr(edges, 'control', lambda *args: None if bad == 'context' else {'face': .65})
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE scans(id TEXT,total INTEGER)')
        db.execute("INSERT INTO scans VALUES ('a',?)", (2 if bad == 'partial' else 1,))
        found = list(edges.extensions(db, scene, rows[:1], rows[1:], cfg, 100000, frozen=bad == 'replay'))
    assert bool(found) == (bad in (None, 'turn', 'replay'))
    if found:
        assert found[0][2]['witness_ids'] == ['r1', 'r2', 'r3']
    assert rows[0]['status'] == 'withheld'


@pytest.mark.parametrize('bad', [None, 'rival', 'weak', 'repeat', 'occupied', 'unrelated', 'different',
                                 'unlinked', 'target', 'offset'])
def test_boundary_face_controls_cannot_vote_for_the_target_body(monkeypatch, bad):
    q = dict(scan='q', seconds=1., cue=0)
    near = dict(scan='n', seconds=2., cue=1, scene_offset=1, person='group')
    first = dict(id='a', scan='q', cue=0, seconds=1., person=None, quality='{}', _face_vector=1)
    last = dict(id='b', scan='n', cue=0, seconds=2., person='known', quality='{}', _face_vector=2)
    if bad == 'different':
        first['person'] = 'another'
    if bad == 'target':
        near['person'] = 'known'
    if bad == 'repeat':
        first['quality'] = last['quality'] = json.dumps(dict(evidence_pixel_sha256='0' * 64))
    if bad == 'offset':
        last['cue'] = 1
    bank = {'a': first, 'b': last}
    if bad == 'rival':
        bank['c'] = dict(first, id='c')
    control = dict(face='b' if bad != 'unlinked' else 'other', face_person='known')
    if bad == 'unrelated':
        last['person'] = None
    scene = SimpleNamespace(by_cue={0: [q], 1: [near, control]}, guard=SimpleNamespace(floor=.3),
                            scores=SimpleNamespace(face_similarity=lambda *args: .32 if bad == 'weak' else .5),
                            margin=.03)
    monkeypatch.setattr(edges, 'anchors', lambda *args: bank)
    monkeypatch.setattr(edges, 'outside', lambda *args: bad != 'occupied')
    assert bool(edges.control(None, scene, q, near, None, 8192)) == (bad is None)
