"""Revisit an auxiliary-only retained scan without a bystander opening the gate."""
from contextlib import closing
import sqlite3
from types import SimpleNamespace

import pytest

from stash_ai.recognition import body_identity, body_guards, body_observations, masked_face_claims
from stash_ai.recognition import foreground_assignment, foreground_fragments, foreground_repetition
from tests.test_mask_repetition import group_data


def setup(db, monkeypatch):
    rows = group_data(db, None)
    db.execute("UPDATE observations SET scan='0',cue=2 WHERE scan='1' AND cue=0")
    db.execute("UPDATE observations SET cue=0 WHERE scan='1' AND cue=1")
    for i, row in enumerate(rows):
        if i < 3:
            row.update(scan='0', role='auxiliary', status='accepted', selected=False, clock_origin=0,
                       proof=dict(reason='mask_repeated_upper_body', reference_scope='scene',
                                  mask_fragment=dict(witness_ids=['r0','r1','r2'])))
        else:
            row.update(person='q', cue=0, clock_origin=3, role='auxiliary')
        row.pop('scene_offset', None)
    scans = [dict(id=str(i), total=3 if not i else 1, selected=True, clock_origin=i*3) for i in range(2)]
    settings = dict(body_identity.defaults(), contact_birth_support=2, min_support=2, min_appearance_distance=0,
                    match_threshold=.36, cohesion_threshold=.315, ambiguity_margin=.01, scene_match_bonus=.05)
    scores = SimpleNamespace(compare_query=lambda *args: (.8,), face_similarity=lambda *args: .6)
    guard = SimpleNamespace(floor=.3, allows=lambda *args: True, grouping={})
    monkeypatch.setattr(foreground_fragments, 'cost', lambda group: 5000)
    monkeypatch.setattr(body_identity, 'Scores', lambda cfg: scores)
    monkeypatch.setattr(body_guards, 'FaceGuard', lambda *args, **kw: guard)
    monkeypatch.setattr(body_observations, 'contract', lambda cfg: 'c')
    monkeypatch.setattr(masked_face_claims, 'reservations', lambda *args: ())
    monkeypatch.setattr(foreground_fragments, 'reservations', lambda *args: ())
    monkeypatch.setattr(foreground_fragments, 'writable', lambda *args: True)
    monkeypatch.setattr(foreground_repetition, 'writable', lambda *args: True)
    return rows, scans, settings, scores, guard


@pytest.mark.parametrize('which', ['0', '1'])
def test_retained_extension_does_not_depend_on_which_scan_arrives_last(monkeypatch, which):
    with closing(sqlite3.connect(':memory:')) as db:
        rows, scans, settings, _, _ = setup(db, monkeypatch)
        for r in rows:
            r['selected'] = r['scan'] == which
        for scan in scans:
            scan['selected'] = scan['id'] == which
        direct = set()
        assert list(foreground_assignment.nominate(db, scans, rows, None, settings, 500_000,
                                                  body_only=direct)) == []
        assert direct == ({'1'} if which == '0' else {'0'})


def test_complete_repetition_reaches_the_full_extension_check(monkeypatch):
    with closing(sqlite3.connect(':memory:')) as db:
        rows, scans, settings, scores, guard = setup(db, monkeypatch)
        def snapshot(db, scan, *args, **kw):
            return [r for r in rows if r['scan'] == scan['id']]
        seen = []
        def check(db, scans, fragments, *_):
            seen.extend(foreground_repetition.plans(db, fragments, settings, scores, guard, 500_000))
            return []
        monkeypatch.setattr(foreground_fragments, 'proposals', check)
        monkeypatch.setattr(foreground_fragments, 'snapshot', snapshot)
        foreground_fragments.recover(db, scans, None, None, None, settings, scores, guard,
                                     500_000, 500_000, 10)
        assert len(seen) == 1
        ids, owners, updates, reason, proof = seen[0]
        assert ids == {'r0', 'r1', 'r2', 'r3'} and owners == {'p'}
        assert [(owner, r['id']) for owner, r in updates] == [('p', 'r3')]
        assert reason == 'mask_repeated_upper_body'
        assert len(proof['face_witness_ids']) == 3


@pytest.mark.parametrize('bad', ['id', 'owner', 'global', 'role', 'reason', 'clock', 'claimed', 'budget'])
def test_accepted_only_side_cannot_reopen_an_unrelated_group(monkeypatch, bad):
    with closing(sqlite3.connect(':memory:')) as db:
        rows, scans, settings, _, _ = setup(db, monkeypatch)
        scans[1]['selected'] = False
        for row in rows:
            row['selected'] = row['scan'] == '0'
        r = rows[0]
        if bad == 'id':
            r['proof']['mask_fragment']['witness_ids'].append('other')
        if bad == 'owner':
            r['person'] = 'another'
        if bad == 'global':
            r['proof']['global_merge'] = True
        if bad == 'role':
            r['role'] = 'anchor'
        if bad == 'reason':
            r['proof']['reason'] = 'mask_shoulder_support'
        if bad == 'clock':
            scans[1]['clock_origin'] = 0
        if bad == 'claimed':
            rows[3]['face_person'] = 'other'
        direct = set()
        assert list(foreground_assignment.nominate(db, scans, rows, None, settings,
                                                  1 if bad == 'budget' else 500_000,
                                                  body_only=direct)) == []
        assert not direct
