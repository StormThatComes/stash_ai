"""One strict assignment may resolve a competing pair, never reuse its votes."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from stash_ai.recognition.clustering import Group, cluster_scene
from stash_ai.recognition.config import plain
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_clustering import scan, setup


def v(deg):
    t = math.radians(deg)
    return np.array([math.cos(t), math.sin(t), 0., 0.], dtype='float32')


def fixture(state, cfg, bad=None):
    sid, _ = scan(state, cfg, '1', [v(x) for x in (0, 68, 3, 70)], count=4)
    db = state.connection
    # Two distinct exposures, each containing both people. Crops of the
    # same sprite rectangle cannot independently resolve the veto.
    manifest = json.loads(db.execute('SELECT manifest FROM scans WHERE id=?', (sid,)).fetchone()[0])
    manifest['cues'][0][3] = [0, 0, 240, 160]
    manifest['cues'][1][3] = [0 if bad == 'same_tile' else 240, 0, 240, 160]
    db.execute('UPDATE scans SET manifest=? WHERE id=?', (json.dumps(manifest), sid))
    ids = [r[0] for r in db.execute('SELECT id FROM observations ORDER BY cue')]
    for i, oid in enumerate(ids):
        x = 25 if i % 2 == 0 or bad == 'overlap' else 150
        geom = json.dumps([x, 30, 40, 50] + [10]*11)
        digest = str(i % 2 if bad == 'duplicate' else i)*64
        cue = i//2
        db.execute("UPDATE observations SET cue=?,seconds=?,geometry=?,"
                   "quality=json_set(quality,'$.evidence_crop_sha256',?,'$.evidence_pixel_sha256',?) WHERE id=?",
                   (cue, 0 if bad == 'same_time' else 6.1*cue, geom, digest, digest, oid))
    if bad == 'rejected':
        db.execute("UPDATE observations SET rejected='blur' WHERE id=?", (ids[1],))
    if bad == 'missing':
        db.execute("UPDATE observations SET quality=json_remove(quality,'$.evidence_pixel_sha256') WHERE id=?", (ids[1],))
    if bad == 'weak':
        db.execute('UPDATE observations SET embedding=? WHERE id=?', (v(125).tobytes(), ids[1]))
    if bad == 'near':
        db.execute('UPDATE observations SET embedding=? WHERE id=?', (v(25).tobytes(), ids[1]))
    if bad == 'auxiliary':
        db.execute("UPDATE observations SET quality=json_set(quality,'$.query_only',1) WHERE id=?", (ids[1],))
    db.commit()
    return sid, ids


def configuration(tmp_path):
    cfg = setup(tmp_path)
    data = plain(cfg.data)
    data['recognition'].update(min_identity_support=2, match_threshold=.25, cooccurrence_merge_threshold=1.,
                               ambiguity_margin=.025, cross_scene_provisional=True)
    data['clustering'].update(cohesion_threshold=.22, strict_appearance_matching=True)
    return replace(cfg, data=data)


def test_separated_reciprocal_faces_do_not_veto_the_first_anchor(tmp_path):
    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        sid, ids = fixture(state, cfg)
        cluster_scene(state, sid, cfg)
        db = state.connection
        people = dict(db.execute('SELECT * FROM members'))
        # Either appearance can be seeded first. The peer must never be
        # counted as support for that seed, irrespective of matching order.
        proof = db.execute("SELECT json_extract(payload,'$.observation'),json_extract(payload,"
                           "'$.face_comparison.peer_score') FROM candidates WHERE status='accepted' "
                           "AND json_extract(payload,'$.face_comparison.peer_score') IS NOT NULL").fetchone()
        assert proof and proof[1] > .9
        i = ids.index(proof[0]) % 2
        assert people[ids[i]] == people[ids[i + 2]]
        assert all(people.get(ids[j]) != people[ids[i]] for j in (1-i, 3-i))


@pytest.mark.parametrize('bad', [None, 'non_strict', 'known', 'duplicate', 'same_time', 'overlap', 'missing', 'near',
                                 'rejected', 'weak', 'auxiliary', 'multiple', 'other_scan', 'same_tile'])
def test_proof_requires_two_independent_pairs_in_one_scan(tmp_path, bad):
    from stash_ai.recognition.face_peer_pairs import resolve
    cfg = configuration(tmp_path)
    if bad == 'non_strict':
        cfg.data['clustering']['strict_appearance_matching'] = False
    with FaceDatabase(cfg.database) as state:
        _, ids = fixture(state, cfg, bad)
        db = state.connection
        row = dict(db.execute('SELECT * FROM observations WHERE id=?', (ids[2],)).fetchone())
        if bad == 'other_scan':
            row['scan'] = 'another'
        group = Group('a', [v(0)], bad == 'known', (ids[0],))
        if bad == 'multiple':
            group.samples.append(v(1))
        proof = resolve(db, row, group, cfg)
        if bad:
            assert proof is None
        else:
            assert (proof['peer_observation'], proof['peer_reference']) == (ids[3], ids[1])


@pytest.mark.parametrize('angle,accepted', [(75, False), (20, True)])
def test_single_query_must_agree_with_tight_pair_even_on_a_frozen_retry(tmp_path, angle, accepted):
    from stash_ai.recognition.historical_references import History, rank
    cfg = configuration(tmp_path)
    with FaceDatabase(cfg.database) as state:
        query, _ = scan(state, cfg, '2', [v(angle)], count=1)
        row = state.connection.execute('SELECT * FROM observations WHERE scan=?', (query,)).fetchone()
        group = Group('a', [v(0), v(1)], True, ('a1', 'a2'))
        result = rank([row], History((group,), (), {}, 'cold'), cfg)
        assert bool(result) is accepted
        if accepted:
            assert result[1]['match_gate_range'][0] > .59
