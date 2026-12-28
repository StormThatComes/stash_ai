"""Two strict face anchors from disjoint scenes are not same-cue reflections."""
import json
import math

import numpy as np
import pytest

from tests.test_recognition_cross_scene import A, config_for, statuses, FaceDatabase, scan, rebuild_selected


def fixture(db, config, score=.80, *, override=None):
    selected = []
    for scene, vector in [('1', A), ('2', np.array([score, math.sqrt(1 - score**2), 0., 0.]))]:
        sid, _ = scan(db, config, scene, [vector], count=1)
        quality = dict(complete=True, alignment_valid=True, landmark_box_valid=True,
                       landmarks_inside=True, evidence_pixel_sha256=scene * 64)
        if override and scene == '2':
            quality.update(override)
        db.connection.execute("UPDATE observations SET quality=json_patch(quality,?) WHERE scan=?",
                              (json.dumps(quality), sid))
        # The stock MediaClient repeats one placeholder sheet across scans.
        # Model independent input sheets as well as independent detected crops.
        manifest = json.loads(db.connection.execute('SELECT manifest FROM scans WHERE id=?', (sid,)).fetchone()[0])
        manifest['sheets'][0][1] = scene * 64
        db.connection.execute('UPDATE scans SET manifest=? WHERE id=?', (json.dumps(manifest), sid))
        selected.append(dict(scene=scene, scan=sid))
    db.connection.commit()
    return selected


def config_for_pixels(tmp_path):
    cfg = config_for(tmp_path)
    cfg.data['recognition'].update(match_threshold=.65, ambiguity_margin=.04, cooccurrence_merge_threshold=1.)
    return cfg


@pytest.mark.parametrize('reverse', (True, False))
def test_proven_independent_anchors_do_not_need_a_perfect_reflection(tmp_path, reverse):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg)
        rebuild_selected(db, selected[::-1] if reverse else selected, cfg)
        rows = [r[0] for r in statuses(db, cfg, selected)]
        assert [r['status'] for r in rows] == ['accepted', 'accepted']
        assert len({r['person'] for r in rows}) == 1
        for payload, in db.connection.execute('SELECT payload FROM candidates'):
            cross = json.loads(payload)['cross_scene']
            assert cross['threshold'] == pytest.approx(.73)
            assert cross['reflection_threshold'] == 1.
            assert cross['support'] == 2
        rebuild_selected(db, selected, cfg)
        assert [r[0]['person'] for r in statuses(db, cfg, selected)] == [r['person'] for r in rows]


@pytest.mark.parametrize('override', [
    {'evidence_pixel_sha256': None}, {'evidence_pixel_sha256': 'corrupt'},
    {'evidence_pixel_sha256': '1' * 64}, {'alignment_valid': False},
    {'complete': False}, {'landmarks_inside': False}, {'landmark_box_valid': False},
])
def test_unverified_or_duplicate_anchor_cannot_lower_the_pair_floor(tmp_path, override):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg, override=override)
        rebuild_selected(db, selected, cfg)
        assert not db.connection.execute('SELECT 1 FROM members').fetchone()


def test_independent_pixels_do_not_override_the_double_margin(tmp_path):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg, .70)
        rebuild_selected(db, selected, cfg)
        assert not db.connection.execute('SELECT 1 FROM members').fetchone()


def test_saved_quality_changes_invalidate_an_accepted_pair(tmp_path):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg)
        rebuild_selected(db, selected, cfg)
        assert db.connection.execute('SELECT count(*) FROM members').fetchone()[0] == 2
        db.connection.execute("UPDATE observations SET quality=json_set(quality,'$.landmarks_inside',json('false')) "
                              "WHERE scan=?", (selected[1]['scan'],))
        db.connection.commit()
        rebuild_selected(db, selected, cfg)
        assert not db.connection.execute('SELECT 1 FROM members').fetchone()


@pytest.mark.parametrize('which', (0, 1))
def test_unclaimed_cue_rival_still_requires_the_reflection_floor(tmp_path, which):
    from stash_ai.recognition.cross_scene import Provisional, _distinct_face_pair
    from stash_ai.recognition.clustering import vector
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg)
        pair = []
        for item in selected:
            row = db.connection.execute('SELECT * FROM observations WHERE scan=?', (item['scan'],)).fetchone()
            pair.append(Provisional(row['id'], [(row, vector(row))], frozenset([row['scan']])))
        assert _distinct_face_pair(db.connection, pair, cfg)
        # Synthetic vector for a different unassigned face in the same VTT cue.
        peer, _ = scan(db, cfg, '3', [np.array([.95, math.sqrt(1 - .95**2), 0., 0.])], count=1)
        db.connection.execute('UPDATE observations SET scan=? WHERE scan=?', (selected[which]['scan'], peer))
        assert not _distinct_face_pair(db.connection, pair, cfg)


def test_one_tile_reimported_with_another_crop_or_clock_is_not_a_new_view(tmp_path):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg)
        db.connection.execute("UPDATE scans SET manifest=json_set(manifest,'$.sheets[0][1]',?,"
                              "'$.cues[0][0]',42,'$.cues[0][1]',43) WHERE id=?",
                              ('1' * 64, selected[1]['scan']))
        db.connection.commit()
        rebuild_selected(db, selected, cfg)
        assert not db.connection.execute('SELECT 1 FROM members').fetchone()


def test_removing_query_only_rechecks_the_pair_instead_of_reusing_a_stale_rejection(tmp_path):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg, override={'query_only': True})
        rebuild_selected(db, selected, cfg)
        assert not db.connection.execute('SELECT 1 FROM members').fetchone()
        db.connection.execute("UPDATE observations SET quality=json_set(quality,'$.query_only',json('false')) "
                              "WHERE scan=?", (selected[1]['scan'],))
        db.connection.commit()
        rebuild_selected(db, selected, cfg)
        assert db.connection.execute('SELECT count(*) FROM members').fetchone()[0] == 2
