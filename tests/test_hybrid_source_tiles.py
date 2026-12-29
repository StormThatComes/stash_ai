"""Hybrid references and queries count physical exposures across recrops."""
import math
import pytest
from stash_ai.recognition import derived_cache
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.hybrid_evidence import report
from stash_ai.recognition.hybrid_queries import recover
from tests.test_recognition_hybrid_recovery import enable
from tests.test_recognition_merge_report import seeded


def locate(db, scene, offsets):
    manifest = dict(sheets=[['sheet', str(scene) * 64]], cues=[
        [float(i), float(i) + .5, 'sheet', [x, 0, 480, 270]] for i, x in enumerate(offsets)])
    db.execute('UPDATE scans SET manifest=? WHERE scene=?', (encoded(manifest), str(scene)))


def test_hybrid_modes_cannot_reuse_one_tile_as_three_references(tmp_path):
    cfg, _ = seeded(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        cfg = enable(cfg, db)
        namespace = db.execute('SELECT namespace FROM people LIMIT 1').fetchone()[0]
        for offsets, support in [([0, 480, 960], 3), ([0, 0, 0], 1), ([0, 480, 960], 3)]:
            locate(db, 1, offsets)
            with derived_cache.scope(state, cfg):
                result = report(db, cfg, 'scope', namespace)
            assert min(result['pairs'][0]['support']) == support
            assert (result['decisions'][0]['outcome'] == 'merge') == (support == 3)


@pytest.mark.parametrize('offsets, expected', [([0, 0, 0], 0), ([0, 480, 960], 3)])
def test_hybrid_queries_cannot_self_confirm_a_repeated_crop(tmp_path, offsets, expected):
    cfg, people = seeded(tmp_path, vectors=[[1., 0, 0, 0], [.7, math.sqrt(.51), 0, 0]])
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        cfg = enable(cfg, db)
        db.execute('DELETE FROM members WHERE person=?', (people[1],))
        db.execute("UPDATE candidates SET person=NULL,status='withheld' WHERE person=?", (people[1],))
        locate(db, 2, offsets)
        db.commit()
        selected = [dict(scan=r['id'], scene=r['scene']) for r in db.execute('SELECT * FROM scans')]
        assert recover(state, selected, cfg) == expected
        assert db.execute("SELECT COUNT(*) FROM candidates WHERE json_extract(payload,'$.hybrid_query.signal')='face_and_body'").fetchone()[0] == expected


def test_only_manifest_change_invalidates_the_hybrid_warm_signature(tmp_path):
    from stash_ai.recognition.hybrid_merge import signature
    cfg, _ = seeded(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        cfg = enable(cfg, db)
        selected = [dict(scan=r['id'], scene=r['scene']) for r in db.execute('SELECT * FROM scans')]
        locate(db, 1, [0, 480, 960])
        key, before = signature(db, selected, cfg)
        locate(db, 1, [0, 480, 0])
        same_scope, after = signature(db, selected, cfg)
        assert same_scope == key
        assert after != before


@pytest.mark.parametrize('offsets, expected', [([0, 0, 0], 0), ([0, 480, 960], 3)])
def test_hybrid_strict_face_query_excludes_recrops(tmp_path, offsets, expected):
    cfg, people = seeded(tmp_path, vectors=[[1., 0, 0, 0]] * 2, clustering=dict(auxiliary_min_support=2))
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        cfg = enable(cfg, db)
        db.execute('DELETE FROM person_evidence')
        db.execute('DELETE FROM members WHERE person=?', (people[1],))
        db.execute("UPDATE candidates SET person=NULL,status='withheld' WHERE person=?", (people[1],))
        for i in range(3):
            db.execute("UPDATE observations SET quality=json_set(quality,'$.evidence_pixel_sha256',?) "
                       "WHERE scan=(SELECT id FROM scans WHERE scene='2') AND cue=?", (str(i) * 64, i))
        locate(db, 2, offsets)
        db.commit()
        selected = [dict(scan=r['id'], scene=r['scene']) for r in db.execute('SELECT * FROM scans')]
        assert recover(state, selected, cfg) == expected
