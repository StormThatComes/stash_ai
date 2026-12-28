"""One observed VTT tile must contribute at most one independent face vote."""
import json

import pytest

from tests.test_provisional_face_pixels import config_for_pixels, fixture, FaceDatabase, rebuild_selected


def repeat(db, item, *, rect=None):
    raw = db.connection.execute("SELECT manifest FROM scans WHERE id=?", (item['scan'],)).fetchone()
    manifest = json.loads(raw[0])
    manifest['sheets'][0][1] = '1' * 64
    manifest['cues'][0][:2] = [41, 42]
    if rect is not None:
        manifest['cues'][0][3] = rect
    db.connection.execute("UPDATE scans SET manifest=? WHERE id=?", (json.dumps(manifest), item['scan']))
    db.connection.commit()


@pytest.mark.parametrize('reverse', (True, False))
@pytest.mark.parametrize('same_tile', (True, False))
def test_later_import_checks_physical_evidence_before_backfill(tmp_path, reverse, same_tile):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg)
        repeat(db, selected[1], rect=None if same_tile else [160, 0, 160, 160])
        for item in selected[::-1] if reverse else selected:
            rebuild_selected(db, [item], cfg)
        assert db.connection.execute('SELECT count(*) FROM members').fetchone()[0] == (0 if same_tile else 2)


def test_reflection_level_similarity_does_not_turn_reimports_into_independent_support(tmp_path):
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg, score=1.)
        repeat(db, selected[1])
        rebuild_selected(db, selected, cfg)
        assert not db.connection.execute('SELECT 1 FROM members').fetchone()


@pytest.mark.parametrize('cache', (False, True))
def test_old_source_manifest_participates_in_the_pool_context(tmp_path, cache):
    from stash_ai.recognition.historical_references import context
    cfg = config_for_pixels(tmp_path)
    with FaceDatabase(cfg.database) as db:
        selected = fixture(db, cfg)
        rebuild_selected(db, selected[:1], cfg)
        initial = context(db.connection, selected[1:], cfg, 'scope', 'ns', cache=cache)
        repeat(db, selected[0], rect=[160, 0, 160, 160])
        assert context(db.connection, selected[1:], cfg, 'scope', 'ns', cache=cache) != initial
