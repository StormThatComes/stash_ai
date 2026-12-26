"""Private evaluation and shared solver trials use the same silhouettes as a run."""
from contextlib import closing
import sqlite3
import zlib

import pytest

from stash_ai.recognition.database import FaceDatabase, SCHEMA
from stash_ai.recognition.offline_evaluation import _copy_scene
from stash_ai.recognition.replay_signature import fingerprint
from stash_ai.recognition.trial_inputs import prepare
from tests.test_recognition_inspection_overlays import linked_fixture


def test_masks_follow_selected_scan_and_are_shared_read_only(tmp_path):
    config, _, _ = linked_fixture(tmp_path)
    payload = zlib.compress(bytes([0x42, 0x18]))
    with FaceDatabase(config.database) as state, closing(sqlite3.connect(tmp_path / 'seed.db')) as seed:
        db = state.connection
        scan = dict(db.execute("SELECT * FROM scans WHERE id=(SELECT scan FROM body_observations "
                               "WHERE id='accepted-body')").fetchone())
        seed.executescript(SCHEMA)
        db.execute("INSERT INTO body_quality_masks VALUES ('accepted-body',?)", (payload,))
        db.execute("UPDATE body_observations SET crop=? WHERE id='accepted-body'", (b'private',))
        db.commit()
        before = fingerprint(db, scan['scope'], scan['namespace'])
        _copy_scene(db, seed, scan)
        assert not seed.execute('SELECT 1 FROM body_observations WHERE crop IS NOT NULL').fetchone()
        assert seed.execute('SELECT * FROM body_quality_masks').fetchall() == [('accepted-body', payload)]
        db.execute("UPDATE body_quality_masks SET mask=?", (zlib.compress(bytes([0, 0])),))
        assert before != fingerprint(db, scan['scope'], scan['namespace'])
        for _ in range(2):
            with closing(sqlite3.connect(':memory:', uri=True)) as trial:
                trial.executescript(SCHEMA)
                prepare(trial, seed)
                assert trial.execute('SELECT * FROM main.body_quality_masks').fetchall() == []
                assert trial.execute('SELECT * FROM body_quality_masks').fetchall() == [('accepted-body', payload)]
                with pytest.raises(sqlite3.OperationalError):
                    trial.execute('DELETE FROM body_quality_masks')


def test_legacy_replay_without_bitmaps_keeps_body_rows(tmp_path):
    config, _, _ = linked_fixture(tmp_path)
    with closing(sqlite3.connect(config.database)) as db, closing(sqlite3.connect(':memory:')) as trial:
        db.row_factory = sqlite3.Row
        scan = dict(db.execute("SELECT * FROM scans WHERE id=(SELECT scan FROM body_observations "
                               "WHERE id='accepted-body')").fetchone())
        db.execute('DROP TABLE body_quality_masks')
        trial.executescript(SCHEMA)
        _copy_scene(db, trial, scan)
        assert trial.execute("SELECT 1 FROM body_observations WHERE id='accepted-body'").fetchone()
        assert not trial.execute('SELECT 1 FROM body_quality_masks').fetchone()
