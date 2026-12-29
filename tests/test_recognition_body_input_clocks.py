"""Private retained inputs must invalidate warm decisions, even without a rescan."""
from contextlib import closing
from hashlib import sha256
import sqlite3
import zlib

import pytest

from stash_ai.recognition import body_cache, solver_scan_sizes as sizes
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.replay_signature import fingerprint
from stash_ai.recognition.scene_artifacts import body_key
from stash_ai.recognition.stage_checkpoints import report, scope
from tests.test_recognition_body_identity import configuration, scene


@pytest.mark.parametrize('kind', ['mask', 'pair'])
def test_private_input_change_invalidates_cached_plans_even_after_rollback(tmp_path, kind):
    config = configuration(tmp_path)
    config.data['execution']['rebuild_checkpoint_scenes'] = 1
    with FaceDatabase(config.database) as state, scope(state, config):
        db = state.connection
        first, ids = scene(db, config)
        second, _ = scene(db, config, '2')
        sid = first['scan']
        feature = db.execute('SELECT embedding FROM body_observations WHERE id=?', (ids[0],)).fetchone()[0]
        build = []
        def values():
            def make():
                build.append(1)
                return len(build)
            return (body_key(db, sid, config), body_key(db, second['scan'], config),
                    fingerprint(db, 'scope', 'ns'), report(db, [first], config, 'body', make))
        def put(index):
            if kind == 'mask':
                db.execute('INSERT OR REPLACE INTO body_quality_masks VALUES (?,?)',
                           (ids[0], zlib.compress(bytes([index]))))
            else:
                alternate = bytes(index*4) + feature[:len(feature)-index*4]
                db.execute('INSERT OR REPLACE INTO body_input_pairs VALUES (?,?,?)',
                           (ids[0], sha256(feature).digest(), alternate))
        body_cache.stamp(db, [first], config)
        db.commit()
        baseline = values()
        db.commit()
        assert body_cache.cached(db, [first], config)
        put(1)
        changed = values()
        assert not body_cache.cached(db, [first], config)
        assert [x != y for x, y in zip(changed, baseline)] == [True, False, True, True]
        db.rollback()
        assert values() == baseline
        assert body_cache.cached(db, [first], config)
        put(2)
        assert [x != y for x, y in zip(values(), changed)] == [True, False, True, True]
        db.commit()
        db.execute('DELETE FROM '+('body_quality_masks' if kind == 'mask' else 'body_input_pairs'))
        assert values() == baseline


def test_replacing_body_id_under_another_scan_invalidates_old_size_and_replay(tmp_path):
    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        first, ids = scene(db, config)
        second, _ = scene(db, config, '2')
        db.commit()
        scan = first['scan']
        sizes.retain(db, scan)
        old = sizes.measure(db, scan)
        row = list(db.execute('SELECT * FROM body_observations WHERE id=?', (ids[0],)).fetchone())
        row[1] = second['scan']
        with closing(sqlite3.connect(config.database)) as writer, writer:
            writer.execute('PRAGMA recursive_triggers=OFF')
            writer.execute('INSERT OR REPLACE INTO body_observations VALUES (?,?,?,?,?,?,?,?,?,?,?)', row)
        actual = sizes.measure(db, scan)
        assert old != actual
        assert sizes.counts(db, sizes.records(db, 's.id=?', (scan,)).fetchone()) == (actual, False)
        from stash_ai.recognition.replay_scan_inputs import stored
        assert stored(db, 'body_observations', scan) is None


def test_v19_upgrade_retires_stale_body_plans_and_preserves_input_bytes(tmp_path):
    import uuid
    from stash_ai.recognition.database import APPLICATION_ID, SCHEMA_V19, SCHEMA_VERSION
    config = configuration(tmp_path)
    install = str(uuid.uuid4())
    with closing(sqlite3.connect(config.database)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA_V19)
        db.execute(f'PRAGMA application_id={APPLICATION_ID}')
        db.execute('PRAGMA user_version=19')
        db.execute("INSERT INTO metadata VALUES ('installation',?)", (install,))
        item, ids = scene(db, config)
        body_cache.stamp(db, [item], config)
        mask = zlib.compress(b'\x11')
        db.execute('INSERT INTO body_quality_masks VALUES (?,?)', (ids[0], mask))
        db.execute('INSERT INTO body_input_pairs VALUES (?,zeroblob(32),zeroblob(16384))', (ids[1],))
        assert not body_cache.cached(db, [item], config)
    for _ in range(2):
        with FaceDatabase(config.database) as state:
            db = state.connection
            assert state.installation == install
            assert db.execute('PRAGMA user_version').fetchone()[0] == SCHEMA_VERSION
            assert not body_cache.cached(db, [item], config)
            assert db.execute('SELECT mask FROM body_quality_masks').fetchone()[0] == mask
            assert db.execute('SELECT alternate FROM body_input_pairs').fetchone()[0] == bytes(16384)
            assert db.execute('SELECT count(*) FROM body_observations').fetchone()[0] == 3
            assert not db.execute('PRAGMA foreign_key_check').fetchall()


def test_v20_missing_input_trigger_is_not_silently_trusted(tmp_path):
    path = tmp_path / 'state.db'
    with FaceDatabase(path) as state:
        state.connection.execute('DROP TRIGGER recognition_input_body_quality_masks_insert')
    with pytest.raises(ValueError, match='trigger'):
        FaceDatabase(path)
