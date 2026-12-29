"""Private replay setup must be atomic, independently of the source database."""
from contextlib import closing
import sqlite3

import pytest

from stash_ai.recognition import rebuild
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.replay_input_cache import expected_schema, schema
from tests.test_recognition_clustering import setup, scan


@pytest.mark.parametrize('storage', ['disk', 'memory'])
def test_private_replay_schema_uses_one_transaction(tmp_path, storage):
    config = setup(tmp_path)
    destination = tmp_path / 'scratch.sqlite3' if storage == 'disk' else ':memory:'
    with FaceDatabase(config.database) as state, closing(sqlite3.connect(destination)) as replay:
        identifier, _ = scan(state, config, '1')
        replay.row_factory = sqlite3.Row
        transactions = []
        def trace(sql):
            if sql.lstrip().upper().startswith(('CREATE TABLE', 'CREATE INDEX')):
                transactions.append(replay.in_transaction)
        replay.set_trace_callback(trace)
        rebuild._copy_selection(state, replay, [dict(scene='1', scan=identifier)], 'scope', 'ns')
        assert transactions and all(transactions)
        assert not replay.in_transaction
        assert schema(replay) == expected_schema()
        assert replay.execute('SELECT COUNT(*) FROM scans').fetchone()[0] == 1


def test_private_replay_setup_failure_leaves_no_partial_schema(tmp_path, monkeypatch):
    config = setup(tmp_path)
    malformed = rebuild.REPLAY_SCHEMA + '\nCREATE TABLE scans (id TEXT);'
    monkeypatch.setattr(rebuild, 'REPLAY_SCHEMA', malformed)
    with FaceDatabase(config.database) as state, closing(sqlite3.connect(tmp_path / 'scratch.sqlite3')) as replay:
        identifier, _ = scan(state, config, '1')
        with pytest.raises(sqlite3.OperationalError, match='already exists'):
            rebuild._copy_selection(state, replay, [dict(scene='1', scan=identifier)], 'scope', 'ns')
        assert not replay.in_transaction
        assert not list(replay.execute('SELECT name FROM sqlite_master'))
        assert state.connection.execute('SELECT COUNT(*) FROM scans').fetchone()[0] == 1
