"""Private replay schemas must not commit each CREATE in isolation."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3

import pytest

from benchmarks.benchmark_merge_solver import fixture
from stash_ai.recognition import offline_evaluation as offline, scratch_space
from stash_ai.recognition.config import plain
from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.replay_simulation import prepared_history
from stash_ai.recognition.resource_errors import ResourceLimit
from tests.test_recognition_body_identity import configuration


def trace_schema(monkeypatch, filename):
    connect = sqlite3.connect
    states = []

    def traced(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if filename is None or Path(path).name == filename:
            def observe(statement):
                if statement.strip().upper().startswith(('CREATE TABLE', 'CREATE INDEX')):
                    states.append(db.in_transaction)
            db.set_trace_callback(observe)
        return db

    monkeypatch.setattr(sqlite3, 'connect', traced)
    return states


@pytest.mark.parametrize('storage', ['disk', 'memory'])
def test_private_schema_is_committed_together(tmp_path, monkeypatch, storage):
    config = configuration(tmp_path)
    config.data['execution']['rebuild_storage'] = storage
    with scratch_space.scope(config):
        states = trace_schema(monkeypatch, None)
        with closing(offline.private_target(config)) as db:
            assert bool(db.execute('PRAGMA database_list').fetchone()[2]) == (storage == 'disk')
            assert not db.in_transaction
            assert db.execute('PRAGMA foreign_keys').fetchone()[0] == 1
            assert len(states) > 1 and all(states)


def test_failed_private_schema_rolls_back_all_objects(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    config.data['execution']['rebuild_storage'] = 'disk'
    path = tmp_path / 'failed.sqlite3'
    monkeypatch.setattr(scratch_space, 'connect', lambda **kw: sqlite3.connect(path, **kw))
    monkeypatch.setattr(offline, 'SCHEMA', offline.SCHEMA + '\nCREATE TABLE scans (id TEXT);')
    with pytest.raises(sqlite3.OperationalError, match='already exists'):
        offline.private_target(config)
    with closing(sqlite3.connect(path)) as check:
        assert check.execute('SELECT count(*) FROM sqlite_master').fetchone()[0] == 0


@pytest.mark.parametrize('cap', [128*1024, 512*1024])
def test_private_schema_respects_disk_page_cap(tmp_path, cap):
    config = configuration(tmp_path)
    config.data['execution'].update(rebuild_storage='disk', replay_snapshot_bytes=cap)
    with scratch_space.scope(config) as budget:
        with pytest.raises(ResourceLimit) as caught:
            with closing(offline.private_target(config)):
                pytest.fail('oversized schema was admitted')
        assert caught.value.budget == 'execution.rebuild.replay_snapshot_bytes'
        assert caught.value.limit == cap
        assert budget.used == 0


def test_scratch_and_snapshot_limits_remain_distinct(tmp_path):
    config = configuration(tmp_path)
    config.data['execution'].update(rebuild_storage='disk', rebuild_scratch_bytes=128*1024)
    with scratch_space.scope(config) as budget:
        with pytest.raises(ResourceLimit) as caught:
            with closing(offline.private_target(config)):
                pytest.fail('oversized schema was admitted')
        assert caught.value.budget == 'execution.rebuild.scratch_bytes'
        assert caught.value.limit == 128*1024
        assert budget.used == 0


@pytest.mark.parametrize('operation', ['executescript', 'execute', 'executemany'])
def test_scratch_reaches_sqlite_page_limit_after_admission(tmp_path, operation):
    config = configuration(tmp_path)
    with scratch_space.scope(config), closing(scratch_space.connect()) as db:
        db.page_limit = 128*1024
        with pytest.raises(ResourceLimit) as caught, db:
            statement = 'INSERT INTO t VALUES (zeroblob(524288))'
            if operation == 'executescript':
                db.executescript('BEGIN; CREATE TABLE t(x); ' + statement + ';')
            else:
                db.execute('BEGIN')
                db.execute('CREATE TABLE t(x)')
                if operation == 'execute':
                    db.execute(statement)
                else:
                    db.executemany(statement, [()])
        assert caught.value.budget == 'execution.rebuild.replay_snapshot_bytes'
        assert caught.value.limit == db.page_limit
        assert not db.in_transaction
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='t'").fetchall()


@pytest.mark.parametrize('short', [False, True])
def test_prepared_schema_obeys_snapshot_budget(tmp_path, monkeypatch, short):
    config, goals = fixture(tmp_path, 'face')
    if short:
        config = replace(config, data=plain(config.data))
        config.data['execution']['replay_snapshot_bytes'] = 128*1024
    before = config.database.read_bytes()
    with closing(_open_readonly(config.database)) as source:
        installation = source.execute("SELECT value FROM metadata WHERE key='installation'").fetchone()[0]
        states = trace_schema(monkeypatch, 'seed.sqlite3')
        history = prepared_history(source, config, goals['scope'], goals['namespace'], installation)
        if short:
            with pytest.raises(ResourceLimit, match='Retained snapshot') as caught:
                with history:
                    pytest.fail('oversized seed was admitted')
            assert caught.value.limit == 128*1024
        else:
            with history as seed:
                assert not seed.in_transaction
                assert seed.execute('PRAGMA query_only').fetchone()[0] == 1
                assert len(states) > 1 and all(states)
    assert config.database.read_bytes() == before
