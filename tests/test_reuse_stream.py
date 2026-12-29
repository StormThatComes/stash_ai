"""Large and partially invalid reuse reports retain all valid history rows."""
import json
import sqlite3

import pytest

from stash_ai.cli import main
from stash_ai.history.store import HistoryStore
from stash_ai.runtime.context import RuntimeContext
from stash_ai.storage.store import scope_for


def start(store, run_id, scope, scene, model='wd'):
    store.start(run_id, scope, 'inference', run_id, {})
    store.record_decision(run_id, scope, scene, model, 'infer', 'finished', ['input_verified'], {})
    store.flush()


def test_repeated_scope_filter_applies_before_limit_and_before_export(tmp_path):
    with HistoryStore(tmp_path / 'history.db') as store:
        start(store, '1', 'scope', '1')
        start(store, '2', 'scope', '2')
        store.record_decision('1', 'scope', '3', 'wd', 'infer', 'finished', [], {})
        store.flush()
        with store.connection:
            store.connection.execute("UPDATE reuse_decisions SET scope='foreign' WHERE scene IN ('2','3')")
        assert [row['scene'] for row in store.decisions('scope')] == ['1']


def test_large_selection_under_sqlite_variable_limit_is_complete_and_stable(tmp_path):
    with HistoryStore(tmp_path / 'history.db') as store:
        start(store, '1', 'scope', '10000')
        start(store, '2', 'scope', '1')
        for scene in ('2', '5', '12'):
            store.record_decision('2', 'scope', scene, 'wd', 'infer', 'finished', [], {})
        store.flush()
        store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 64)
        selected = ['1', '10000', '2', *map(str, range(10, 10001))]
        rows = store.decisions('scope', limit=2, scenes=selected, models=['wd'], command='inference')
        assert [row['scene'] for row in rows] == ['1', '12', '2', '10000']


def export(app, path, output):
    return main(['--reuse-report', str(output), '--run-history-db', str(path), '--run-limit', '3'],
                runtime=app)


def test_native_export_skips_invalid_decisions_and_keeps_model_totals(tmp_path):
    app = RuntimeContext()
    scope = scope_for(app.STASH_URL)
    path, output = tmp_path / 'history.db', tmp_path / 'report.json'
    with HistoryStore(path) as store:
        start(store, '1', scope, '1')
        start(store, '2', scope, '1')
        for scene in range(2, 15):
            store.record_decision('2', scope, str(scene), 'wd', 'infer', 'finished', [], {})
        store.flush()
        with store.connection:
            store.connection.execute("""UPDATE reuse_decisions SET details='{"value":1e999}' WHERE scene!='1'""")
    before = path.read_bytes()
    assert export(app, path, output) == 0
    data = json.loads(output.read_text())
    assert path.read_bytes() == before and data['format'] == 1
    assert [r['run_id'] for r in data['decisions']] == ['2', '1']
    assert data['models'] == [dict(model='wd', decisions=2, actions={'infer': 2},
        statuses={'finished': 2}, reasons={'input_verified': 2}, scenes=1)]
    assert data['corrupt_decisions']['count'] == 13
    assert len(data['corrupt_decisions']['examples']) == 10


def test_interrupted_stream_leaves_no_partial_file(tmp_path, monkeypatch):
    app = RuntimeContext()
    path = tmp_path / 'history.db'
    with HistoryStore(path) as store:
        start(store, '1', scope_for(app.STASH_URL), '1')
    original = HistoryStore.iter_decisions

    def stop_after_row(self, *args, **kwargs):
        yield next(original(self, *args, **kwargs))
        raise KeyboardInterrupt

    monkeypatch.setattr(HistoryStore, 'iter_decisions', stop_after_row)
    with pytest.raises(KeyboardInterrupt):
        export(app, path, tmp_path / 'result.json')
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_sqlite_scalar_does_not_make_error_examples_unserializable(tmp_path):
    app = RuntimeContext()
    scope = scope_for(app.STASH_URL)
    path, output = tmp_path / 'history.db', tmp_path / 'report.json'
    with HistoryStore(path) as store:
        start(store, '1', scope, '1')
        start(store, '2', scope, '2')
        with store.connection:
            store.connection.execute("UPDATE reuse_decisions SET scene=? WHERE run_id='2'", (b'invalid',))
    assert export(app, path, output) == 0
    data = json.loads(output.read_text())
    assert [r['run_id'] for r in data['decisions']] == ['1']
    assert data['corrupt_decisions']['examples'] == [dict(scene=None, run_id='2', model='wd')]


def test_empty_source_is_valid_json(tmp_path):
    path, output = tmp_path / 'history.db', tmp_path / 'report.json'
    with HistoryStore(path):
        pass
    assert export(RuntimeContext(), path, output) == 0
    data = json.loads(output.read_text())
    assert data['models'] == data['decisions'] == []
    assert 'corrupt_decisions' not in data
