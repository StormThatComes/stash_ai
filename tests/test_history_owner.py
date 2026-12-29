"""Checking a history record must never send an event to its owner."""
import json
from types import SimpleNamespace
import socket

import psutil
import pytest

from stash_ai.history import reconcile as history
from stash_ai.history.store import HistoryStore


def owner(**updates):
    return {'host': socket.gethostname(), 'pid': 321, 'start': None, **updates}


@pytest.fixture
def windows(monkeypatch):
    def forbidden(*args):
        pytest.fail('A process query must not signal the owner')

    monkeypatch.setattr(history, 'os', SimpleNamespace(name='nt', kill=forbidden, getpid=lambda: 321))
    monkeypatch.setattr(psutil, 'pid_exists', lambda pid: pid == 321)
    monkeypatch.setattr(psutil, 'Process', lambda pid: SimpleNamespace(create_time=lambda: 100.25))


def test_preview_is_observational_for_live_dead_and_reused_windows_ids(windows):
    recorded = history.local_owner()
    assert history.owner_is_dead(owner()) is False  # Legacy Windows row
    assert history.owner_is_dead(owner(pid=322)) is True
    assert recorded['start'] is not None
    assert history.owner_is_dead(recorded) is False
    assert history.owner_is_dead(dict(recorded, start='1')) is True


@pytest.mark.parametrize('bad', [{'pid': True}, {'pid': 10**120}, {'pid': -3},
                                 {'start': []}, {'start': 7}, {'start': 'broken'},
                                 {'start': '042'}, {'start': '0'}, {'start': str(2**64)}])
def test_bad_provenance_never_retires_a_run(monkeypatch, bad):
    monkeypatch.setattr(history, 'os', SimpleNamespace(name='posix', kill=lambda *_: None))
    monkeypatch.setattr(history, '_process_start', lambda _: '42')
    monkeypatch.setattr(psutil, 'pid_exists', lambda pid: True)
    assert history.owner_is_dead(owner(**bad)) is None


def test_access_denied_cannot_authorize_retirement(windows, monkeypatch):
    def denied(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(psutil, 'pid_exists', denied)
    assert history.owner_is_dead(owner()) is None


@pytest.mark.parametrize('dry', [True, False])
def test_invalid_owner_and_running_peer_survive_reconcile(tmp_path, windows, dry):
    with HistoryStore(tmp_path / 'history.sqlite3') as store:
        for name, process in [('bad', owner(start=['bad'])), ('active', owner()), ('gone', owner(pid=322))]:
            store.start(name, 'scope', 'inference', 'now', {'process_owner': process})
        before = store.connection.execute('SELECT * FROM runs ORDER BY id').fetchall()
        result = history.reconcile(store, 'scope', ['bad', 'active', 'gone', 'gone'], dry_run=dry)
        assert [r['action'] for r in result['rows']] == ['unverified', 'active', 'orphaned']
        assert result['reconciled'] == 1
        after = store.connection.execute('SELECT * FROM runs ORDER BY id').fetchall()
        assert before[:2] == after[:2]
        assert (after == before) is dry
        assert after[-1][5] == ('running' if dry else 'interrupted')
        assert json.loads(after[-1][8])['process_owner']['pid'] == 322


def test_live_owner_is_active():
    assert history.owner_is_dead(history.local_owner()) is False


def test_deeply_nested_configuration_is_unverified(tmp_path):
    with HistoryStore(tmp_path / 'history.sqlite3') as store:
        store.start('broken', 'scope', 'inference', 'now', {})
        with store.connection:
            store.connection.execute('UPDATE runs SET configuration=?', ('[' * 5000 + ']' * 5000,))
        result = history.reconcile(store, 'scope', ['broken'], dry_run=False)
        assert result['rows'] == [{'id': 'broken', 'action': 'unverified'}]
        assert store.connection.execute('SELECT status FROM runs').fetchone()[0] == 'running'
