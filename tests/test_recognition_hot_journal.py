"""Simulate process loss after dirty pages spill before a checkpoint commit."""
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from stash_ai.recognition.database import FaceDatabase


def crash(path):
    writer = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=8')
db.execute('PRAGMA cache_spill=1')
db.execute('BEGIN IMMEDIATE')
db.execute("UPDATE scans SET cursor=200")
db.execute("UPDATE metadata SET value='tentative' WHERE key='previous'")
db.executemany("INSERT INTO metadata VALUES (?,zeroblob(8192))", [(f'tentative-{i}',) for i in range(100)])
os._exit(73)
"""
    result = subprocess.run([sys.executable, '-c', writer, str(path)])
    assert result.returncode == 73
    journal = Path(str(path) + '-journal')
    assert journal.stat().st_size > 512
    return journal


def test_resume_recovers_only_a_committed_checkpoint_with_hot_journal(tmp_path):
    path = tmp_path / 'state.sqlite3'
    with FaceDatabase(path) as state:
        db = state.connection
        db.execute('PRAGMA journal_mode=delete')
        run = state.start_run('probe', ['1'], {})
        with db:
            db.execute("INSERT INTO scans VALUES ('s','scope','1','ns','i','p','{}','{}',300,100,'partial')")
            db.execute("INSERT INTO metadata VALUES ('previous','committed')")
        installation = state.installation
    crash(path)
    with FaceDatabase(path) as state:
        db = state.connection
        assert state.installation == installation
        assert tuple(db.execute('SELECT status,cursor FROM scans').fetchone()) == ('partial', 100)
        assert db.execute('SELECT status FROM runs WHERE id=?', (run,)).fetchone()[0] == 'interrupted'
        assert db.execute("SELECT value FROM metadata WHERE key='previous'").fetchone()[0] == 'committed'
        assert not db.execute("SELECT 1 FROM metadata WHERE key LIKE 'tentative-%'").fetchone()
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()


def test_refuses_foreign_hot_journal_before_lock_or_recovery(tmp_path):
    path = tmp_path / 'tag.sqlite3'
    db = sqlite3.connect(path)
    try:
        db.executescript("""
            PRAGMA journal_mode=delete;
            CREATE TABLE scans(cursor);
            INSERT INTO scans VALUES (100);
            CREATE TABLE metadata(key,value);
            INSERT INTO metadata VALUES ('previous','committed');
        """)
    finally:
        db.close()
    journal = crash(path)
    before = path.read_bytes(), journal.read_bytes()
    with pytest.raises((ValueError, sqlite3.OperationalError)):
        FaceDatabase(path)
    assert (path.read_bytes(), journal.read_bytes()) == before
    assert not Path(str(path) + '.lock').exists()
