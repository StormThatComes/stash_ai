import sqlite3
from contextlib import closing
from dataclasses import replace
import pytest

from stash_ai.cli import main
from stash_ai.db.snapshot import copy_database
from stash_ai.recognition.database import FaceDatabase
from stash_ai.storage.store import StateStore


@pytest.mark.parametrize('kind', ['recognition', 'tagging'])
def test_backup_restore_includes_committed_wal_and_never_overwrites(tmp_path, kind):
    source, backup, restored = (tmp_path / name for name in ['live.db', 'copy.db', 'restored.db'])
    with FaceDatabase(source) if kind == 'recognition' else StateStore(source, 'scope'):
        pass
    with closing(sqlite3.connect(source)) as db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone()[0] == 'wal'
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.execute('PRAGMA cache_size=100')
        if kind == 'recognition':
            db.execute("INSERT INTO metadata VALUES ('identity-publication:queued','pending')")
        else:
            db.execute("INSERT INTO snapshots(scope,scene,kind,pending) VALUES ('scope','1','scene',?)", (b'pending',))
        db.commit()
        assert main(['database','backup',kind,str(source),str(backup)]) == 0
        with pytest.raises(FileExistsError):
            copy_database(kind, source, backup)
    assert main(['database','restore',kind,str(backup),str(restored)]) == 0
    with closing(sqlite3.connect(restored)) as db:
        if kind == 'recognition':
            assert db.execute("SELECT value FROM metadata WHERE key='identity-publication:queued'").fetchone()[0] == 'pending'
        else:
            assert db.execute('SELECT pending FROM snapshots').fetchone()[0] == b'pending'
    with pytest.raises(ValueError):
        copy_database('tagging' if kind == 'recognition' else 'recognition', backup, tmp_path/'invalid.db')
    assert not (tmp_path/'invalid.db').exists()


def test_estimated_rebuild_and_portraits_do_not_force_scan(tmp_path):
    from stash_ai.recognition.config_impact import estimate
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.config import plain
    from stash_ai.recognition.scanning import scan_identity
    from tests.test_recognition_clustering import setup
    cfg = setup(tmp_path)
    ns = namespace(cfg)
    with FaceDatabase(cfg.database) as state, state.connection as db:
        db.execute('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                   ('id','scope','1',ns,'sha',scan_identity(cfg, ns),'{}','{}',1,1,'complete'))
    variant = replace(cfg, data=plain(cfg.data))
    variant.data['portraits']['weights']['resolution'] += 1
    summary = estimate(cfg,variant)['counts']
    assert summary['detection'] == 0 and summary['portraits'] == 1
    variant.data['detection']['score_threshold'] = .97
    assert estimate(cfg,variant)['counts']['detection'] == 1
