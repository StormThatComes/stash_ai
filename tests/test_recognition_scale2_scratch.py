from pathlib import Path
import pytest
from stash_ai.recognition import scratch_space
from stash_ai.recognition.resource_errors import ResourceLimit
from tests.test_recognition_compute import configured


def test_parallel_bulk_insert_leaves_scratch_for_other_trials(tmp_path, monkeypatch):
    from contextlib import closing
    from types import SimpleNamespace
    from stash_ai.recognition import solver_execution
    from stash_ai.recognition.scratch_ledger import reserve

    mib = 1024**2
    limit = 256*mib
    config = configured(rebuild_scratch_directory=str(tmp_path), rebuild_scratch_bytes=limit)
    monkeypatch.setenv('RECOGNITION_WORK_ROOT', str(tmp_path))
    monkeypatch.setattr(scratch_space.shutil, 'disk_usage', lambda path: SimpleNamespace(free=1024*mib))
    # Seven peers hold their shares. A tiny INSERT SELECT must still fit in the eighth.
    reserve('peers', 7*limit//8, limit)
    with solver_execution.scope(SimpleNamespace(trials=8)), scratch_space.scope(config) as budget:
        with closing(scratch_space.connect()) as db:
            db.execute('CREATE TABLE samples(value INTEGER)')
            db.execute('INSERT INTO samples SELECT 1')
            assert db.execute('SELECT value FROM samples').fetchall() == [(1,)]
            assert budget.peak <= limit//8
            assert budget.used == 2*db.page*db.execute('PRAGMA page_count').fetchone()[0]
        assert budget.used == 0


def test_files_and_databases_share_capacity_and_cleanup(tmp_path):
    config=configured(rebuild_scratch_directory=str(tmp_path),rebuild_scratch_bytes=32*1024**2)
    with scratch_space.scope(config) as budget:
        directory=Path(budget.directory)
        db=scratch_space.connect()
        db.execute('CREATE TABLE values_(value BLOB)')
        db.execute('INSERT INTO values_ VALUES (?)',(b'v'*100000,));db.commit()
        assert budget.used>0
        with scratch_space.file() as stream:
            stream.write(b'x'*1024**2)
            before=budget.used
            with pytest.raises(ResourceLimit,match='scratch allocations'):
                stream.write(b'x'*(32*1024**2))
            assert budget.used==before and stream.tell()==1024**2
        path=db.owned_path
        db.close()
        assert not Path(path).exists()
        assert budget.used==0
    assert not directory.exists()


def test_capacity_failure_leaves_transaction_rollback_available(tmp_path):
    config=configured(rebuild_scratch_directory=str(tmp_path),rebuild_scratch_bytes=16*1024**2)
    with scratch_space.scope(config):
        db=scratch_space.connect()
        try:
            db.execute('CREATE TABLE values_(value BLOB)');db.commit()
            db.execute('INSERT INTO values_ VALUES (?)',(b'first',))
            with pytest.raises(ResourceLimit):db.execute('INSERT INTO values_ VALUES (?)',(b'x'*(16*1024**2),))
            db.rollback()
            assert db.execute('SELECT COUNT(*) FROM values_').fetchone()[0]==0
        finally:db.close()


def test_private_database_closes_retained_cursors_before_unlink(tmp_path):
    config=configured(rebuild_scratch_directory=str(tmp_path),rebuild_scratch_bytes=32*1024**2)
    with scratch_space.scope(config):
        db=scratch_space.connect();path=Path(db.owned_path)
        db.execute('CREATE TABLE values_(value INTEGER)')
        db.executemany('INSERT INTO values_ VALUES (?)',[(1,),(2,)])
        cursor=db.execute('SELECT * FROM values_');assert cursor.fetchone()==(1,)
        db.close()
        assert not path.exists()


def test_vector_growth_checks_free_space_per_block_not_per_witness(tmp_path,monkeypatch):
    from types import SimpleNamespace
    calls=[]
    monkeypatch.setattr(scratch_space.shutil,'disk_usage',lambda path:calls.append(path) or SimpleNamespace(free=10**9))
    config=configured(rebuild_scratch_directory=str(tmp_path),rebuild_scratch_bytes=32*1024**2)
    with scratch_space.scope(config) as budget:
        for _ in range(32):scratch_space.grow(Path(budget.directory)/'vectors',16384)
        assert len(calls)<=2
        assert budget.used>=32*16384


def test_retained_matrix_directory_releases_lease_with_last_owner(tmp_path):
    import gc
    config=configured(rebuild_scratch_directory=str(tmp_path),rebuild_scratch_bytes=32*1024**2)
    with scratch_space.scope(config) as budget:
        directory=scratch_space.directory(prefix='witnesses-')
        path=Path(directory.name)
        scratch_space.grow(path/'vectors',16384)
        assert budget.used>0
        del directory;gc.collect()
        assert budget.used==0 and not path.exists()


@pytest.mark.parametrize('store, interrupt_on', [('plans', 1), ('records', 2)])
def test_interrupted_store_setup_releases_handle_before_directory_cleanup(
        tmp_path, monkeypatch, store, interrupt_on):
    """Keep the traceback alive, as happens during Windows cancellation."""
    import sqlite3
    from stash_ai.recognition import scratch_ledger
    from stash_ai.recognition.body_plan_spool import Plans
    from stash_ai.recognition.disk_body_modes import Records

    config = configured(rebuild_scratch_directory=str(tmp_path), rebuild_scratch_bytes=32*1024**2)
    opened = []
    original = scratch_space.Connection.execute

    def execute(db, sql, *args, **kwargs):
        if sql.startswith('CREATE TABLE'):
            opened.append(db)
            if interrupt_on == 2 and len(opened) == 2:
                raise KeyboardInterrupt('cancel store setup')
        return original(db, sql, *args, **kwargs)

    def reserve(path, size, limit):
        if interrupt_on == 1 and size:
            raise KeyboardInterrupt('cancel store setup')

    monkeypatch.setattr(scratch_space.Connection, 'execute', execute)
    monkeypatch.setattr(scratch_ledger, 'reserve', reserve)
    with pytest.raises(KeyboardInterrupt, match='cancel store setup') as failure:
        with scratch_space.scope(config) as budget:
            if store == 'plans':
                Plans(1024, 1024)
            else:
                Records()
    assert failure.traceback and len(opened) == interrupt_on
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        opened[0].execute('SELECT 1')
    assert not budget.leases and budget.used == 0
    assert not Path(budget.directory).exists()
    opened[0].close()


def test_only_outer_scope_closes_unclaimed_handles(tmp_path):
    import sqlite3

    config = configured(rebuild_scratch_directory=str(tmp_path), rebuild_scratch_bytes=32*1024**2)
    with scratch_space.scope(config) as budget:
        with scratch_space.scope(config):
            db = scratch_space.connect()
            db.execute('CREATE TABLE data(value INTEGER)')
            db.executemany('INSERT INTO data VALUES (?)', [(1,), (2,)])
            pending = db.execute('SELECT value FROM data')
        assert pending.fetchone() == (1,)
        assert budget.used > 0
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        db.execute('SELECT 1')
    assert budget.used == 0


def test_lease_failure_does_not_replace_cancellation(tmp_path, monkeypatch):
    from stash_ai.recognition import scratch_ledger

    config = configured(rebuild_scratch_directory=str(tmp_path), rebuild_scratch_bytes=32*1024**2)

    def reserve(path, size, limit):
        if not size:
            raise OSError('lease release failed')

    monkeypatch.setattr(scratch_ledger, 'reserve', reserve)
    with pytest.raises(KeyboardInterrupt) as failure:
        with scratch_space.scope(config) as budget:
            db = scratch_space.connect()
            db.execute('CREATE TABLE data(value INTEGER)')
            raise KeyboardInterrupt('cancel')
    assert any('lease release failed' in note for note in failure.value.__notes__)
    assert not Path(budget.directory).exists()
    with pytest.raises(OSError, match='lease release failed'):
        with scratch_space.scope(config) as other:
            assert other is not budget
