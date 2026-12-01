"""Replay scratch files must be disposable as soon as the trial pool exits."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time

import pytest

from stash_ai.recognition.solver_execution import Execution
from stash_ai.recognition.solver_pool import Trials
from stash_ai.recognition.solver_shared import Arrays


@pytest.mark.parametrize('bad_schema', [False, True])
def test_prepare_closes_ledger_even_if_connection_is_retained(tmp_path, monkeypatch, bad_schema):
    connect = sqlite3.connect
    ledger = tmp_path / 'ledger.sqlite'
    if bad_schema:
        with closing(connect(ledger)) as db:
            db.execute('CREATE TABLE usage (invalid_column INTEGER)')
    opened = []

    def track(*args, **kwargs):
        connection = connect(*args, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', track)
    assert Arrays.prepare(tmp_path) is (not bad_schema)
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        opened[0].execute('SELECT 1')
    ledger.unlink()


def hold_ledger(ledger, started, block_at_exit):
    from multiprocessing.util import Finalize
    connection = sqlite3.connect(ledger)
    connection.execute('SELECT bytes FROM usage').fetchone()
    Finalize(None, connection.close, exitpriority=1)
    started.touch()
    if block_at_exit:
        Finalize(None, time.sleep, args=(12,), exitpriority=2)
    else:
        time.sleep(12)
    return {}


@pytest.mark.parametrize('block_at_exit', [False, True], ids=['running-trial', 'worker-finalizer'])
def test_interrupt_joins_spawn_pool_before_releasing_ledger(tmp_path, monkeypatch, block_at_exit):
    from stash_ai.recognition import solver_shutdown
    monkeypatch.setattr(solver_shutdown, 'GRACE_SECONDS', .25)
    context = multiprocessing.get_context('spawn')
    started = tmp_path / 'worker-started'
    with pytest.raises(KeyboardInterrupt):
        with Trials(Execution(2, 2, 1, 1024**3, 1024), None, {'seed_path': tmp_path / 'seed'}) as pool:
            ledger = Path(pool.shared_directory) / 'ledger.sqlite'
            pool.executor = ProcessPoolExecutor(max_workers=1, mp_context=context)
            future = pool.executor.submit(hold_ledger, ledger, started, block_at_exit)
            pool.pending['trial-1'] = (None, future)
            manager = pool.executor._executor_manager_thread
            workers = list(pool.executor._processes.values())
            if block_at_exit:
                future.result(timeout=15)
            else:
                deadline = time.monotonic() + 15
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                assert started.exists()
                # A Future becomes done before its callbacks and pool teardown finish.
                future.add_done_callback(lambda _: time.sleep(.5))
            interrupted_at = time.monotonic()
            raise KeyboardInterrupt
    assert time.monotonic() - interrupted_at < 8
    assert future.done() and not manager.is_alive()
    assert all(worker.exitcode is not None for worker in workers)
    ledger.unlink()


@pytest.mark.skipif(os.name == 'nt', reason='Windows uses message-mode pipes')
def test_force_stop_releases_manager_reading_partial_result(monkeypatch):
    from struct import pack
    from threading import Timer
    from stash_ai.recognition import solver_shutdown

    monkeypatch.setattr(solver_shutdown, 'GRACE_SECONDS', .25)
    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
    future = pool.submit(time.sleep, 12)
    writer = pool._result_queue._writer
    # Model a worker stopped between the frame header and payload. The parent
    # also holds a writer, so killing the worker alone cannot deliver EOF.
    os.write(writer.fileno(), pack('!i', 512))
    rescue = Timer(8, writer.close)
    rescue.start()
    try:
        solver_shutdown.shutdown(pool, stopping=True)
        assert rescue.is_alive(), 'Manager needed the test to close the result pipe'
        assert future.done()
    finally:
        rescue.cancel()
        rescue.join()
        writer.close()


def finish_worker(marker):
    from multiprocessing.util import Finalize
    Finalize(None, marker.touch, exitpriority=1)
    Finalize(None, time.sleep, args=(.3,), exitpriority=2)


def test_completed_pool_allows_worker_cleanup_to_finish(tmp_path, monkeypatch):
    from stash_ai.recognition import solver_shutdown
    monkeypatch.setattr(solver_shutdown, 'GRACE_SECONDS', .01)
    marker = tmp_path / 'finalized'
    with Trials(Execution(2, 2, 1, 1024**3, 1024), None, {'seed_path': tmp_path / 'seed'}) as pool:
        pool.executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
        pool.executor.submit(finish_worker, marker).result(timeout=15)
    assert marker.exists()
