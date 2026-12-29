"""A failed write, a missing cue or a cancellation must leave a resumable prefix."""
from contextlib import closing
import sqlite3

import pytest

from stash_ai.recognition import future_crowd, scan_writes
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.person_collection import PersonCollector
from stash_ai.recognition.scanning import scan_scene
from stash_ai.runtime.cancellation import Cancellation, Cancelled, use
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import settings
from tests.test_recognition_person_collection import Person


def config(tmp_path, workers=1):
    result = settings(tmp_path)
    result.data['sapiensid']['collection']['enabled'] = False
    result.data['execution'].update(scan_cpu_workers=workers, detector_batch_size=1,
                                    recognizer_batch_size=1, prefetch_frames=0)
    return result


def checkpoint(db):
    assert not db.in_transaction
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    return tuple(db.execute('SELECT status, cursor FROM scans').fetchone())


def retry(state, c, client, source, remaining):
    backend = Backend()
    progress = []
    scan, hit = scan_scene(state, 'scope', client.scene, c, 'ns', source, lambda: backend,
                           progress=lambda **kw: progress.append(kw['scanned']))
    assert not hit and backend.calls == remaining
    assert checkpoint(state.connection) == ('complete', 3)
    assert progress == list(range(4 - remaining, 4))
    assert [r[0] for r in state.connection.execute('SELECT cue FROM observations ORDER BY cue')] == [0, 1, 2]
    assert scan_scene(state, 'scope', client.scene, c, 'ns', source, lambda: pytest.fail('cache miss')) == (scan, True)


@pytest.mark.parametrize('workers', [1, 2])
def test_interrupted_sqlite_checkpoint_is_not_retried_in_cleanup(tmp_path, monkeypatch, workers):
    c, client = config(tmp_path, workers), MediaClient()
    original, attempts = scan_writes.write, []

    def interrupted(db, batch, collector):
        attempts.append(batch[1])
        if len(attempts) == 1:
            with db:
                db.execute('UPDATE scans SET cursor=1')
                raise KeyboardInterrupt('write interrupted')
        return original(db, batch, collector)

    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source:
        with monkeypatch.context() as patch:
            patch.setattr(scan_writes, 'write', interrupted)
            with pytest.raises(KeyboardInterrupt, match='write interrupted'):
                scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        assert attempts == [1]
        assert checkpoint(state.connection) == ('partial', 0)
        assert not state.connection.execute('SELECT 1 FROM observations').fetchone()
        retry(state, c, client, source, 3)


@pytest.mark.parametrize('indices', [[0], [0, 2], [0, 0, 1, 2]])
def test_scan_rejects_short_and_nonsequential_cue_streams(tmp_path, monkeypatch, indices):
    c, client = config(tmp_path), MediaClient()
    c.data['execution']['prefetch_frames'] = 2
    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source:
        with monkeypatch.context() as patch:
            patch.setattr(source, 'frames', lambda start: source.frames_indices(indices))
            with pytest.raises(ValueError, match='VTT cue'):
                scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        assert checkpoint(state.connection) == ('partial', 1)
        retry(state, c, client, source, 2)


@pytest.mark.parametrize('failure', ['cancel', 'oom'])
def test_cancel_and_memory_error_preserve_the_durable_prefix(tmp_path, failure):
    c, client, token = config(tmp_path), MediaClient(independent=True), Cancellation()

    class Failing(Backend):
        def embed(self, image, face):
            if self.calls and failure == 'oom':
                raise MemoryError('out of memory')
            return super().embed(image, face)

    def update(completed, **kwargs):
        if completed == 1 and failure == 'cancel':
            token.cancel()

    def measurements(db):
        rows = [tuple(r) for r in db.execute('SELECT id,cue,geometry,quality,embedding FROM observations ORDER BY cue')]
        maps = [tuple(r) for r in db.execute("SELECT key,value FROM metadata WHERE key LIKE 'cue-%' ORDER BY key")]
        return rows, maps

    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source:
        backend = Failing()
        with use(token), pytest.raises(Cancelled if failure == 'cancel' else MemoryError):
            scan_scene(state, 'scope', client.scene, c, 'ns', source, lambda: backend, frame_progress=update)
        assert checkpoint(state.connection) == ('partial', 1)
        assert backend.calls == 1 and backend.closed
        retry(state, c, client, source, 2)
        with FaceDatabase(tmp_path / 'clean') as other:
            scan_scene(other, 'scope', client.scene, c, 'ns', source, Backend)
            assert measurements(state.connection) == measurements(other.connection)


def test_failed_body_checkpoint_is_not_retried_in_finally(tmp_path, monkeypatch):
    c, client, model = config(tmp_path), MediaClient(), Person()
    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source, \
            closing(PersonCollector(c, {}, lambda *args: model)) as collector:
        db = state.connection
        scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        original, attempts = collector.write_records, []

        def interrupted(conn, rows):
            original(conn, rows)
            attempts.append(len(rows))
            if len(attempts) == 1:
                raise KeyboardInterrupt('write interrupted')

        with monkeypatch.context() as patch:
            patch.setattr(collector, 'write_records', interrupted)
            with pytest.raises(KeyboardInterrupt, match='write interrupted'):
                collector.enrich(db, scan, source)
        assert attempts == [1]
        assert not db.in_transaction and not db.execute('SELECT 1 FROM person_evidence').fetchone()
        assert collector.enrich(db, scan, source) == 3
        assert collector.enrich(db, scan, source) == 0


def test_last_body_write_failure_does_not_replace_primary_inference_error(tmp_path, monkeypatch):
    c, client, model = config(tmp_path), MediaClient(), Person()
    c.data['execution']['checkpoint_cues'] = 3
    model.fail = True
    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source, \
            closing(PersonCollector(c, {}, lambda *args: model)) as collector:
        scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)

        def full(conn, rows):
            raise sqlite3.OperationalError('disk full')

        monkeypatch.setattr(collector, 'write_records', full)
        with pytest.raises(RuntimeError, match='broken inference') as error:
            collector.enrich(state.connection, scan, source)
        assert any('disk full' in note for note in error.value.__notes__)


@pytest.mark.parametrize('failure', ['short', 'cancel'])
def test_body_resume_does_not_certify_undelivered_cues(tmp_path, monkeypatch, failure):
    c, client, token = config(tmp_path), MediaClient(), Cancellation()
    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source, \
            closing(PersonCollector(c, {}, Person)) as collector:
        db = state.connection
        scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        frames = source.frames_indices

        def incomplete(indices):
            yield from frames(indices[:1])
            if failure == 'cancel':
                token.cancel()
                yield from frames(indices[1:])

        with monkeypatch.context() as patch, use(token):
            patch.setattr(source, 'frames_indices', incomplete)
            with pytest.raises(Cancelled if failure == 'cancel' else ValueError):
                collector.enrich(db, scan, source)
        assert collector.missing_cues(db, scan, 3) == {1, 2}
        assert collector.enrich(db, scan, source) == 2
        assert collector.enrich(db, scan, source) == 0


def test_future_crowd_missing_frame_does_not_write_a_success_generation(tmp_path, monkeypatch):
    c, client, retried = settings(tmp_path), MediaClient(), []
    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source, \
            closing(PersonCollector(c, {}, Person)) as collector:
        db = state.connection
        scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        monkeypatch.setattr(future_crowd, 'plans', lambda *args: [(1, [], 0, None, 'stamp')])
        monkeypatch.setattr(future_crowd, '_retry', lambda *args, **kw: retried.append(args[4]))
        with monkeypatch.context() as patch:
            patch.setattr(source, 'frames_indices', lambda indices: (x for x in []))
            with pytest.raises(ValueError, match='VTT cue'):
                future_crowd.recover(collector, db, scan, source)
        for _ in range(2):
            future_crowd.recover(collector, db, scan, source)
        assert retried == [1]


def test_person_crop_backfill_rejects_missing_input_and_retries_only_the_gap(tmp_path, monkeypatch):
    c, client = config(tmp_path), MediaClient()
    c.data['sapiensid']['storage']['retain_person_crops'] = False
    with FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source, \
            closing(PersonCollector(c, {}, Person)) as collector:
        db = state.connection
        scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        assert collector.enrich(db, scan, source) == 3
        c.data['sapiensid']['storage']['retain_person_crops'] = True
        frames = source.frames_indices
        with monkeypatch.context() as patch:
            patch.setattr(source, 'frames_indices', lambda indices: frames(indices[:1]))
            with pytest.raises(ValueError, match='Missing VTT cue'):
                collector.enrich(db, scan, source)
        assert db.execute('SELECT COUNT(crop) FROM person_evidence').fetchone()[0] == 1
        assert collector.enrich(db, scan, source) == 0
        assert db.execute('SELECT COUNT(crop) FROM person_evidence').fetchone()[0] == 3
