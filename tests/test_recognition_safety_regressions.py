"""Failure and recovery boundaries in the recognition pipeline."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
import uuid

import pytest
from PIL import Image

from stash_ai.recognition.config import defaults, load, plain
from stash_ai.recognition.database import APPLICATION_ID, FaceDatabase, SCHEMA, SCHEMA_VERSION, encoded
from stash_ai.recognition.publication import PendingRecognition
from tests.test_recognition_clustering import setup


def test_snapshot_stage_cleanup_preserves_checkpoint(tmp_path, monkeypatch):
    from stash_ai.recognition import rebuild
    from tests.test_recognition_replay_checkpoints import configured, selection, files
    config = configured(setup(tmp_path))
    original = Path.unlink
    failed = []

    def unlink(path, *args, **kwargs):
        if path.name.startswith('.manifest-') and (not failed):
            failed.append(str(path))
            raise OSError('staged name unlink failed after publication')
        return original(path, *args, **kwargs)
    with FaceDatabase(config.database) as state:
        selected = selection(state, config, count=1)
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'unlink', unlink)
            rebuild.rebuild_selected(state, selected, config)
        directory, manifest, generation = files(config)
        assert failed and (directory / 'current.json').exists() and generation.exists()


def test_incremental_stage_cleanup_preserves_checkpoint(tmp_path, monkeypatch):
    from stash_ai.recognition import rebuild
    from tests.test_recognition_replay_checkpoints import configured, selection, files
    config = configured(setup(tmp_path), rebuild_checkpoint_mode='incremental')
    original = Path.unlink
    failed = []

    def unlink(path, *args, **kwargs):
        if path.name.startswith('.manifest-') and (not failed):
            failed.append(str(path))
            raise OSError('staged name unlink failed after publication')
        return original(path, *args, **kwargs)
    with FaceDatabase(config.database) as state:
        selected = selection(state, config, count=1)
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'unlink', unlink)
            rebuild.rebuild_selected(state, selected, config)
        directory = Path(str(config.database) + '.rebuild-delta')
        manifest = json.loads((directory / 'current.json').read_text())
        generation = directory / manifest['generation']
        assert failed and (directory / 'current.json').exists() and generation.exists()


def test_wrong_destination_blocks_merge(tmp_path):
    from stash_ai.recognition.merge_publication import _reconcile
    from stash_ai.recognition.publication import save_operation
    config = load(root=tmp_path, device='cpu')
    with FaceDatabase(config.database) as state:
        tokens = {p: f'stash-ai-recognition:{state.installation}:{p}' for p in ['source', 'destination']}
        for p in tokens:
            state.connection.execute('INSERT INTO people VALUES (?,?,?,?,?,?)', (p, 'scope', 'ns', 1.0, '1' if p == 'source' else '2', tokens[p]))
        state.connection.commit()
        op = save_operation(state, scope='scope', scene='', person='source', kind='merge', target='2', payload=dict(source='1', destination='2', marker='marker'), precondition=dict(source_token=tokens['source'], destination_token=tokens['destination']), status='unknown')
        client = SimpleNamespace(find_token=lambda token: [dict(id='99', details='\n'.join([*tokens.values(), 'marker']))], lookup_performer=lambda key: None)
        with pytest.raises(PendingRecognition):
            _reconcile(state, client, state.connection.execute('SELECT * FROM publications WHERE id=?', (op,)).fetchone())
        assert state.connection.execute('SELECT status FROM publications WHERE id=?', (op,)).fetchone()[0] == 'unknown'


def test_quarantine_stops_input(tmp_path, monkeypatch):
    from tests.test_recognition_run import setup as prepare, run
    from stash_ai.runtime import shutdown
    config, client, services, _ = prepare(tmp_path, monkeypatch)
    finish = threading.Event()
    try:
        with pytest.raises(shutdown.ShutdownIncomplete):
            shutdown.quarantine(finish.is_set, finish)
        with pytest.raises(shutdown.ShutdownIncomplete):
            run(config, services, '1', '2', '3')
        assert not client.media_calls
    finally:
        finish.set()
        shutdown.require_idle()


def test_temporary_media_failure_retried():
    from requests import HTTPError
    from stash_ai.recognition.media import bounded_media
    from tests.helpers.recognition import Response
    calls = []

    class Busy(Response):
        status_code = 503

        def raise_for_status(self):
            raise HTTPError('temporary 503')

    def get(*a, **kw):
        calls.append(1)
        return Busy(b'busy') if len(calls) == 1 else Response(b'healthy')
    client = SimpleNamespace(url='http://stash/', http_retries=2, media=SimpleNamespace(get=get))
    assert bounded_media(client, 'http://stash/sprite', 1024, 1.) == b'healthy'
    assert len(calls) == 2


def test_ignore_pts_in_comment():
    from stash_ai.recognition.video import scene_timing
    log = b'  Duration: 00:00:02.00, start: 0.000000, bitrate: 100 kb/s\n    comment : pts_time:99\n[Parsed_showinfo_0] n:0 pts:0 pts_time:0\n'
    assert scene_timing(log, 0.)['actual_seconds'] == 0


def test_invalid_latest_does_not_hide_cached_selection(tmp_path):
    from stash_ai.recognition import rebuild_cache
    from stash_ai.recognition.config import digest
    config = load(root=tmp_path, device='cpu')
    with FaceDatabase(config.database) as state:
        cached = dict(format=2, fingerprint='selected-fingerprint')
        prefix = digest(['scope', 'ns'])
        state.connection.execute('INSERT INTO metadata VALUES (?,?)', ('identity-rebuild:' + prefix, '{'))
        state.connection.execute('INSERT INTO metadata VALUES (?,?)', ('identity-rebuild-cache:' + prefix + ':selected-fingerprint', encoded(cached)))
        assert rebuild_cache.lookup(state.connection, 'scope', 'ns', 'selected-fingerprint') == cached


def test_extra_unique_constraint_refused(tmp_path):
    path = tmp_path / 'state.sqlite3'
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA + 'CREATE UNIQUE INDEX unsupported_one_run_per_scope ON runs(scope);')
        db.execute(f'PRAGMA application_id={APPLICATION_ID}')
        db.execute(f'PRAGMA user_version={SCHEMA_VERSION}')
        db.execute('INSERT INTO metadata VALUES (?,?)', ('installation', str(uuid.uuid4())))
    with pytest.raises(ValueError, match='unique constraints'), FaceDatabase(path):
        pytest.fail('must refuse before writes')


def test_prior_uses_current_quality(tmp_path, monkeypatch):
    from tests.test_recognition_vtt_portraits import setup as prepare
    from tests.test_recognition_run import run
    from stash_ai.recognition.run import instance_scope
    from stash_ai.recognition.portraits import _current_prior, portrait_score
    config, client, services, _ = prepare(tmp_path, monkeypatch)
    assert run(config, services, '1') == 0
    with FaceDatabase(config.database) as state:
        old = state.connection.execute("SELECT * FROM portraits WHERE status='published'").fetchone()
        metadata = json.loads(old['metadata'])
        row = state.connection.execute('SELECT quality FROM observations WHERE id=?', (metadata['observation'],)).fetchone()
        quality = json.loads(row[0])
        quality['sharpness'] = 0
        if 'portrait_sharpness' in quality:
            quality['portrait_sharpness'] = 0
        state.connection.execute('UPDATE observations SET quality=? WHERE id=?', (encoded(quality), metadata['observation']))
        state.connection.commit()
        target = dict(person=old['person'], performer=metadata['performer'])
        current = _current_prior(state, old, client, config, instance_scope(client.url), target, None, None)
        assert current is not None
        retained = json.loads(current['metadata'])['quality']
        assert retained['sharpness'] == quality['sharpness']
        assert portrait_score(retained, config.data['portraits']) < portrait_score(metadata['quality'], config.data['portraits'])


def test_http_close_failure_recorded(tmp_path, monkeypatch):
    from tests.test_recognition_run import setup as prepare, run
    config, client, services, _ = prepare(tmp_path, monkeypatch)

    def fail():
        raise OSError('recognition HTTP close failed')
    client.close = fail
    with pytest.raises(OSError, match='HTTP close failed'):
        run(config, services, '1')
    with FaceDatabase(config.database) as state:
        assert state.connection.execute('SELECT status FROM runs').fetchone()[0] == 'failed'


def test_foreign_profile_protected(tmp_path, monkeypatch):
    from tests.test_recognition_model_cleanup import setup, inventory, cleanup, cleanup_args
    import uuid
    config, client, services, _ = setup(tmp_path, monkeypatch)
    with FaceDatabase(config.database) as state:
        other_installation = str(uuid.uuid4())
        assert other_installation != state.installation
    foreign = f'stash-ai-recognition:{other_installation}:{uuid.uuid4()}'
    client.profiles['890'] = dict(id='890', name='Other', details=foreign, image_path='')
    inventory(client)
    assert cleanup(cleanup_args(), config, services=services) == 0 and (not client.writes)
    assert cleanup(cleanup_args(apply=True), config, services=services) == 0
    assert not client.writes and '890' in client.profiles


def test_invalid_entry_blocked(tmp_path):
    from stash_ai.recognition.publication_queue import plan, debt, key
    import pytest
    with FaceDatabase(tmp_path / 'face.db') as state:
        db = state.connection
        db.execute('INSERT INTO metadata VALUES (?,?)', (key('another-scope', 'ns', '200'), '{'))
        assert plan(db, 'scope', 'ns', None, ['1'])[0]['status'] == 'blocked'
        assert debt(db, 'scope', 'ns', ['1'])['invalid_count'] == 1


def test_face_only_projection():
    from stash_ai.recognition.capacity import estimate
    from stash_ai.recognition.models import namespace
    from types import SimpleNamespace
    config = SimpleNamespace(data=defaults())
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE metadata(key TEXT,value TEXT);\n            CREATE TABLE scans(id TEXT,scope TEXT,namespace TEXT,scene TEXT,status TEXT);\n            CREATE TABLE observations(id TEXT,scan TEXT,cue INTEGER,embedding BLOB,crop BLOB,geometry TEXT,quality TEXT);\n            CREATE TABLE body_observations(id TEXT,scan TEXT,cue INTEGER,embedding BLOB,crop BLOB,geometry TEXT,quality TEXT);')
        db.execute('INSERT INTO scans VALUES (?,?,?,?,?)', ('s', 'scope', namespace(config), '1', 'complete'))
        db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?)', ('f', 's', 0, b'x' * 2048, b'y' * 64, '[]', '{}'))
        result = estimate(db, config, scenes=1, cues=1, positive_fraction=1, faces=2, bodies=0, overhead=1)
    assert result['components']['faces']['projected_bytes'] == 4232 and result['projected_current_evidence_bytes'] == 4232


def video_history(state, config, *, bad_json=False):
    image = BytesIO()
    with Image.new('RGB', (32, 32), 'red') as pixels:
        pixels.save(image, format='JPEG')
    data = image.getvalue()
    metadata = dict(quality=dict(face_isolation=1.), source_type='video', namespace='ns', scan='scan', observation='obs', requested_seconds=0.0, policy=plain(config.data['portraits']), identity_embedding={'dimensions': 4, 'values': [1.0, 0, 0, 0]})
    for identifier, blob, payload in [('old', data, encoded(metadata)), ('new', b'corrupt', '{' if bad_json else encoded(metadata))]:
        state.connection.execute('INSERT INTO portraits VALUES (?,?,?,?,?,?,?,?)', (identifier, 'scope', 'p', '1', payload, blob, hashlib.sha256(blob).hexdigest(), 'candidate'))
    state.connection.commit()


@pytest.mark.parametrize('bad_json', (True, False))
def test_corrupt_newest_falls_back_to_verified_cache(tmp_path, bad_json):
    from stash_ai.recognition.video_portrait_cache import reuse
    config = load(root=tmp_path, device='cpu')
    with FaceDatabase(config.database) as state:
        video_history(state, config, bad_json=bad_json)
        assert reuse(state, config, 'scope', dict(person='p', performer='1'), dict(scan='scan', id='obs'), '1', 0.0, 'ns', 'replacement', 'policy', []) is not None
        assert state.connection.execute("SELECT image FROM portraits WHERE id='old'").fetchone()[0].startswith(b'\xff\xd8')
