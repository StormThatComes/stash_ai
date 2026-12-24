"""Run the real cue writer and lazy adapters with a tiny deterministic CPU encoder."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from stash_ai.recognition import deferred_body, gpu_memory, inference_cache, resident_models
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.person_collection import PersonCollector
from stash_ai.recognition.scanning import scan_scene
from stash_ai.recognition.media import SpriteInput
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import settings, Persons


class Fake:
    def __init__(self, events):
        self.events = events
        self.fail = False

    def embed_prepared(self, values):
        self.events.append(('encoder', len(values)))
        if self.fail:
            raise RuntimeError('failed encoder')
        return [np.eye(1, 4096, int(v[1][0, 0, 0] > 0), dtype=np.float32)[0] for v in values]

    def close(self):
        self.events.append('encoder closed')


def setup(config, events):
    model = Persons(1, masks=True)
    model.pose = resident_models.Stage('person_detector', None, 'cpu')
    model.pose.model = SimpleNamespace(close=lambda: events.append('detector closed'))
    inner = resident_models.Stage('pose_refiner', None, 'cpu')
    inner.model = SimpleNamespace(close=lambda: events.append('pose closed'))
    model.pose_refiner = SimpleNamespace(model=inner, close=inner.close)
    model.kim_blur = SimpleNamespace(close=lambda: events.append('kim closed'))
    encoder = Fake(events)
    model.encoder = resident_models.Encoder(config, lambda: encoder, 'cpu')
    model.embed_inputs = model.encoder.embed_prepared
    model.detect_many = lambda frames: events.append('detect')
    return PersonCollector(config, {}, lambda *args: model), encoder


@pytest.mark.parametrize('limit', [1, 32 << 20])
def test_scene_releases_geometry_before_first_miss_and_resumes(tmp_path, monkeypatch, limit):
    pytest.importorskip('torch')
    c = settings(tmp_path)
    c.data['execution'].update(gpu_model_policy='sequential', deferred_body_bytes=limit)
    c.data['sapiensid']['storage']['retain_body_masks'] = True
    events, client = [], MediaClient()
    monkeypatch.setattr(gpu_memory, 'reclaim', lambda: events.append('reclaim'))
    with resident_models.scope(c), FaceDatabase(c.database) as state, SpriteInput(client, client.scene, c) as source:
        scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
        collector, encoder = setup(c, events)
        encoder.fail = True
        with pytest.raises(RuntimeError, match='failed encoder'):
            collector.enrich(state.connection, scan, source)
        assert not state.connection.execute('SELECT 1 FROM body_cues').fetchone()
        assert collector.pipeline is None
        events.clear()
        collector, _ = setup(c, events)
        assert collector.enrich(state.connection, scan, source) == 3
        assert events.index('pose closed') < events.index('reclaim') < events.index(('encoder', 2))
        assert events.index('detector closed') < events.index('kim closed')
        assert events[-2:] == ['encoder closed', 'reclaim']
        assert state.connection.execute('SELECT count(*) FROM body_cues').fetchone()[0] == 3
        assert state.connection.execute('SELECT count(*) FROM body_quality_masks').fetchone()[0] == 3
        assert collector.enrich(state.connection, scan, source) == 0
        collector.close()


def test_hits_skip_spooling_and_encoder_and_misses_keep_probe_metadata(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    c = settings(tmp_path)
    c.data['execution'].update(gpu_model_policy='sequential', deferred_body_bytes=1,
                               inference_cache_bytes=16 << 20)
    events, published = [], []
    monkeypatch.setattr(gpu_memory, 'reclaim', lambda: None)
    a = (torch.zeros(2), torch.ones(1, 22, 2), torch.ones(5, dtype=torch.bool))
    b = (a[0], -a[1], a[2])
    with resident_models.scope(c), inference_cache.scope(c):
        for warm in (False, True):
            events.clear()
            collector, _ = setup(c, events)
            collector._load()
            collector._write = lambda db, rows: published.append(rows)
            with deferred_body.separate(collector):
                pipeline = collector.pipeline
                work = pipeline.deferred
                first, second = work.stage([a, b])
                work.seal([['one', dict(_body={}, _probe=second,
                                       quality=dict(foreground_probe=dict(mode='enforce'))), first, b'png']])
                assert work.spool.spilled != warm
                assert bool(work.spool.size) != warm
                if not warm:
                    path = Path(work.spool.stream.name)
                assert not events
            assert not path.exists()
            assert bool(events) != warm
            assert published[-1][0][3] == b'png'
            assert published[-1][0][1]['quality']['query_only_reason'] == 'foreground_probe_inconsistent'
            assert '_probe' not in published[-1][0][1]
            collector.close()
    assert np.array_equal(published[0][0][2], published[1][0][2])


def test_corrupt_spilled_input_is_never_used():
    store = deferred_body.Spool(1)
    try:
        index = store.put(b'I', (np.ones(2),))
        store.stream.seek(-1, 2)
        store.stream.write(b'X')
        with pytest.raises(ValueError, match='payload'):
            store.read(index)
    finally:
        store.close()
