"""Owner thread, sparse input, repeatability and first-pass stage boundaries."""
from threading import get_ident
from types import SimpleNamespace
import pytest
from PIL import Image

from stash_ai.recognition import gpu_memory, inference_cache, resident_models
from stash_ai.recognition.config import defaults, validate
from stash_ai.recognition.config_layout import v2_document
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.person_collection import PersonCollector
from stash_ai.recognition.rf_detector_pass import prime
from stash_ai.recognition.sapiensid_backend import SapiensIDFaces
from stash_ai.recognition.scanning import scan_scene
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import settings, Persons


class Frames:
    def __init__(self):
        self.seen = []
        self.closed = False

    def frames_indices(self, indices):
        try:
            for i in indices:
                self.seen.append(i)
                with Image.new('RGB', (32, 32 if i != 4 else 36), (i, 0, 0)) as image:
                    yield i, None, image
        finally:
            self.closed = True


def config(tmp_path):
    cfg = settings(tmp_path)
    cfg.data['execution'].update(rf_detector_prepass=True, gpu_model_policy='sequential',
                                 inference_cache_bytes=16 << 20)
    cfg.data['sapiensid']['pose'].update(detector='rfdetr_xl', batch_size=2)
    return cfg


def detector(cfg, events, fail=False):
    torch = pytest.importorskip('torch')
    model = object.__new__(SapiensIDFaces)
    model.owner, model.config, model.device = get_ident(), cfg, 'cpu'

    def predict(source, **options):
        assert get_ident() == model.owner
        events.append([image.getpixel((0, 0))[0] for image in source])
        if fail:
            raise RuntimeError('first pass failed')
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor([[0., 0., 20., 25.]]),
                                                       conf=torch.tensor([.9])),
                                reserve_parents=torch.tensor([-1])) for _ in source]

    def load():
        events.append('open')
        return SimpleNamespace(predict=predict, close=lambda: events.append('close'))

    model.pose = resident_models.Stage('person_detector', load, 'cpu')
    return model


def test_sparse_prepass_retains_raw_boxes_and_releases_only_cold_models(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    events, source = [], Frames()
    monkeypatch.setattr(gpu_memory, 'reclaim', lambda: events.append('reclaim'))
    with resident_models.scope(cfg), inference_cache.scope(cfg):
        model = detector(cfg, events)
        model.encoder = resident_models.Stage('person_encoder', None, 'cpu')
        model.encoder.model = SimpleNamespace(close=lambda: events.append('encoder closed'))
        prime(model, cfg, source, {6, 4, 3, 0, 2})
        assert source.closed and source.seen == [0, 2, 3, 4, 6]
        assert events == ['encoder closed', 'reclaim', 'open', [0, 2], [3], [4], [6], 'close', 'reclaim']
        assert model.pose.model is None
        events.clear()
        model.encoder.model = SimpleNamespace(close=lambda: events.append('encoder closed'))
        prime(model, cfg, source, {6, 0})
        with Image.new('RGB', (32, 32), (6, 0, 0)) as image:
            result = model._predict_pose([image])[0]
            assert result.reserve_parents.tolist() == [-1]
            assert result.boxes.xyxy.tolist() == [[0., 0., 20., 25.]]
            assert not events
            image.putpixel((0, 0), (7, 0, 0))
            model._predict_pose([image])
            assert events == ['open', [7]]
        model.pose.close()
        model.encoder.close()


def test_detector_failure_closes_queued_crops_and_never_opens_pose(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    events, source = [], Frames()
    monkeypatch.setattr(gpu_memory, 'reclaim', lambda: events.append('reclaim'))
    with resident_models.scope(cfg), inference_cache.scope(cfg):
        model = detector(cfg, events, fail=True)
        with pytest.raises(RuntimeError, match='first pass failed'):
            prime(model, cfg, source, set(range(5)))
        assert source.closed and source.seen == [0, 1]
        assert events == ['open', [0, 1], 'close', 'reclaim']
        assert model.pose.model is None


@pytest.mark.parametrize('change', ['off', 'phase', 'no_cache', 'tiny_cache', 'other_detector', 'no_collection'])
def test_fallback_does_not_open_source(tmp_path, change):
    cfg = config(tmp_path)
    ex = cfg.data['execution']
    if change == 'off':
        ex['rf_detector_prepass'] = False
    elif change == 'phase':
        ex['gpu_model_policy'] = 'phase'
    elif change in ('no_cache', 'tiny_cache'):
        ex['inference_cache_bytes'] = 0 if change == 'no_cache' else 65536
    elif change == 'other_detector':
        cfg.data['sapiensid']['pose']['detector'] = 'yolo'
    else:
        cfg.data['sapiensid']['collection']['enabled'] = False
    source, events = Frames(), []
    with resident_models.scope(cfg), inference_cache.scope(cfg):
        prime(detector(cfg, events), cfg, source, set(range(100)))
        assert not source.seen and not events


def test_real_enrichment_uses_first_pass_before_geometry_and_skips_complete_cues(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    client, events = MediaClient(), []
    monkeypatch.setattr(gpu_memory, 'reclaim', lambda: events.append('reclaim'))
    with resident_models.scope(cfg), inference_cache.scope(cfg), FaceDatabase(cfg.database) as state, \
            SpriteInput(client, client.scene, cfg) as source:
        scan, _ = scan_scene(state, 'scope', client.scene, cfg, 'ns', source, Backend)
        raw, model = detector(cfg, events), Persons(0)
        model.pose, model._predict_pose_raw, model.config, model.device = raw.pose, raw._predict_pose_raw, cfg, 'cpu'

        def detect_many(frames):
            events.append('geometry')
            raw._predict_pose([image for image, _ in frames])
            assert raw.pose.model is None

        model.detect_many = detect_many
        collector = PersonCollector(cfg, {}, lambda *args: model)
        assert collector.enrich(state.connection, scan, source) == 3
        assert events.count('open') == 1
        assert events.index('close') < events.index('reclaim') < events.index('geometry')
        events.clear()
        assert collector.enrich(state.connection, scan, source) == 0
        assert not events
        collector.close()


def test_opt_in_and_strict_validation():
    data = defaults()
    assert v2_document(data)['execution']['scan']['rf_detector_prepass'] is False
    data['execution']['rf_detector_prepass'] = 1
    with pytest.raises(ValueError, match='rf_detector_prepass'):
        validate(data)
