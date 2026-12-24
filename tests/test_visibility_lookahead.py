"""Synchronize actual CPU jobs with fake owner-only inference, without sleeps."""
from contextlib import closing
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace
import pytest
from PIL import Image

from stash_ai.recognition import scan_pipeline as pipeline, visibility
from stash_ai.recognition.config import plain
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.scanning import scan_scene
from tests.helpers.recognition import Backend, FACE, MediaClient
from tests.test_recognition_scanning import config


def settings(tmp_path):
    c = config(tmp_path)
    data = plain(c.data)
    data['execution'].update(scan_cpu_workers=3, recognizer_batch_size=4, detector_batch_size=1)
    data['detection']['min_visible_face_fraction'] = .5
    return replace(c, data=data)


def test_next_detection_overlaps_visibility_preparation_and_reuses_input(tmp_path, monkeypatch):
    cfg = settings(tmp_path)
    owner = get_ident()
    ready, second = Event(), Event()
    detected, prepared, measured = [], [], []
    original = pipeline._visibility_pixels

    def pixels(*args, **kwargs):
        assert get_ident() != owner
        prepared.append(1)
        ready.set()
        assert second.wait(10)
        return original(*args, **kwargs)

    def detect(image):
        assert get_ident() == owner
        detected.append(1)
        if len(detected) == 2:
            assert ready.wait(10)
            second.set()
        return [FACE]

    def infer(inputs):
        assert get_ident() == owner
        measured.append(len(inputs))
        return [dict(visible_face_fraction=.9, visibility=dict(contract=visibility.CONTRACT_ID)) for _ in inputs]

    monkeypatch.setattr(pipeline, '_visibility_pixels', pixels)
    client, backend = MediaClient(count=3), Backend()
    backend.detect = detect
    with FaceDatabase(cfg.database) as state, SpriteInput(client, client.scene, cfg) as source:
        scan_scene(state, 'scope', client.scene, cfg, 'ns', source, lambda: backend,
                   visibility=SimpleNamespace(measure_prepared_many=infer))
        assert measured == [3] and len(prepared) == 3
        assert state.connection.execute('SELECT count(*) FROM observations WHERE rejected IS NULL').fetchone()[0] == 3


@pytest.mark.parametrize('fail', [False, True])
def test_prepares_next_visibility_chunk_while_owner_runs_first(tmp_path, monkeypatch, fail):
    cfg = settings(tmp_path)
    owner = get_ident()
    next_ready, first_started = Event(), Event()
    calls = []

    def pixels(image, entry, config, backend):
        assert get_ident() != owner
        if entry['face'] == 8:
            next_ready.set()
            assert first_started.wait(10)
        return entry['face']

    def infer(values):
        assert get_ident() == owner
        calls.append(values)
        assert next_ready.wait(10)
        first_started.set()
        if fail:
            raise RuntimeError('failed visibility')
        return values

    monkeypatch.setattr(pipeline, '_visibility_pixels', pixels)
    with closing(pipeline.CpuStage(3, 64 << 20)) as stage, Image.new('RGB', (32, 32)) as image:
        rows = [dict(face=i, reason=None, visibility_input=None) for i in range(12)]
        def evaluate():
            return pipeline.cue_visibility([(0, None, image)], [rows],
                                            SimpleNamespace(measure_prepared_many=infer), cfg, stage)
        if fail:
            with pytest.raises(RuntimeError, match='failed visibility'):
                evaluate()
        else:
            result = evaluate()
            assert [result.measure(image, row['face']) for row in rows] == list(range(12))
            assert calls == [list(range(8)), list(range(8, 12))]
        assert stage.bytes == 0 and not stage.images and not stage.pending


def test_planning_does_not_initialize_lazy_session(tmp_path):
    cfg = settings(tmp_path)
    def unexpected(*args):
        pytest.fail('must not acquire visibility while planning worker tasks')
    lazy = visibility.LazyVisibility(cfg, {}, unexpected)
    with closing(pipeline.CpuStage(2, 64 << 20)) as stage:
        assert pipeline._early_visibility(lazy, cfg, stage) == 0
        assert lazy.model is None
