from contextlib import closing
from threading import Event

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import body_collection
from stash_ai.recognition.inference_cache import Store, using
from stash_ai.recognition.person_collection import PersonCollector
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.scanning import scan_scene
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import Persons, settings
from tests.test_recognition_body_mask_overlap import person


@pytest.mark.parametrize('fail', [False, True])
def test_one_window_overlaps_next_pose_and_cleans_up(tmp_path, monkeypatch, fail):
    cfg = settings(tmp_path)
    cfg.data['execution']['scan_cpu_workers'] = 2
    cfg.data['sapiensid']['pose']['batch_size'] = 1
    started, release = Event(), Event()
    calls = []
    original = body_collection.quality
    def quality(*args, **kwargs):
        started.set()
        assert release.wait(10)
        if fail:
            raise RuntimeError('quality failure')
        return original(*args, **kwargs)
    monkeypatch.setattr(body_collection, 'quality', quality)

    class Model(Persons):
        def detect_many(self, frames):
            calls.append(len(frames))
            if len(calls) == 2:
                assert started.wait(10)
                release.set()

    client = MediaClient()
    with closing(PersonCollector(cfg, {}, lambda *_: Model(1))) as collector, FaceDatabase(cfg.database) as state:
        with SpriteInput(client, client.scene, cfg) as source:
            scan, _ = scan_scene(state, 'scope', client.scene, cfg, 'ns', source, Backend)
            if fail:
                with pytest.raises(RuntimeError, match='quality failure'):
                    collector.enrich(state.connection, scan, source)
            else:
                assert collector.enrich(state.connection, scan, source) == 3
            assert len(calls) >= 2
            assert collector.pending_bytes() == 0
            assert collector.quality_batch is None
            cues = [r[0] for r in state.connection.execute('SELECT cue FROM body_cues ORDER BY rowid')]
            assert cues == ([] if fail else [0, 1, 2])


def test_masked_cache_keeps_only_pixel_work_and_invalidates_changed_masks(tmp_path, monkeypatch):
    mask = np.indices((32, 32))[1] < 16
    policy = dict(min_person_pixels=1, min_keypoints=1, min_sharpness=0, max_overlap=1)
    original, calls = body_collection._pixels, []
    def probe(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(body_collection, '_pixels', probe)
    with closing(Store(tmp_path/'cache', 8*1024**2)) as cache, using(cache), Image.new('RGB',(32,32)) as img:
        def measure():
            p = person([0, 0, 32, 32], mask)
            return body_collection.quality(img, p, [p], policy)
        first = measure()
        policy['min_person_pixels'] = 48
        next_value, reason = measure()
        assert reason == 'person_pixels' and first[0] == next_value
        assert len(calls) == 1
        mask[0, 0] = False
        measure()
        img.putpixel((1, 1), (255, 0, 0))
        measure()
        assert len(calls) == 3


@pytest.mark.parametrize('kim', [False, True])
def test_collection_records_all_rejections_without_changing_measurement(tmp_path, monkeypatch, kim):
    from types import SimpleNamespace
    from stash_ai.recognition import kim_blur, kim_policy

    cfg = settings(tmp_path)
    policy = cfg.data['sapiensid']['collection']
    policy.update(min_person_pixels=48, min_keypoints=1, measure_kim_blur=kim,
                  max_kim_motion=.4 if kim else 0., max_kim_blur=.6 if kim else 0.)
    detection = person([0, 0, 32, 32])
    detection['keypoints'] = [[-1., -1.]] * 17
    with Image.new('RGB', (32, 32)) as image:
        measured, reason = body_collection.quality(image, detection, [detection], policy)
    assert reason == 'person_pixels'
    assert 'collection_failures' not in measured
    record = dict(method=kim_policy.METHOD, status='measured', sharp=.2, motion=.5, defocus=.3, blur=.8)
    monkeypatch.setattr(kim_blur, 'grouped', lambda *_: [record])
    items = []
    pipeline = SimpleNamespace(collect_items=lambda db, image, batch: items.extend(batch))
    body_collection.collect(pipeline, None, SimpleNamespace(), cfg, '00000000-0000-0000-0000-000000000001',
                            0, 0., None, [], [], captured=([detection], [], [(measured, reason)]))
    metadata = items[0][0][1]
    expected = ['person_pixels', 'person_keypoints']
    if kim:
        expected.extend(['person_kim_blur', 'person_kim_motion'])
    assert metadata['quality']['collection_failures'] == expected
    assert metadata['identity_rejection'] == ('person_kim_motion' if kim else 'person_pixels')
    assert 'collection_failures' not in measured
