from contextlib import closing, ExitStack
from threading import get_ident
import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import kim_blur, kim_window
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.person_collection import PersonCollector
from stash_ai.recognition.scan_pipeline import CpuStage
from stash_ai.recognition.scanning import scan_scene
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_body_collection import Persons, settings


def model(c, batch, fail=False):
    pytest.importorskip('torch')
    c.data['execution'].update(kim_batch_size=batch, scan_cpu_workers=2)
    c.data['sapiensid']['pose']['batch_size'] = 1
    c.data['sapiensid']['collection'].update(measure_kim_blur=True)
    instance = Persons(1, masks=True)
    instance.detect_many = lambda frames: None
    estimator = instance.kim_blur = kim_blur.Estimator(c)
    estimator.model, estimator.device = True, 'cpu'
    calls = []
    owner = get_ident()

    def infer(pixels):
        assert get_ident() == owner
        calls.append(len(pixels))
        if fail:
            raise RuntimeError('Kim inference failed')
        return [np.full_like(p, [0.5, 0.3, 0.2], dtype=np.float32).transpose(2, 0, 1) for p in pixels]
    estimator._infer = infer
    return instance, calls


@pytest.mark.parametrize('batch,expected', [(1, [1,1,1]), (2, [2,1]), (4, [3])])
def test_three_detector_windows_flush_one_ordered_tail(tmp_path, batch, expected):
    c = settings(tmp_path)
    instance, calls = model(c, batch)
    client = MediaClient()
    with closing(PersonCollector(c, {}, lambda *_: instance)) as task, FaceDatabase(c.database) as state:
        with SpriteInput(client, client.scene, c) as source:
            scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
            assert task.enrich(state.connection, scan, source) == 3
        assert calls == expected
        assert task.pending_bytes() == 0
        assert [r[0] for r in state.connection.execute('SELECT cue FROM body_cues ORDER BY rowid')] == [0,1,2]


def test_model_failure_leaves_no_leases_or_partial_cues(tmp_path):
    c = settings(tmp_path)
    instance, _ = model(c, 4, fail=True)
    client = MediaClient()
    with closing(PersonCollector(c, {}, lambda *_: instance)) as task, FaceDatabase(c.database) as state:
        with SpriteInput(client, client.scene, c) as source:
            scan, _ = scan_scene(state, 'scope', client.scene, c, 'ns', source, Backend)
            with pytest.raises(RuntimeError, match='Kim inference failed'):
                task.enrich(state.connection, scan, source)
        assert not task.pending_bytes() and task.quality_batch is None
        assert not state.connection.execute('SELECT 1 FROM body_cues').fetchone()


def test_shape_grouping_preserves_empty_cues_and_missing_masks(tmp_path):
    c = settings(tmp_path)
    instance, calls = model(c, 4)
    with closing(CpuStage(2, 16 << 20)) as stage, ExitStack() as stack:
        frames, masks = [], []
        for width in (20, 75, None, 20, 20):
            image = stack.enter_context(Image.new('RGB', (100, 100)))
            person = dict(bounds=[0,0,width,50])
            frames.append((None, None, None, image, None, None, None, [person] if width else []))
            masks.append({id(person): (np.ones((50,width), bool), width*50) if width and len(masks)!=3 else None})
        result = kim_window.measurements(c, instance, stage, frames, masks)
        assert [len(row) for row in result] == [1,1,0,1,1]
        assert result[3][0]['status'] == 'mask_unavailable'
        assert calls == [2,1]
        assert result[0][0] == result[4][0]
        assert result[1][0]['size'] == [75,50]
        assert stage.bytes == 0
