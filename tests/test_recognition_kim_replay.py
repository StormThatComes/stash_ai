"""Kim measurement replay, batch fallback and diagnostics."""
from dataclasses import replace
import json
from types import SimpleNamespace
import pytest
import numpy as np
from stash_ai.recognition.config import defaults, plain
from stash_ai.recognition.database import FaceDatabase
from tests.test_recognition_kim_blur import record


def test_kim_group_mismatch(tmp_path):
    from tests.test_recognition_identity_inspector import scene_fixture
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.scene_inspection import SceneReader
    from stash_ai.recognition.rejection_summary import summary
    from stash_ai.recognition.body_observations import contract
    config, _ = scene_fixture(tmp_path)
    config = replace(config, data=plain(config.data))
    config.data['detection'].update(max_kim_blur=0.3, max_kim_motion=0.35, max_kim_defocus=0.1)
    config.data['sapiensid']['collection'].update(max_kim_blur=0.49, max_kim_motion=0.375, max_kim_defocus=0.1)
    with FaceDatabase(config.database) as state, state.connection as db:
        db.execute('UPDATE scans SET policy_sha=?', (scan_identity(config, namespace(config)),))
        db.execute('UPDATE body_observations SET contract=?', (contract(config),))
        db.execute("UPDATE observations SET rejected='face_kim_blur',quality=? WHERE id='rejected-face'", (json.dumps(dict(kim_blur=record())),))
        db.execute("UPDATE body_observations SET rejected='person_kim_blur',quality=? WHERE id='rejected-body'", (json.dumps(dict(quality=dict(kim_blur=record()))),))
        scan = db.execute("SELECT scan FROM observations WHERE id='rejected-face'").fetchone()[0]
        counters = summary(db, scan, config)
    groups = SceneReader(config, '2').catalogue()['unassigned_groups']
    assert counters['face']['face_kim_motion'] == 1
    assert any((g['state'] == 'face_kim_motion' for g in groups))


def test_kim_calibration_mismatch(tmp_path):
    from benchmarks.calibrate_sharpness import calibrate
    from stash_ai.recognition import kim_policy
    config = defaults()
    config['detection'].update(sharpness_mode='legacy', min_sharpness=0, measure_kim_blur=True, max_kim_motion=0.35)
    q = dict(sharpness=90, sharpness_pixels=120, kim_blur=record())
    row = ('motion', q)
    training = [('sharp', dict(q, kim_blur=record(sharp=0.8, motion=0.1, defocus=0.1, blur=0.2))), row]
    result = calibrate({'face': dict(train=training, holdout=[row])}, config, 0)['face']['configured']
    failure = kim_policy.failure(q['kim_blur'], config['detection'])
    assert failure == 'kim_motion' and result['holdout']['labels']['motion']['rejected'] == 1


def test_batch_order_oom_and_cache_reuse(tmp_path):
    torch = pytest.importorskip('torch')
    from stash_ai.recognition import kim_blur, inference_cache
    cfg = SimpleNamespace(data=defaults(), database=tmp_path/'faces.sqlite')
    cfg.data['models']['device'] = 'cpu'
    cfg.data['execution'].update(kim_batch_size=4, inference_cache_bytes=2**20)
    model = kim_blur.Estimator(cfg)
    calls = []

    def infer(x):
        calls.append(len(x))
        if len(x) > 1:
            raise torch.cuda.OutOfMemoryError()
        return x / 255.

    model.device, model.model = torch.device('cpu'), infer
    entries = [kim_blur.prepare(np.full((h, 15, 3), v, np.uint8), None, 'test')
               for h, v in [(12, 12), (40, 40), (15, 15)]]
    with inference_cache.scope(cfg):
        first = model.measure_many(entries)
    assert calls == [2, 1, 1, 1]
    assert [r['motion'] for r in first] == pytest.approx([12/255, 40/255, 15/255])
    cfg.data['detection']['max_kim_motion'] = .05
    calls.clear()
    with inference_cache.scope(cfg):
        assert model.measure_many(entries) == first
    assert not calls
