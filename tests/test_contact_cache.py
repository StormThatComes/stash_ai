"""Cached RF evidence must leave current budgets and decisions intact."""
from contextlib import closing, contextmanager
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from stash_ai.recognition import (contact_profile, detection_phases, inference_cache, profiling,
                                  rf_contact_mesh, rf_contact_parts, rf_contact_rtmo, sam_3d_body_passes)
from stash_ai.recognition.refinement_budget import budget
from tests.test_rf_mesh_prompts import pipeline
from tests.test_rf_mesh_quality import BOX, body, pose_points, mask


@pytest.fixture
def cache(tmp_path):
    with closing(inference_cache.Store(tmp_path/'cache', 32 << 20)) as store, inference_cache.using(store):
        yield store


def test_repeated_rtmo_and_parts_skip_acquire_without_skipping_budget(cache):
    torch = pytest.importorskip('torch')
    workflow, _ = pipeline(max_retry_jobs_per_cue=4)
    calls = []

    def rtmo(im, **kw):
        calls.append('rtmo')
        return [NS(keypoints=NS(xy=torch.zeros(1, 17, 2), conf=torch.ones(1, 17)),
                   boxes=NS(conf=torch.ones(1)))]

    workflow.contact_rtmo = NS(predict=rtmo)
    workflow.contact_parts = NS(predict=lambda im: calls.append('parts') or np.zeros((10, 16), np.uint8))
    for i in range(2):
        with Image.new('RGB', (160, 100)) as im, profiling.pipeline_scope(True):
            state = NS(workflow=workflow, image=im, settings=workflow.settings)
            labels = rf_contact_parts.labels(state)
            assert not labels.any()
            labels[:] = 1
            views = rf_contact_rtmo.views(state, reserve=1)
            assert [v[0] for v in views] == [0, 180]
            assert views[1][1][0, 0].tolist() == [159, 99]
            assert budget(im, state.settings).remaining == 1
            if i:
                report = contact_profile.summary(profiling.pipeline_snapshot())['models']
                assert report['parts']['cache_hits'] == 1
                assert report['rtmo']['cache_hits'] == 2 and report['rtmo']['calls'] == 0
            workflow.contact_parts = workflow.contact_rtmo = None
    assert calls == ['parts', 'rtmo', 'rtmo']


def test_mesh_replays_adaptive_charges_and_rechecks_inputs(cache, monkeypatch):
    torch = pytest.importorskip('torch')
    w, _ = pipeline(rf_contact_mesh_mode='dual', rf_contact_mesh_mask_conditioning=True,
                    rf_contact_mesh_multi_candidates=True, rf_contact_mesh_fov=True, max_retry_jobs_per_cue=5)
    calls = []
    xy = pose_points()

    def run(conditioned):
        calls.append(conditioned)
        data = body(xy + (2 if conditioned else 0))
        return dict(mhr={k: torch.as_tensor(np.asarray([v])) for k, v in data.items()})

    @contextmanager
    def shared(*args):
        yield NS(run=run)

    monkeypatch.setattr(sam_3d_body_passes, 'shared', shared)
    model = NS(estimator=NS(faces=np.array([[0,1,2], [0,2,3]]), fov_estimator=NS(calibrated=True, note='')))
    def measure(color='black', delta=0, reserve=1, audit=False):
        with Image.new('RGB', (160, 100), color) as im:
            state = NS(workflow=w, image=im, settings=w.settings)
            report = {}
            def evidence():
                return rf_contact_mesh.evidence(state, [BOX], report, reserve=reserve, masks=[mask()],
                       poses=[(xy+delta, np.ones(17, bool))], suspect=True)
            if audit:
                with detection_phases.capture(im):
                    result = evidence()
            else:
                result = evidence()
            assert state.mesh_fov_used
            assert state.mesh_alternatives
            return result[0], report, budget(im, state.settings).used
    w.contact_mesh = model
    first, report, used = measure()
    assert used == {'rf_contact_mesh': 1, 'rf_contact_mesh_fov': 1, 'rf_mesh_compare': 1}
    w.contact_mesh = None
    second, replayed, charged = measure()
    assert w.contact_mesh is None and np.array_equal(first, second)
    assert report == replayed and used == charged and calls == [True, False]
    w.contact_mesh = model
    measure(color='white')
    measure(delta=1)
    measure(audit=True)
    assert len(calls) == 8
    assert 'rf_mesh_compare' not in measure(reserve=3)[2]
    assert len(calls) == 9


def test_fov_cache_reconstructs_camera_state_for_exact_rgb(cache):
    torch = pytest.importorskip('torch')
    from stash_ai.recognition.sam_3d_body_fov import MoGeFov
    calls = []
    class Camera:
        num_tokens_range = [4]
        def __call__(self, x, **kw):
            calls.append(tuple(x.shape))
            return {}
    camera = object.__new__(MoGeFov)
    camera.device = 'cpu'
    camera.model = Camera()
    camera._focal = lambda output: 1.5
    image = np.zeros((50, 90, 3), np.uint8)
    expected = camera.get_cam_intrinsics(image)
    camera.note, camera.calibrated = '', False
    assert torch.equal(expected, camera.get_cam_intrinsics(image))
    assert camera.calibrated and 'MoGe-2' in camera.note
    image[0,0] = 100
    camera.get_cam_intrinsics(image)
    assert len(calls) == 2
