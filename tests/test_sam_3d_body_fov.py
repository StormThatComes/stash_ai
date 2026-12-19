from types import SimpleNamespace
import hashlib

import numpy as np
from PIL import Image
import pytest
import torch

from stash_ai.recognition import detection_phases, rf_contact_mesh as mesh, sam_3d_body_fov as fov
from stash_ai.recognition.pose_refinement_config import contract
from stash_ai.recognition.refinement_budget import budget
from tests.test_rf_mesh_prompts import pipeline


def test_fov_identity_is_specific_to_enabled_sam_3d_body():
    for flags in ({'rf_contact_mesh': False}, {'rf_contact_mesh_anny': True}, {}):
        settings = pipeline(**flags)[0].settings
        a, b = contract(settings), contract(dict(settings, rf_contact_mesh_fov=True))
        if flags:
            assert a == b
        else:
            assert 'rf_contact_mesh_fov' not in a and a != b
            assert b['rf_contact_mesh_camera'] == (fov.SOURCE, fov.WEIGHTS)


def test_pinned_fov_assets_respect_download_policy_and_reject_corruption(tmp_path, monkeypatch):
    from stash_ai.recognition import sapiensid_downloads
    data = b'verified'
    monkeypatch.setitem(fov.FILES, 'model.pt', ('test_url', len(data), hashlib.sha256(data).hexdigest()))
    config = SimpleNamespace(model_dir=tmp_path, data={'models': {'download_missing': False}})
    calls = []

    def install(url, path, size, digest, *, label):
        calls.append(path)
        path.parent.mkdir(parents=True)
        path.write_bytes(data)

    monkeypatch.setattr(sapiensid_downloads, 'install', install)
    with pytest.raises(FileNotFoundError, match='download_missing'):
        fov._asset(config, 'model.pt')
    assert not calls
    config.data['models']['download_missing'] = True
    assert fov._asset(config, 'model.pt') == data
    config.data['models']['download_missing'] = False
    assert fov._asset(config, 'model.pt') == data
    calls[0].write_bytes(b'tampered')
    with pytest.raises(ValueError, match='Unrecognized'):
        fov._asset(config, 'model.pt')
    assert len(calls) == 1


@pytest.mark.parametrize('relative, expected', [(1.5, 75), (float('nan'), 100), (-1, 100), (0, 100)])
def test_rgb_camera_intrinsics_and_invalid_estimate_fallback(relative, expected):
    class Stub:
        num_tokens_range = [1200, 3600]

        def __call__(self, tensor, *, num_tokens):
            assert tensor.shape == (1, 3, 60, 80) and num_tokens == 1200
            assert tensor[0, :, 0, 0].tolist() == [1, 0, 0]
            return {'points': torch.ones(1, 60, 80, 3), 'mask': torch.ones(1, 60, 80)}

    camera = object.__new__(fov.MoGeFov)
    camera.device, camera.model = 'cpu', Stub()
    camera.recover = lambda points, mask: (torch.tensor([relative]), None)
    image = np.full((60, 80, 3), [255, 0, 0], np.uint8)
    K = camera.get_cam_intrinsics(image)
    assert K.tolist() == [[[expected, 0, 40], [0, expected, 30], [0, 0, 1]]]
    assert ('default' in camera.note) == (expected == 100)
    assert 'horizontal FOV' in camera.note
    assert camera._focal({'points': torch.ones(1, 60, 80, 3), 'mask': torch.zeros(1, 60, 80)}) is None


def test_camera_is_lazy_and_charged_once_for_both_people(monkeypatch):
    from stash_ai.recognition import sam_3d_body_loader
    estimator = SimpleNamespace(fov_estimator=None)
    monkeypatch.setattr(sam_3d_body_loader, 'load', lambda *args: estimator)
    calls = []
    camera = object()
    monkeypatch.setattr(fov, 'MoGeFov', lambda *args: calls.append(args) or camera)
    mesh.Mesh(None, 'cuda')
    assert not calls and estimator.fov_estimator is None
    own = np.zeros((40, 100), dtype=bool)
    own[:, :40] = True
    monkeypatch.setattr(mesh.Mesh, 'predict', lambda *args: [own, np.fliplr(own)])
    with Image.new('RGB', (100, 40)) as im:
        state = SimpleNamespace(image=im, settings=dict(rf_contact_mesh_fov=True, max_retry_jobs_per_cue=4),
                                workflow=SimpleNamespace(config=None, device='cuda', contact_mesh=None))
        boxes = [(0, 0, 40, 40), (60, 0, 100, 40)]
        assert mesh.evidence(state, boxes, {}, reserve=2) is None
        assert not calls and not budget(im, state.settings).used
        assert mesh.evidence(state, boxes, {}, reserve=1) is not None
        assert mesh.evidence(state, boxes[::-1], {}) is not None
        assert calls == [(None, 'cuda')] and estimator.fov_estimator is camera
        assert budget(im, state.settings).used == {'rf_contact_mesh': 2, 'rf_contact_mesh_fov': 1}


def test_camera_note_visible_in_mesh_snapshot():
    with Image.new('RGB', (80, 60)) as im, detection_phases.capture(im) as history:
        mesh.surfaces(im, [(0, 0, 80, 60)], [None], [[0, 1, 2]], 'SAM 3D Body', camera='MoGe-2 horizontal FOV 55°')
        assert 'horizontal FOV 55°' in history.phases[-1].people[0].note
