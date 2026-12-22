"""Small offline fixtures for the gated checkpoint and the two public repositories."""
from contextlib import nullcontext
import hashlib
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import huggingface_hub
import numpy as np
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
import pytest
import torch

from stash_ai.recognition import rf_contact_mesh as mesh, sapiensid_downloads
from stash_ai.recognition import sam_3d_body_assets as assets, sam_3d_body_loader as loader


@pytest.fixture
def weights(tmp_path, monkeypatch):
    files = {name: name.encode() for name in assets.FILES}
    manifest = {}
    for name, data in files.items():
        digest = (hashlib.sha1(f'blob {len(data)}\0'.encode() + data, usedforsecurity=False)
                  if name.endswith('.yaml') else hashlib.sha256(data))
        manifest[name] = len(data), digest.hexdigest()
    monkeypatch.setattr(assets, 'FILES', manifest)
    requests = []

    def download(repo, name, *, revision, local_dir):
        requests.append(name)
        assert repo == assets.REPO and revision == assets.REVISION
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name])
        return str(path)

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    return tmp_path / 'sam_3d_body_dinov3', files, requests


def test_reuse_manual_files_and_download_only_missing(weights):
    root, files, requests = weights
    root.mkdir()
    (root / 'model.ckpt').write_bytes(files['model.ckpt'])
    assets.verify(root, download_missing=True)
    assert requests == ['model_config.yaml', 'assets/mhr_model.pt']
    assets.verify(root)
    assert len(requests) == 2


def test_reject_bad_bytes_without_installing_or_overwriting(weights):
    root, files, requests = weights
    files['model.ckpt'] = b'!' * len(files['model.ckpt'])
    with pytest.raises(ValueError, match='model.ckpt'):
        assets.verify(root, download_missing=True)
    assert requests == ['model_config.yaml', 'model.ckpt']
    assert list(root.iterdir()) == [root / 'model_config.yaml']
    (root / 'model.ckpt').write_bytes(b'old')
    with pytest.raises(ValueError, match='model.ckpt'):
        assets.verify(root, download_missing=True)
    assert (root / 'model.ckpt').read_bytes() == b'old' and len(requests) == 2


@pytest.mark.parametrize('error, status', [(GatedRepoError, 403), (HfHubHTTPError, 401), (HfHubHTTPError, 403)])
def test_gated_download_explains_login_without_leaking_error(weights, monkeypatch, error, status):
    root, _, _ = weights

    def denied(repo, name, **kwargs):
        assert name == 'model_config.yaml'
        response = SimpleNamespace(status_code=status, headers={}, request=None)
        raise error('private response', response=response)

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', denied)
    with pytest.raises(RuntimeError, match=assets.REPO + '.*hf auth login.*HF_TOKEN') as exc:
        assets.verify(root, download_missing=True)
    assert 'private response' not in str(exc.value) and not list(root.iterdir())


def test_disabled_download_never_contacts_either_host(weights, monkeypatch):
    root, _, requests = weights
    monkeypatch.setattr(sapiensid_downloads, 'install', lambda *a, **k: pytest.fail('network'))
    with pytest.raises(ValueError, match='download_missing'):
        assets.verify(root, download_missing=False)
    assert not requests
    with pytest.raises(FileNotFoundError, match='download_missing'):
        loader.sources(root, False)
    assert not root.exists()


def test_missing_gpu_or_dependencies_fail_before_download(weights, monkeypatch):
    root, _, requests = weights
    config = SimpleNamespace(model_dir=root.parent, data={'models': {'download_missing': True}})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='CUDA'):
        mesh.Mesh(config, 'cuda')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(loader, 'find_spec', lambda name: None if name == 'pytorch_lightning' else True)
    with pytest.raises(RuntimeError, match='pytorch_lightning.*requirements-gpu'):
        mesh.Mesh(config, 'cuda')
    monkeypatch.setattr(loader, 'find_spec', lambda name: True)
    monkeypatch.setattr(torch.jit, 'load', None)
    with pytest.raises(RuntimeError, match=r'torch\.jit\.load.*MHR.*requirements-gpu'):
        mesh.Mesh(config, 'cuda')
    assert not requests and not root.exists()


def test_anny_fit_never_loads_sam_3d_body(monkeypatch):
    from stash_ai.recognition import rf_contact_anny
    shape = np.ones((10, 10), dtype=bool)
    rig = SimpleNamespace(predict=lambda image, boxes, poses: [shape])
    monkeypatch.setattr(rf_contact_anny, 'Anny', lambda: rig)
    monkeypatch.setattr(loader, 'load', lambda *args: pytest.fail('unexpected SAM 3D Body load'))
    state = SimpleNamespace(workflow=SimpleNamespace(contact_mesh=None, config=None, device='cuda'),
                            image=SimpleNamespace(), settings=dict(rf_contact_mesh=True, rf_contact_mesh_anny=True))
    pose = np.arange(34).reshape(17, 2), np.ones(17, bool)
    result = mesh.evidence(state, [(0, 0, 40, 40)], {}, poses=[pose])
    assert result[0] is shape and state.workflow.contact_mesh is rig


def _archive(repo, files):
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        for name, code in files.items():
            archive.writestr(f'{repo}-rev/{repo.replace("-", "_")}/{name}', code)
    return stream.getvalue()


def test_mesh_uses_pinned_sources_without_torch_hub_and_reloads_offline(weights, monkeypatch):
    root, _, requests = weights
    zips = {
        'sam-3d-body': _archive('sam-3d-body', {
            '__init__.py': (
                'from sam_3d_body.models.backbones.dinov3 import Backbone\n'
                'from .models.heads.mhr_head import MOMENTUM_ENABLED\n'
                'def load_sam_3d_body(**kwargs): return Backbone().encoder, kwargs\n'
                'def SAM3DBodyEstimator(model, cfg): return model, cfg, MOMENTUM_ENABLED\n'),
            'models/backbones/dinov3.py': (
                'import torch\nclass Backbone:\n    def __init__(self):\n'
                '        self.name = "vit"\n        self.encoder = torch.hub.load(\n'
                '            "facebookresearch/dinov3", self.name, source="github",\n'
                '            pretrained=False, drop_path=0.1)\n'),
            'models/heads/mhr_head.py': (
                'MOMENTUM_ENABLED = True\nraise AssertionError("unexpected external MHR")\n'
                'class MHRHead: pass\n'),
        }),
        'dinov3': _archive('dinov3', {
            'hub/backbones.py': 'def vit(pretrained, drop_path): return pretrained, drop_path\n',
        }),
    }
    monkeypatch.setattr(assets, 'SOURCES', {repo: ('rev', len(data), hashlib.sha256(data).hexdigest())
                                            for repo, data in zips.items()})
    monkeypatch.setattr(loader, 'find_spec', lambda name: True)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda device: nullcontext())
    monkeypatch.setattr(torch.hub, 'load', lambda *a, **k: pytest.fail('unverified code'))
    fetched = []

    def install(url, path, size, digest, *, label):
        repo = url.split('/')[-3]
        assert url == f'https://codeload.github.com/facebookresearch/{repo}/zip/rev'
        assert (size, digest) == assets.SOURCES[repo][1:]
        fetched.append(repo)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zips[repo])

    monkeypatch.setattr(sapiensid_downloads, 'install', install)
    config = SimpleNamespace(model_dir=root.parent, data={'models': {'download_missing': True}})
    try:
        for download in (True, False):
            config.data['models']['download_missing'] = download
            model, cfg, momentum = mesh.Mesh(config, 'cuda:1').estimator
            assert model == (False, 0.1) and not momentum
            assert cfg == dict(checkpoint_path=str(root / 'model.ckpt'), device='cuda:1',
                               mhr_path=str(root / 'assets/mhr_model.pt'))
        assert requests == list(assets.FILES) and fetched == list(zips)
        (root / 'source/dinov3-rev.zip').write_bytes(b'!' * len(zips['dinov3']))
        with pytest.raises(ValueError, match='Unrecognized.*dinov3'):
            mesh.Mesh(config, 'cuda:1')
    finally:
        for name in tuple(sys.modules):
            if name == loader.NAMESPACE or name.startswith(loader.NAMESPACE + '.'):
                del sys.modules[name]
