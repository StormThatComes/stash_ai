"""Install Meta's gated SAM 3D Body weights and the two public source archives."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = 'facebook/sam-3d-body-dinov3'
REVISION = '11aaa346c7204874a1cbafe3d39a979080b2c55a'
# Probe the small gated file first. The YAML is a Git blob, the others are LFS objects.
FILES = {
    'model_config.yaml': (1488, 'c43c46e52f41c76094a6fdfe12aee0348213a82b'),
    'model.ckpt': (2109129346, 'b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf'),
    'assets/mhr_model.pt': (696110248, '352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc'),
}
SOURCES = {
    'sam-3d-body': ('b5c765a0d89d789985e186d396315e7590887b94', 23503590,
                    '58886285808df91b36f27216a58f76af7fc4770e1f94a3be612334ca69d64ef1'),
    'dinov3': ('6876159a11b4df116f30f667f8c9888617df0751', 13486624,
               '8f3ba3a5e4f017c4ae209cf3052ac3ffae714bc8308d1e541db7c6050294ece2'),
}


def _verify(path, name):
    size, digest = FILES[name]
    if path.stat().st_size != size:
        raise ValueError(f'Unrecognized SAM 3D Body asset {name} (size mismatch)')
    with path.open('rb') as stream:
        if name.endswith('.yaml'):
            h = hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False)
            h.update(stream.read(size + 1))
        else:
            h = hashlib.file_digest(stream, 'sha256')
    if h.hexdigest() != digest:
        raise ValueError(f'Unrecognized SAM 3D Body asset {name} (digest mismatch)')


def _download(root, name):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as staging:
        try:
            downloaded = hf_hub_download(REPO, name, revision=REVISION, local_dir=staging)
        except HfHubHTTPError as exc:
            if not isinstance(exc, GatedRepoError) and getattr(exc.response, 'status_code', None) not in (401, 403):
                raise
            raise RuntimeError(
                f'SAM 3D Body requires approved access at https://huggingface.co/{REPO}. '
                'Run "hf auth login" or set HF_TOKEN for the approved account.'
            ) from None
        _verify(Path(downloaded), name)
        Path(downloaded).replace(path)


def verify(root, *, download_missing=False):
    """Reuse valid manual installs. Never overwrite an unrecognized local checkpoint."""
    missing = []
    for name in FILES:
        if (root / name).is_file():
            _verify(root / name, name)
        else:
            missing.append(name)
    if missing and not download_missing:
        raise ValueError(f'Missing SAM 3D Body asset {root / missing[0]}. '
                         'execution.models.download_missing is disabled.')
    for name in missing:
        _download(root, name)


def source_bytes(root, repo, download_missing):
    from .sapiensid_downloads import install
    revision, size, digest = SOURCES[repo]
    path = root / 'source' / f'{repo}-{revision}.zip'
    if not path.is_file():
        if not download_missing:
            raise FileNotFoundError(f'Missing SAM 3D Body source {path}. '
                                    'execution.models.download_missing is disabled.')
        url = f'https://codeload.github.com/facebookresearch/{repo}/zip/{revision}'
        install(url, path, size, digest, label='SAM 3D Body')
    with path.open('rb') as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unrecognized SAM 3D Body source {path}')
    return data
