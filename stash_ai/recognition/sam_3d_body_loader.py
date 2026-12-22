"""Load only verified SAM 3D Body and DINOv3 code, without Torch Hub network access."""
from importlib.util import find_spec
import io
import re
from threading import RLock
from zipfile import ZipFile

from . import sam_3d_body_assets as assets
from .sam_pose2seg import source_imports
from .sam_3d_body_notices import import_notices, torchscript_notices

NAMESPACE = '_stash_body3d'
_load_lock = RLock()


def _adapt(name, raw):
    if name == 'sam_3d_body/models/backbones/dinov3.py':
        # Use the pinned backbone implementation. Its parameters come from model.ckpt.
        start = raw.index(b'        self.encoder = torch.hub.load(')
        end = raw.index(b'            pretrained=False,', start)
        raw = (raw[:start] + b'        from dinov3.hub import backbones\n'
               b'        self.encoder = getattr(backbones, self.name)(\n' + raw[end:])
        # DINOv3 ignores this training-only kwarg. Its factory sets drop_path_rate itself.
        raw = raw.replace(b'            drop_path=self.cfg.MODEL.BACKBONE.DROP_PATH_RATE,\n', b'')
    elif name in ('sam_3d_body/build_models.py', 'sam_3d_body/sam_3d_body_estimator.py'):
        # Only the private, verified modules use these prints. Keep other stdout intact.
        for message in (b'Loading SAM 3D Body model...', b'No human detector is used...',
                        b'Mask-condition inference is not supported...', b'No FOV estimator... Using the default FOV!',
                        b'####### Please make sure the input image is in RGB format',
                        b'Using provided camera intrinsics...', b'Running FOV estimator ...',
                        b'Using provided masks: {masks.shape}'):
            literal = (b'f' if b'{' in message else b'') + b'"' + message + b'"'
            raw = raw.replace(b'print(' + literal + b')', b'pass')
    elif name == 'sam_3d_body/models/meta_arch/sam3d_body.py':
        # The verified graph adds the mask after the image encoder. The reuse
        # scope is one local batch with identical crops and camera intrinsics.
        marker = b"        image_embeddings = self.backbone(\n            x.type(self.backbone_dtype), extra_embed=ray_cond\n        )"
        if raw.count(marker) != 1:
            raise RuntimeError('Unexpected SAM 3D Body image encoder.')
        raw = raw.replace(marker, b"        from stash_ai.recognition.sam_3d_body_passes import encode\n"
                          b"        image_embeddings = encode(self.backbone, x.type(self.backbone_dtype), ray_cond, batch)")
    elif name == 'sam_3d_body/utils/checkpoint.py':
        # Keep strict loads, unexpected keys, size errors and all other missing keys visible.
        marker = b'    if missing_keys:\n'
        raw = raw.replace(marker, b'    if not strict:\n'
                          b'        from stash_ai.recognition.sam_3d_body_notices import missing_weights\n'
                          b'        missing_keys = missing_weights(missing_keys)\n' + marker)
    elif name == 'sam_3d_body/models/heads/mhr_head.py':
        # Always use the verified TorchScript MHR asset, even if a separate mhr is present.
        start = raw.index(b'MOMENTUM_ENABLED = ')
        end = raw.index(b'class MHRHead', start)
        raw = raw[:start] + b'MOMENTUM_ENABLED = False\n\n' + raw[end:]
    return re.sub(rb'(?m)^([ \t]*from )(sam_3d_body|dinov3)(?=[. ])',
                  rb'\1' + NAMESPACE.encode() + rb'.\2', raw)


def sources(root, download_missing):
    modules = {}
    for repo, (revision, _, _) in assets.SOURCES.items():
        prefix = f'{repo}-{revision}/'
        package = repo.replace('-', '_') + '/'
        data = assets.source_bytes(root, repo, download_missing)
        with ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.namelist():
                if not entry.startswith(prefix + package) or not entry.endswith('.py'):
                    continue
                name = entry.removeprefix(prefix)
                if repo == 'dinov3' and not name.startswith(('dinov3/hub/', 'dinov3/layers/',
                                                              'dinov3/models/', 'dinov3/utils/')):
                    continue
                # The shared importer treats parent modules as packages.
                key = name.replace('/__init__.py', '.py')
                modules[NAMESPACE + '/' + key] = _adapt(name, archive.read(entry))
    return modules


def load(config, device):
    import torch
    if not torch.cuda.is_available():
        raise ValueError('SAM 3D Body requires an available CUDA device.')
    # Check the actual MHR loader before starting a multi-gigabyte download.
    if not callable(getattr(getattr(torch, 'jit', None), 'load', None)):
        raise RuntimeError('SAM 3D Body requires torch.jit.load for the MHR asset. '
                           'Install the PyTorch version pinned in requirements-gpu.txt.')
    for name in ('braceexpand', 'yacs', 'pytorch_lightning', 'roma'):
        if find_spec(name) is None:
            raise RuntimeError(f'SAM 3D Body requires {name}. Install requirements-gpu.txt.')
    root = config.model_dir / 'sam_3d_body_dinov3'
    download = config.data['models']['download_missing']
    with _load_lock, torch.cuda.device(device):
        assets.verify(root, download_missing=download)
        with source_imports(sources(root, download), namespace=NAMESPACE):
            with torchscript_notices():
                return _estimator(root, device)


def _estimator(root, device):
    try:
        with import_notices():
            from _stash_body3d.sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
        model, cfg = load_sam_3d_body(checkpoint_path=str(root / 'model.ckpt'), device=device,
                                      mhr_path=str(root / 'assets/mhr_model.pt'))
        return SAM3DBodyEstimator(model, cfg)
    except ImportError as exc:
        raise RuntimeError('SAM 3D Body requires the dependencies in requirements-gpu.txt. '
                           f'Import failed: {exc}') from exc
