"""Revision-pinned SapiensID construction with lazy missing-asset downloads."""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import RLock, get_ident
import warnings

from stash_ai.runtime.stdout_filter import suppress_stdout_line

from .config import parse_yaml
from .pose_crop_policy import TOP_DOWN
from .sapiensid_inference import SapiensIDV1Encoder, load_verified_weights
from .sapiensid_registry import UPSTREAM_COMMIT, MODELS


_source_lock = RLock()
_RPE_NOTICE = 'Failed to import cuda/cpp RPEIndexFunction'


def _import_model_package():
    # The pinned encoder uses torch.gather for KPRPE. Both extension notices
    # come from imports, before model construction or checkpoint loading.
    with suppress_stdout_line(_RPE_NOTICE), warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', r'Importing from timm\.models\.layers is deprecated, please import via timm\.layers\Z',
            FutureWarning, r'timm\.models\.layers\Z')
        warnings.filterwarnings(
            'ignore', r'(?:\x1b\[91m)?\s*\[WARNING\] The module `rpe_ops` is not built\. '
            r'For better training performance, please build `rpe_ops`\.(?:\x1b\[00m)?\Z',
            UserWarning, r'src\.models\.sapiens_id\.rpe\.RPE\Z')
        return importlib.import_module('src.models.sapiens_id')


@contextmanager
def _quiet_model_construction(package):
    # Under _source_lock, intercept the two pinned print calls before PyTorch
    # formats the multiline KPRPE tree. Leave builtins and the live console alone.
    owner = get_ident()
    kprpe = getattr(getattr(package, 'rpe', None), 'KPRPE', None)

    def model_print(*args, **kwargs):
        if not kwargs and get_ident() == owner and args and isinstance(args[0], str):
            if args == ('Making 2D Sine Cosine Pos Embedding',):
                return
            if len(args) == 2 and args[0] == 'RPE module: use True' and type(args[1]) is kprpe:
                return
        print(*args, **kwargs)

    with ExitStack() as stack:
        for name in ('preproc_backbone', 'mrm'):
            module = getattr(package, name, None)
            if module is not None and 'print' not in vars(module):
                module.print = model_print
                stack.callback(delattr, module, 'print')
        yield


def local_path(config, value):
    root = config.source_path.parent if config.source_path else Path.cwd()
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def checked_bytes(path, checksum, *, limit):
    with Path(path).open('rb') as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f'SapiensID asset size/SHA256 mismatch: {path}')
    return data


def trusted_checkout(path):
    root = Path(path).resolve(strict=True)
    from .sapiensid_assets import MARKER, verify_source
    if (root / MARKER).exists():
        return verify_source(root)
    required = ('tasks/sapiensID/src/models/sapiens_id/__init__.py', 'general_utils/img_utils.py')
    try:
        def git(*args):
            return subprocess.run(['git', '-C', str(root), *args], capture_output=True,
                                  text=True, check=True, timeout=15).stdout.strip()
        if (git('rev-parse', 'HEAD') != UPSTREAM_COMMIT or
                Path(git('rev-parse', '--show-toplevel')).resolve() != root or
                git('status', '--porcelain', '--untracked-files=all')):
            raise ValueError('SapiensID source must be a clean checkout at ' + UPSTREAM_COMMIT)
        git('ls-files', '--error-unmatch', '--', *required)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError('Cannot verify the pinned SapiensID source checkout.') from error
    if any(not (root / path).is_file() for path in required):
        raise ValueError('SapiensID source checkout is incomplete.')
    return root


@contextmanager
def source_imports(root):
    # Official source uses these absolute package names. Never reuse a package
    # from a different checkout (including a previous incomplete import).
    paths = {'src': root / 'tasks/sapiensID/src', 'general_utils': root / 'general_utils'}
    for name, expected in paths.items():
        for key, module in tuple(sys.modules.items()):
            if key != name and not key.startswith(name + '.'):
                continue
            locations = getattr(module, '__path__', None)
            file = getattr(module, '__file__', None)
            if locations is not None:
                valid = all(Path(p).resolve().is_relative_to(expected) for p in locations)
            else:
                valid = file is not None and Path(file).resolve().is_relative_to(expected)
            if not valid:
                raise RuntimeError(f'SapiensID cannot reuse foreign Python package {key}.')
    # Both roots in the pinned revision are implicit namespace packages.
    # A temporary sys.path insertion lets Python merge unrelated directories
    # (or prefer an unrelated regular package). The next encoder pass then
    # sees a different namespace. Bind only the verified search locations.
    created = {}
    try:
        for name, folder in paths.items():
            if name in sys.modules:
                continue
            spec = ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations = [str(folder)]
            package = module_from_spec(spec)
            if sys.modules.setdefault(name, package) is not package:
                raise RuntimeError(f'SapiensID cannot reuse foreign Python package {name}.')
            created[name] = package
        yield
    finally:
        # Keep imported children reachable just like a normal import, but
        # release unused roots, including after a failed first import.
        for name, package in created.items():
            if sys.modules.get(name) is package and not any(
                    key.startswith(name + '.') for key in tuple(sys.modules)):
                del sys.modules[name]


def load_encoder(config):
    settings = config.data['sapiensid']['model']
    selected = MODELS[settings['variant']]
    integrity = dict(expected_size=selected['size'], expected_sha256=selected['sha256'])
    from .sapiensid_assets import encoder_assets
    root, directory = encoder_assets(config)
    raw = checked_bytes(directory / 'model.yaml', settings['model_yaml_sha256'], limit=131072)
    cfg = parse_yaml(raw, context='SapiensID model')
    if (not isinstance(cfg, dict) or cfg.get('name') != 'mrm' or
            cfg.get('input_size') != [384, 384] or cfg.get('output_dim') != 4096 or
            cfg.get('color_space') != 'RGB' or not cfg.get('square_pad') or
            cfg.get('rgb_mean') != [.5, .5, .5] or cfg.get('rgb_std') != [.5, .5, .5] or
            cfg.get('kp_preprocessor', {}).get('name') != 'kp19'):
        raise ValueError('Unsupported SapiensID v1 model.yaml architecture/preprocessing.')
    from .encoder_resize import BodyResize
    from .sapiensid_v1 import verify_checkpoint
    try:
        verify_checkpoint(directory / 'model.pth', **integrity)
    except ValueError as error:
        raise ValueError(f"SapiensID {settings['variant']} checkpoint at {directory / 'model.pth'}: {error} "
                         'Check sapiensid.model.variant and checkpoint_directory; existing files are not replaced.') from error
    try:
        # Keep the source path stable through import and model construction.
        with _source_lock, source_imports(root):
            from omegaconf import OmegaConf
            package = _import_model_package()
            cfg.update(start_from='', pretrained_path='', freeze=True)
            with _quiet_model_construction(package):
                model = package.SapiensModel.from_config(OmegaConf.create(cfg))
        load_verified_weights(model, directory / 'model.pth', **integrity)
        from .inference_contracts import body_encoder
        return SapiensIDV1Encoder(model, None, device=config.data['models']['device'],
            max_batch_size=config.data['sapiensid']['execution']['batch_size'],cache_contract=body_encoder(config),
            resize=BodyResize.from_data(config.data))
    except ImportError as error:
        raise RuntimeError('Install requirements-cpu.txt or requirements-gpu.txt in the existing CPU/GPU environment.') from error


def load_pose(config):
    if config.data['sapiensid']['pose']['backend']=='rtmo':
        from .rtmo_detector import load
        return load(config)
    if config.data['sapiensid']['pose'].get('detector') == 'rfdetr_xl':
        from .rfdetr_detector import load
        return load(config)
    if config.data['sapiensid']['pose'].get('detector', 'yolo') != 'yolo':
        from .dfine_detector import load
        return load(config)
    from .sapiensid_assets import pose_asset
    path, checksum = pose_asset(config)
    data = checked_bytes(path, checksum, limit=134217728)
    # Ultralytics accepts a filename and may unpickle it. Load only the exact
    # hash-verified local bytes, with no Ultralytics path-to-download fallback.
    from ultralytics import YOLO, __version__
    from packaging.version import Version
    # Require the runtime validated for explicit YOLO26 NMS-head selection.
    if Version(__version__) < Version('8.4.189'):
        raise RuntimeError('YOLO26 pose requires ultralytics>=8.4.189; install requirements-cpu.txt or requirements-gpu.txt.')
    from .work_locations import work_root
    with tempfile.TemporaryDirectory(dir=work_root(config), prefix='stash-sapiensid-pose-') as temp:
        path = Path(temp) / 'pose.pt'
        path.write_bytes(data)
        model = YOLO(str(path), task='pose')
    if config.data['sapiensid']['pose'].get('backend', 'yolo') in TOP_DOWN:
        from .person_detector import detection_only
        model = detection_only(model)
    return model
