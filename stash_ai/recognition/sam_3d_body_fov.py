"""Optional whole-cue camera calibration for SAM 3D Body using MoGe-2 ViT-S."""
import hashlib
import io
import math
from zipfile import ZipFile

SOURCE = '7ff472ddecc2f05fa2efc5396337b3e0de5f7247'
WEIGHTS = '3e105a1bb4e1b8e432f7533703854b9397fd8905'
NAMESPACE = '_stash_moge2'
FILES = {
    'source.zip': (f'https://codeload.github.com/microsoft/MoGe/zip/{SOURCE}', 11601014,
                   '642158f83557946f2db565a6e9148c9664ee4e6058c758606ac374f1e62bd096'),
    'model.pt': (f'https://huggingface.co/microsoft/moge-2-vits-normal/resolve/{WEIGHTS}/model.pt', 140550416,
                 '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'),
}


def _asset(config, name):
    from .sapiensid_downloads import install
    revision = SOURCE if name == 'source.zip' else WEIGHTS
    path = config.model_dir / 'moge_2_vits_normal' / revision / name
    url, size, digest = FILES[name]
    if not path.is_file():
        if not config.data['models']['download_missing']:
            raise FileNotFoundError(f'Missing MoGe-2 asset {path}. execution.models.download_missing is disabled.')
        install(url, path, size, digest, label='MoGe-2')
    with path.open('rb') as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unrecognized MoGe-2 asset {path}')
    return data


def _sources(data):
    prefix = f'MoGe-{SOURCE}/moge/'
    selected = {'model/v2.py', 'model/utils.py', 'utils/geometry_torch.py', 'utils/geometry_numpy.py',
                'utils/tools.py', 'model/modules/conv_stack.py', 'model/modules/mlp.py',
                'model/modules/dinov2_encoder.py'}
    # Full depth-map projection uses utils3d. Focal recovery only needs torch and SciPy.
    optional = b'try:\n    import utils3d_moge as utils3d\nexcept ImportError:\n    import utils3d\n'
    modules = {}
    with ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.namelist():
            if not entry.startswith(prefix) or not entry.endswith('.py'):
                continue
            name = entry.removeprefix(prefix)
            if name not in selected and not name.startswith('model/modules/dinov2/'):
                continue
            key = name.replace('/__init__.py', '.py')
            modules[NAMESPACE + '/' + key] = archive.read(entry).replace(optional, b'')
    return modules


class MoGeFov:
    """Implement Meta's get_cam_intrinsics interface for a single RGB image."""
    def __init__(self, config, device):
        import torch
        from .sam_pose2seg import source_imports
        with source_imports(_sources(_asset(config, 'source.zip')), namespace=NAMESPACE):
            from _stash_moge2.model.v2 import MoGeModel
            from _stash_moge2.utils.geometry_torch import recover_focal_shift
            checkpoint = torch.load(io.BytesIO(_asset(config, 'model.pt')), map_location='cpu', weights_only=True)
            model = MoGeModel(**checkpoint['model_config'])
            model.load_state_dict(checkpoint['model'], strict=True)
        # Only the point and mask heads participate in camera calibration.
        del model.normal_head, model.scale_head
        # The whole model runs in fp32. Avoid requesting unsupported fp32 autocast
        # inside the output projection, including under an enclosing SAM autocast.
        model.points_head.fp32_output_projection = False
        self.model = model.eval().to(device)
        self.recover = recover_focal_shift
        self.device = device
        self.note = ''

    def get_cam_intrinsics(self, image):
        import torch
        height, width = image.shape[:2]
        from .contact_cache import one

        def estimate():
            from .contact_profile import forward
            with torch.inference_mode(), forward('fov', self.device):
                rgb = torch.as_tensor(image, device=self.device, dtype=torch.float32).permute(2, 0, 1)
                with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
                    output = self.model(rgb.unsqueeze(0) / 255, num_tokens=self.model.num_tokens_range[0])
                return self._focal(output)

        relative = one('fov', ('relative-v1', SOURCE, WEIGHTS, str(self.device)), image, estimate)
        self.calibrated = relative is not None
        # MoGe measures focal length in half-diagonals. Meta defaults to one diagonal.
        focal = math.hypot(width, height) * (relative / 2 if relative is not None else 1.)
        degrees = math.degrees(2 * math.atan(width / (2 * focal)))
        source = 'MoGe-2' if relative is not None else 'default (invalid MoGe-2 estimate)'
        self.note = f'{source} horizontal FOV {degrees:.1f}° | focal length {focal:.1f} px'
        return torch.tensor([[[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]]],
                            device=self.device, dtype=torch.float32)

    def _focal(self, output):
        import torch
        points = output['points'].float()
        mask = (output['mask'] > .5) & torch.isfinite(points).all(dim=-1)
        # The upstream solver substitutes 1 for an empty sample. Preserve Meta's default instead.
        sample = torch.nn.functional.interpolate(mask[:, None].float(), (64, 64), mode='nearest')
        if sample.sum().item() < 2:
            return None
        try:
            focal, _ = self.recover(points, mask)
        except (ValueError, FloatingPointError):
            return None
        value = float(focal.item())
        return value if math.isfinite(value) and value > 0 else None
