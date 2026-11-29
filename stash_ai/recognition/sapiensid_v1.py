"""SapiensID v1 preprocessing and local checkpoint contracts."""
import hashlib
import os
from pathlib import Path
import stat

from .encoder_resize import BodyResize, filtered_square
from .sapiensid_registry import WB4M_BYTES, WB4M_SHA256

INPUT_SIZE = (384, 384)
EMBEDDING_DIMENSIONS = 4096

PREPROCESSING = {
    'source': 'https://github.com/mk-minchul/sapiensid',
    'input': 'float32 RGB NCHW (1,3,384,384)',
    'padding': 'square, symmetric, white in ToTensor space (fill=1)',
    'resize': 'torchvision bilinear on float tensor, antialias=None',
    'normalization': '(pixel / 255 - 0.5) / 0.5',
    'embedding_dimensions': EMBEDDING_DIMENSIONS,
    'requires': 'person detection, 22 raw keypoints (KP19 reduction inside model)',
    'license': 'CC-BY-NC-4.0 (upstream)',
}


def preprocessing_contract(data):
    resize = BodyResize.from_data(data)
    if resize.contract():
        return dict(PREPROCESSING, resize=dict(version=1, upscale=resize.upscale, downscale=resize.downscale))
    return PREPROCESSING


# Bounded handoff between quality workers and encoder preparation workers.
from collections import OrderedDict
from threading import Lock

_quality_pixels = OrderedDict()
_quality_lock = Lock()


def _input_key(image, resize):
    from hashlib import sha256
    return image.mode, image.size, resize, sha256(image.tobytes()).digest()


def quality_input(image, resize):
    tensor = preprocess(image, resize)
    key = _input_key(image, resize)
    with _quality_lock:
        _quality_pixels[key] = tensor
        _quality_pixels.move_to_end(key)
        if len(_quality_pixels) > 8:
            _quality_pixels.popitem(last=False)
    return tensor


def preprocess(image, resize=BodyResize()):
    """Prepare RGB inputs; the bilinear defaults match SapiensModel.make_test_transform.

    Returns CPU torch float32 tensor [1,3,384,384]. Not a model inference,
    keypoint transform, body detector or full SapiensID adapter.
    """
    from PIL import Image
    from torchvision.transforms import functional as F
    if not isinstance(image, Image.Image) or min(image.size) < 1:
        raise ValueError('SapiensID requires a non-empty PIL image.')
    with image.convert('RGB') as rgb:
        pixels = F.to_tensor(rgb)
    pixels = square_resize(pixels, fill=1, resize=resize)
    pixels = F.normalize(pixels, mean=[.5, .5, .5], std=[.5, .5, .5])
    return pixels.unsqueeze(0).contiguous()


def square_resize(pixels, *, fill, resize=BodyResize(), support=False):
    """One spatial transform shared by model RGB and sharpness support masks."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F
    _, height, width = pixels.shape
    side = resize.square_side(width, height)
    pad_width, pad_height = side-width, side-height
    # The upstream SquarePad applies the asymmetric remainder to right/bottom.
    padding = (pad_width // 2, pad_height // 2,
               pad_width-pad_width // 2, pad_height-pad_height // 2)
    if any(padding):
        pixels = F.pad(pixels, padding, fill=fill, padding_mode='constant')
    if side == INPUT_SIZE[0]:
        return pixels
    method = resize.upscale if side < INPUT_SIZE[0] else resize.downscale
    if method != 'bilinear':
        return filtered_square(pixels, method, support=support)
    pixels = F.resize(pixels, list(INPUT_SIZE),
                      interpolation=InterpolationMode.BILINEAR, antialias=None)
    return pixels


def verify_wb4m_checkpoint(path, *, expected_size=WB4M_BYTES, expected_sha256=WB4M_SHA256):
    """Compatibility entry point for the originally supported wb4m checkpoint."""
    return verify_checkpoint(path, expected_size=expected_size, expected_sha256=expected_sha256)


def verify_checkpoint(path, *, expected_size, expected_sha256):
    """Verify the selected upstream checkpoint before model construction/loading."""
    if (type(expected_size) is not int or expected_size <= 0
            or not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_sha256)):
        raise ValueError('Invalid expected checkpoint integrity metadata.')
    source = Path(path)
    with source.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != expected_size:
            raise ValueError('SapiensID checkpoint size mismatch.')
        digest = hashlib.sha256()
        actual_bytes = 0
        for block in iter(lambda: stream.read(1048576), b''):
            actual_bytes += len(block)
            if actual_bytes > expected_size:
                raise ValueError('SapiensID checkpoint changed during verification.')
            digest.update(block)
        after = os.fstat(stream.fileno())
        if (actual_bytes != expected_size or after.st_size != expected_size
                or digest.hexdigest() != expected_sha256):
            raise ValueError('SapiensID checkpoint SHA256/size mismatch.')
    return source


def prepare_person_input(image, points, resize=BodyResize(), *, device="cpu"):
    """Build the exact model tensors shared by inference and alignment audit."""
    import torch
    import numpy as np
    raw = np.asarray(points, dtype=np.float32)
    if raw.shape != (22, 2) or not np.isfinite(raw).all():
        raise ValueError('SapiensID requires 22 finite pixel landmark pairs.')
    side = resize.square_side(*image.size)
    padding = np.array([(side-image.width)//2, (side-image.height)//2], dtype=np.float32)
    missing = (raw == -1).all(axis=1)
    if not np.all(missing | ((raw >= 0).all(axis=1) &
                             (raw < np.array(image.size)).all(axis=1))):
        raise ValueError('SapiensID pixel landmarks must be inside the crop or (-1,-1).')
    normalized = (raw + padding) / side
    normalized[missing] = -1
    key = _input_key(image, resize)
    with _quality_lock:
        prepared = _quality_pixels.pop(key, None)
    batch = (preprocess(image, resize) if prepared is None else prepared).to(device)
    keypoints = torch.from_numpy(normalized[None]).to(device)
    # Official whitespace mask: exclude square white padding and contiguous
    # white border rows/columns, retaining the content rectangle.
    unnormalized = (batch + 1) / 2
    summed = unnormalized.sum(dim=1)
    offset_x = offset_y = 0
    if resize.upscale == 'no_upscale' and max(image.size) < INPUT_SIZE[0]:
        # Ignore the extra canvas when finding white border rows on a tiny crop.
        offset_x, offset_y = map(int, padding)
        summed = summed[:, offset_y:offset_y+image.height, offset_x:offset_x+image.width]
    rows, cols = summed.mean(dim=2) < 2.97, summed.mean(dim=1) < 2.97
    def bounds(mask, offset):
        first = mask.float().argmax(dim=1)
        end = mask.shape[1] - 1
        last = end - mask.flip(1).float().argmax(dim=1)
        present = mask.any(1)
        return offset + torch.where(present, first, 0), offset + torch.where(present, last, end)
    top, bottom = bounds(rows, offset_y)
    left, right = bounds(cols, offset_x)
    y, x = torch.arange(384, device=device)[None, :, None], torch.arange(384, device=device)[None, None, :]
    masks = (y >= top[:,None,None]) & (y <= bottom[:,None,None]) & (x >= left[:,None,None]) & (x <= right[:,None,None])
    return batch, keypoints, masks
