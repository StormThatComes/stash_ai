"""Compact spatial evidence for offline inspection, with no inference dependencies."""
import numpy as np
from PIL import Image

MAX_SIDE = 64
COLORS = ((64, 170, 95), (242, 154, 52), (74, 139, 232), (34, 34, 34))


def pack(weighted, support):
    import cv2
    from .sharpness_preview import _encode
    h, w = support.shape
    scale = min(1., MAX_SIDE / max(w, h))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    down = cv2.resize(weighted.transpose(1, 2, 0), size, interpolation=cv2.INTER_AREA)
    labels = down.argmax(axis=2).astype(np.uint8)
    labels[cv2.resize(support, size, interpolation=cv2.INTER_AREA) < .5] = 3
    # Four two-bit class IDs per byte, including excluded areas.
    filled = np.pad(labels.ravel(), (0, (-labels.size) % 4)).reshape(-1, 4)
    packed = (filled[:, 0] << 6) | (filled[:, 1] << 4) | (filled[:, 2] << 2) | filled[:, 3]
    return dict(size=list(size), data=_encode(packed.tobytes()))


def render(record):
    from .sharpness_preview import _decode
    size = record.get('size')
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(
            type(n) is not int or not 1 <= n <= MAX_SIDE for n in size):
        raise ValueError('Invalid Kim blur preview dimensions.')
    w, h = size
    packed = _decode(record.get('data'), (w*h+3)//4)
    labels = ((packed[:, None] >> np.array([6, 4, 2, 0], np.uint8)) & 3).ravel()[:w*h].reshape(h, w)
    return Image.fromarray(np.asarray(COLORS, dtype=np.uint8)[labels])
