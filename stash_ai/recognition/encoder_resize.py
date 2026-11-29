"""Resampling policies for fixed-size face and person encoder inputs."""
from dataclasses import dataclass
from functools import lru_cache


FACE_FILTERS = ('bilinear', 'bicubic', 'lanczos4', 'spline36')
UPSCALE = ('bilinear', 'bicubic', 'lanczos3', 'spline36', 'no_upscale')
DOWNSCALE = ('bilinear', 'bilinear_aa', 'area', 'bicubic', 'lanczos3', 'spline36')


def face_filter(data):
    return data.get('models', {}).get('alignment_filter', 'bilinear')


@dataclass(frozen=True)
class BodyResize:
    upscale: str = 'bilinear'
    downscale: str = 'bilinear'

    @classmethod
    def from_data(cls, data):
        model = data['sapiensid']['model']
        return cls(model.get('upscale', 'bilinear'), model.get('downscale', 'bilinear'))

    def square_side(self, width, height):
        minimum = 384 if self.upscale == 'no_upscale' else 0
        return max(width, height, minimum)

    def contract(self):
        if self.upscale == self.downscale == 'bilinear':
            return {}
        return {'body_resize_v1': [self.upscale, self.downscale]}


def spline36(distance):
    """Six-tap interpolating cubic spline, in three unit-width intervals."""
    import numpy as np
    x = np.abs(distance)
    t = x - 1
    u = x - 2
    return np.select((x < 1, x < 2, x < 3), (
        ((247*x - 453)*x - 3)*x/209 + 1,
        ((-114*t + 270)*t - 156)*t/209,
        ((19*u - 45)*u + 26)*u/209,
    ), default=0.0)


def warp_face(image, matrix, method='bilinear', *, cv=None):
    """Sample a 112px face directly from the source with a constant black border."""
    if cv is None:
        import cv2 as cv
    if method == 'bilinear':
        return cv.warpAffine(image, matrix, (112, 112), borderValue=0.)
    if method != 'spline36':
        flags = {'bicubic': cv.INTER_CUBIC, 'lanczos4': cv.INTER_LANCZOS4}
        return cv.warpAffine(image, matrix, (112, 112), flags=flags[method], borderValue=0.)

    import numpy as np
    inverse = cv.invertAffineTransform(matrix)
    y, x = np.ogrid[:112, :112]
    sx = inverse[0, 0]*x + inverse[0, 1]*y + inverse[0, 2]
    sy = inverse[1, 0]*x + inverse[1, 1]*y + inverse[1, 2]
    height, width = image.shape[:2]

    def taps(coord, size):
        base = np.floor(coord).astype(np.int64)
        result = []
        for offset in range(-2, 4):
            index = base + offset
            weight = spline36(coord - index) * ((index >= 0) & (index < size))
            result.append((index.clip(0, size-1).astype(np.float32), weight.astype(np.float32)))
        return result

    horizontal = taps(sx, width)
    pixels = np.zeros((112, 112, 3), np.float32)
    for iy, wy in taps(sy, height):
        row = np.zeros_like(pixels)
        for ix, wx in horizontal:
            sample = cv.remap(image, ix, iy, cv.INTER_NEAREST) if max(width, height) < 32767 else image[iy.astype(int), ix.astype(int)]
            row += sample * wx[:, :, None]
        pixels += row * wy[:, :, None]
    return np.rint(pixels).clip(0, 255).astype(np.uint8)


@lru_cache(maxsize=32)
def _axis_filters(side, method):
    """Sparse separable filter and its exact footprint; widen taps for decimation."""
    import numpy as np
    from scipy.sparse import csr_matrix
    scale = side / 384
    centers = (np.arange(384) + .5)*scale - .5
    stretch = max(1., scale)
    radius = {'bilinear_aa': 1, 'area': 1, 'bicubic': 2, 'lanczos3': 3, 'spline36': 3}[method]
    reach = int(np.ceil(radius * stretch))
    indices = np.floor(centers).astype(int)[:, None] + np.arange(1-reach, reach+1)
    delta = centers[:, None] - indices
    x = np.abs(delta) / stretch
    if method == 'spline36':
        weights = spline36(x)
    elif method == 'lanczos3':
        weights = np.where(x < 3, np.sinc(x)*np.sinc(x/3), 0.)
    elif method == 'bicubic':
        weights = np.select((x < 1, x < 2), ((1.5*x-2.5)*x*x+1, -.5*(x-1)*(x-2)**2))
    elif method == 'area':
        weights = np.maximum(0., np.minimum(delta+scale/2, .5) - np.maximum(delta-scale/2, -.5))
    else:
        weights = np.maximum(1-x, 0.)
    weights[np.abs(weights) < 1e-12] = 0.
    weights /= weights.sum(axis=1, keepdims=True)
    rows = np.broadcast_to(np.arange(384)[:, None], indices.shape)
    active = weights != 0
    filters = csr_matrix((weights[active].astype(np.float32),
                          (rows[active], indices[active].clip(0, side-1))), shape=(384, side))
    footprint = filters.copy()
    footprint.data.fill(1.)
    return filters, footprint


def filtered_square(pixels, method, *, support):
    """Filter CPU CHW tensors; a valid support pixel requires every source tap."""
    import numpy as np
    import torch
    source = pixels.numpy().transpose(1, 2, 0)
    side, _, channels = source.shape
    filters, footprint = _axis_filters(side, method)
    if support:
        source = 1. - source
        filters = footprint
    vertical = (filters @ source.reshape(side, -1)).reshape(384, side, channels)
    horizontal = filters @ vertical.transpose(1, 0, 2).reshape(side, -1)
    output = horizontal.reshape(384, 384, channels).transpose(2, 1, 0)
    if support:
        output = (output == 0).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(output.clip(0., 1.)))
