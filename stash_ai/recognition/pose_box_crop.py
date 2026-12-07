"""Detector-box letterboxing and heatmap support for the first top-down pose pass."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoxCrop:
    bounds: tuple
    size: tuple
    offset: tuple
    extent: tuple
    interpolation: str = 'bilinear'

    @classmethod
    def build(cls, box, image_size, size, mode, *, upscale='bilinear', downscale='bilinear'):
        # Detector boxes are half-open in source coordinates. Sample only pixels
        # whose integer source coordinates lie inside the box and the image.
        left, top = np.maximum(0, np.ceil(box[:2]).astype(int))
        right, bottom = np.minimum(image_size, np.ceil(box[2:]).astype(int))
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0:
            raise ValueError('Pose box must contain a source pixel inside the image.')
        ratio = min(size[0] / width, size[1] / height)
        if mode == 'native' or upscale == 'no_upscale':
            ratio = min(1., ratio)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        return cls((left, top, right, bottom), tuple(size),
                   ((size[0] - w) // 2, (size[1] - h) // 2), (w, h), upscale if ratio > 1. else downscale)

    def pixels(self, rgb, padding, destination=None):
        left, top, right, bottom = self.bounds
        source = rgb[top:bottom, left:right]
        if destination is None:
            destination = np.empty((self.size[1], self.size[0], 3), dtype=np.uint8)
        destination[:] = padding
        x, y = self.offset
        w, h = self.extent
        target = destination[y:y + h, x:x + w]
        if source.shape[:2] == (h, w):
            target[:] = source
        elif self.interpolation == 'bilinear':
            import cv2
            cv2.resize(source, (w, h), dst=target, interpolation=cv2.INTER_LINEAR)
        else:
            from .encoder_resize import filtered_pixels
            filtered = filtered_pixels(source, (w, h), self.interpolation)
            np.rint(filtered, out=filtered)
            target[:] = filtered.clip(0, 255, out=filtered)
        return destination

    def geometry(self):
        """UDP centre and span mapping heatmap endpoints to source pixel centres."""
        lower, upper = np.asarray(self.bounds[:2]), np.asarray(self.bounds[2:])
        step = (upper - lower) / self.extent
        origin = lower + (.5 - np.asarray(self.offset)) * step - .5
        span = (np.asarray(self.size) - 1) * step
        return origin + .5 * span, span

    def heatmap_bounds(self, width, height):
        # Canvas pixel centres inside the resized data, including the edge
        # samples for which OpenCV replicates the outermost source pixel.
        start = np.asarray(self.offset) - .5
        stop = start + self.extent
        grid = (np.asarray((width, height)) - 1) / (np.asarray(self.size) - 1)
        return (*np.ceil(start * grid).astype(int), *np.ceil(stop * grid).astype(int))

    def retain(self, points, scores):
        # Keep subpixel corrections only inside the source pixel footprint.
        # The outer half pixel represents the replicated edge of the ROI.
        lo, hi = np.asarray(self.bounds[:2]), np.asarray(self.bounds[2:])
        usable = ((scores > 0) & (points >= lo - .5).all(axis=-1)
                  & (points < hi - .5).all(axis=-1))
        np.clip(points, lo, hi - 1, out=points)
        points[~usable] = -1
        scores[~usable] = 0


def padding_rgb(policy, mean):
    return (255, 255, 255) if policy.padding == 'white' else tuple(np.rint(mean).astype(int))


def mask_padding(maps, layouts):
    """Exclude padding before peak selection on the inference device."""
    import torch
    if all(layout is None for layout in layouts):
        return maps
    if maps.ndim != 4 or maps.shape[0] != len(layouts) or min(maps.shape[-2:]) < 2:
        raise ValueError('Pose heatmap dimensions must match the detector-box crops.')
    height, width = maps.shape[-2:]
    windows = [layout.heatmap_bounds(width, height) if layout else (0, 0, width, height)
               for layout in layouts]
    left, top, right, bottom = torch.as_tensor(np.asarray(windows), device=maps.device).T
    x = torch.arange(width, device=maps.device)
    y = torch.arange(height, device=maps.device)
    inside_x = (x >= left[:, None]) & (x < right[:, None])
    inside_y = (y >= top[:, None]) & (y < bottom[:, None])
    # Multiplication keeps invalid model values non-finite for decoder validation.
    inside = inside_y[:, :, None] & inside_x[:, None, :]
    return maps * inside[:, None]
