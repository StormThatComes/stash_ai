"""Sapiens RGB affine crops and distribution-aware UDP heatmap decoding.

Uses the published Sapiens v1 training normalization and target aspect ratio.
UDP: https://arxiv.org/abs/1911.07524; DARK: https://arxiv.org/abs/1910.06278.
"""
import numpy as np

from . import sapiens_pose_registry as registry


def rgb_pixels(image):
    if image.mode == 'RGB':
        return np.asarray(image)
    with image.convert('RGB') as converted:
        return np.asarray(converted)


def prepare(image, box):
    width, height = registry.INPUT_SIZE
    target = np.empty((3, height, width), dtype=np.float32)
    center, scale = prepare_into(rgb_pixels(image), box, target)
    return target, center, scale


def prepare_into(rgb, box, target, scratch=None):
    import cv2
    width, height = registry.INPUT_SIZE
    box = np.asarray(box, dtype=np.float32)
    center = (box[:2] + box[2:]) * .5
    scale = (box[2:] - box[:2]) * registry.PADDING
    aspect = width / height
    scale = np.array([max(scale[0], scale[1] * aspect),
                      max(scale[1], scale[0] / aspect)], dtype=np.float32)
    origin = center - scale * .5
    factors = (np.array([width, height]) - 1) / scale
    matrix = np.array([[factors[0], 0, -origin[0] * factors[0]],
                       [0, factors[1], -origin[1] * factors[1]]], dtype=np.float32)
    crop = cv2.warpAffine(rgb, matrix, (width, height), dst=scratch, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    normalize_into(crop, target)
    return center, scale


def normalize_into(crop, target):
    np.copyto(target, crop.transpose(2, 0, 1))
    target -= np.asarray(registry.MEAN, dtype=np.float32)[:, None, None]
    target /= np.asarray(registry.STD, dtype=np.float32)[:, None, None]


def prepared_batches(frames, jobs, size, *, prefetch, first_pass=None):
    """Own at most two host batches. A slot becomes writable after inference returns."""
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from .profiling import pipeline_timing
    width, height = registry.INPUT_SIZE
    size = min(size, len(jobs))
    if not size:
        return
    # Jobs follow frame order. Retain only the current frame's RGB conversion.
    last_frame = last_rgb = None
    scratch = np.empty((height, width, 3), dtype=np.uint8)

    def allocate():
        return np.empty((size, 3, height, width), dtype=np.float32)

    def fill(start, buffer):
        nonlocal last_frame, last_rgb
        with pipeline_timing('sapiens_pose_prepare'):
            geometry = []
            batch = jobs[start:start+size]
            for dest, (frame, _, box) in zip(buffer, batch):
                if frame != last_frame:
                    last_rgb = rgb_pixels(frames[frame][0])
                    last_frame = frame
                layout = None
                if first_pass is None:
                    center, scale = prepare_into(last_rgb, box, dest, scratch)
                else:
                    from .pose_box_crop import BoxCrop, padding_rgb
                    layout = BoxCrop.build(box, frames[frame][0].size, (width, height), first_pass.resize)
                    pixels = layout.pixels(last_rgb, padding_rgb(first_pass, registry.MEAN), scratch)
                    normalize_into(pixels, dest)
                    center, scale = layout.geometry()
                geometry.append((layout, center, scale))
            return batch, buffer[:len(batch)], geometry

    buffer = allocate()
    if not prefetch or size == len(jobs):
        for start in range(0, len(jobs), size):
            yield fill(start, buffer)
        return
    spare = allocate()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='sapiens-prepare') as worker:
        current = fill(0, buffer)
        for start in range(size, len(jobs), size):
            pending = worker.submit(copy_context().run, fill, start, spare)
            yield current
            current = pending.result()
            buffer, spare = spare, buffer
        yield current


def decode(heatmaps, center, scale):
    """Decode only the selected COCO17 maps, preserving non-positive missing points."""
    import cv2
    width, height = registry.HEATMAP_SIZE
    if heatmaps.shape != (17, height, width) or not np.isfinite(heatmaps).all():
        raise ValueError('Sapiens Pose returned malformed/non-finite COCO17 heatmaps.')
    points = np.full((17, 2), -1., dtype=np.float32)
    scores = heatmaps.reshape(17, -1).max(axis=1)
    border = registry.BLUR_KERNEL // 2
    for joint in np.flatnonzero(scores > 0):
        heatmap = heatmaps[joint]
        y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
        # Smooth with zero padding, preserve the original maximum, then use
        # derivatives of log response for subpixel localization.
        blurred = cv2.GaussianBlur(np.pad(heatmap, border),
            (registry.BLUR_KERNEL, registry.BLUR_KERNEL), 0)[border:-border, border:-border]
        peak = blurred.max()
        if peak <= 0:
            points[joint] = (x, y)
            continue
        logmap = np.pad(np.log(np.clip(blurred * (scores[joint] / peak), 1e-3, 50.)), 1, mode='edge')
        row, col = y + 1, x + 1
        value = logmap[row, col]
        left, right = logmap[row, col - 1], logmap[row, col + 1]
        top, bottom = logmap[row - 1, col], logmap[row + 1, col]
        gradient = np.array([(right - left) * .5, (bottom - top) * .5])
        cross = .5 * (logmap[row + 1, col + 1] - right - bottom + 2 * value
                       - left - top + logmap[row - 1, col - 1])
        hessian = np.array([[right - 2 * value + left, cross],
                            [cross, bottom - 2 * value + top]], dtype=np.float64)
        hessian += np.eye(2) * np.finfo(np.float32).eps
        try:
            offset = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            offset = np.zeros(2)
        points[joint] = np.array([x, y]) - offset
    return source_coordinates(points, scores, center, scale)


def source_coordinates(points, scores, center, scale):
    """Apply the UDP inverse transform and preserve the missing-joint sentinel."""
    width, height = registry.HEATMAP_SIZE
    valid = scores > 0
    points[valid] = points[valid] / [width - 1, height - 1] * scale + center - scale * .5
    points[~valid] = -1.
    if not np.isfinite(points).all():
        raise ValueError('Sapiens Pose returned non-finite decoded coordinates.')
    return points, np.clip(scores, 0., 1.)
