"""Fine detail in independently supported regions of an encoder input."""
from functools import lru_cache

import cv2
import numpy as np


METHOD = 'regional-gradient-reblur-v1'
MIN_CENTERS = 32
MIN_COVERAGE = .25
MIN_REGIONS = 2
FACE = (('image_left_eye', 38.3, 51.7, 12., 7.), ('image_right_eye', 73.5, 51.5, 12., 7.),
        ('nose', 56., 71.7, 10., 9.), ('mouth', 56., 92., 16., 7.))
BODY = (('head', (0, 1, 2, 3, 4)), ('torso', (5, 6, 11, 12)),
        ('arms', (7, 8, 9, 10)), ('legs', (13, 14, 15, 16)))
QUADRANTS = ('upper_left', 'upper_right', 'lower_left', 'lower_right')
SMOOTH = np.array([.25, .5, .25], np.float32)
SECOND = np.array([1., -2., 1.], np.float32)
FOOTPRINT = np.ones((5, 5), np.uint8)


def face_layout(face):
    from .face_frame import axis
    from .visibility import VisibilityGeometryError
    try:
        _, profile = axis(face.landmarks, *face.box[2:])
    except VisibilityGeometryError:
        return {'kind': 'unavailable'}
    return {'kind': 'profile' if profile else 'frontal'}


def body_layout(points, size, resize, support=None):
    """Project surviving crop-local COCO points through the RGB square pad/resize."""
    fallback = {'kind': 'silhouette' if support is not None else 'unavailable'}
    if points is None:
        return fallback
    width, height = size
    side = resize.square_side(width, height)
    scale = 384 / side
    padx, pady = (side - width) // 2, (side - height) // 2
    groups = []
    for _, indices in BODY:
        centers = []
        for i in indices:
            x, y = points[i]
            if 0 <= x < width and 0 <= y < height:
                centers.append([round((x + padx + .5)*scale - .5), round((y + pady + .5)*scale - .5)])
        groups.append(centers)
    if sum(bool(centers) for centers in groups) >= MIN_REGIONS:
        radius = max(4, min(14, round(.09 * min(size) * scale)))
        pose = {'kind': 'pose', 'radius': radius, 'centers': groups}
        if support is None:
            return pose
        # A partial silhouette may expose different parts than the surviving joints.
        # Choose the layout from geometry before looking at any sharpness scores.
        _, labels = region_labels(pose, support)
        counts, areas = _counts(labels, interior(support))
        if sum(_covered(n, a) for n, a in zip(counts, areas)) >= MIN_REGIONS:
            return pose
    return fallback


@lru_cache(maxsize=1)
def _face_labels():
    y, x = np.ogrid[:112, :112]
    labels = np.zeros((112, 112), np.uint8)
    for i, (_, cx, cy, rx, ry) in enumerate(FACE, 1):
        labels[((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1] = i
    labels.flags.writeable = False
    return labels


def region_labels(layout, support):
    """Named, disjoint center regions, shared with the verified Inspect overlay."""
    kind = layout['kind']
    if kind == 'frontal':
        return tuple(row[0] for row in FACE), _face_labels()
    labels = np.zeros(support.shape, np.uint8)
    if kind == 'pose':
        overlap = np.zeros(support.shape, bool)
        for i, centers in enumerate(layout['centers'], 1):
            patch = np.zeros_like(labels)
            for x, y in centers:
                cv2.circle(patch, (x, y), layout['radius'], 1, -1)
            inside = patch.astype(bool)
            overlap |= inside & (labels != 0)
            labels[inside] = i
        labels[overlap] = 0  # One physical patch cannot vote for two body parts.
        return tuple(row[0] for row in BODY), labels
    if kind == 'silhouette':
        ys, xs = np.nonzero(support)
        if ys.size:
            mid_x = (xs.min() + xs.max() + 1) // 2
            mid_y = (ys.min() + ys.max() + 1) // 2
            labels[ys, xs] = 1 + (xs >= mid_x) + 2*(ys >= mid_y)
        return QUADRANTS, labels
    return (), labels


def interior(support):
    return cv2.erode(support.astype(np.uint8), FOOTPRINT, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0).astype(bool)


def _counts(labels, valid):
    areas = np.bincount(labels.ravel(), minlength=5)[1:]
    counts = np.bincount(labels[valid], minlength=5)[1:]
    return counts.tolist(), areas.tolist()


def _covered(count, area):
    return count >= MIN_CENTERS and count >= MIN_COVERAGE * area


def _energy(gray):
    dy, dx = np.gradient(gray)
    return dx*dx + dy*dy


def measure(gray, support, layout):
    gray = np.asarray(gray, np.float32)
    finite = np.isfinite(gray)
    support = np.asarray(support, bool) & finite
    names, labels = region_labels(layout, support)
    regions = {}
    scores = []
    if names:
        gray = np.where(finite, gray, 0)
        valid = interior(support)
        counts, areas = _counts(labels, valid)
        fine = _energy(gray)
        coarse = _energy(cv2.sepFilter2D(gray, -1, SMOOTH, SMOOTH))
        residual = np.abs(cv2.sepFilter2D(gray, -1, SECOND, SECOND))
        for index, (name, count, area) in enumerate(zip(names, counts, areas, strict=True), 1):
            score = None
            if _covered(count, area):
                selected = valid & (labels == index)
                # The mixed second difference has unit-white-noise gain 6 in amplitude.
                variance = (float(np.median(residual[selected])) / (6 * .67449))**2
                base = float(fine[selected].mean()) - variance
                if base > max(2., 3*variance):
                    # Squared norms of the two summed gradient filters are 1 and 15/128.
                    blurred = max(0., float(coarse[selected].mean()) - (15/128)*variance)
                    score = float(100*np.clip(1 - blurred/base, 0, 1))
                    scores.append(score)
            regions[name] = {'score': score, 'pixels': count, 'area': area}
    return dict(regional_sharpness=float(np.median(scores)) if len(scores) >= MIN_REGIONS else None,
                regional_sharpness_regions=len(scores),
                regional_detail={'method': METHOD, 'layout': layout['kind'], 'regions': regions})
