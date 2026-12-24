"""Detect attached foreground from oriented cross sections, without cutting the input."""
import numpy as np

from .mask_cleanup import inside
from .rf_mesh_quality import SEGMENTS


def profile(mask, points, valid):
    measured = valid & inside(mask, points)
    span = np.ptp(points[measured], axis=0).max() if measured.any() else 0
    flagged = []
    for a, b in SEGMENTS:
        if not (measured[a] and measured[b]):
            continue
        bone = points[b] - points[a]
        length = np.linalg.norm(bone)
        if length < max(14., .08 * span):
            continue
        # Avoid joints and compare both sides at the same depth in the image.
        centers = points[a] + np.linspace(.20, .80, 13)[:, None] * bone
        normal = np.array([-bone[1], bone[0]]) / length
        radius = max(10, int(.68 * length))
        offsets = np.arange(-radius, radius+1)
        grid = centers[:, None, :] + offsets[None, :, None] * normal
        rows = inside(mask, grid.reshape(-1, 2)).reshape(len(centers), -1)
        # Truncated runs provide only a lower bound. Ignore frame-edge clipping.
        distances = []
        for half in (rows[:, radius::-1], rows[:, radius:]):
            distances.append(np.argmin(np.pad(half, ((0, 0), (0, 1))), axis=1))
        left, right = np.stack(distances)
        width = left + right - 1
        shift = (right - left) / np.maximum(1, width)
        complete = (np.maximum(left, right) <= radius) & (np.minimum(left, right) >= 2)
        for edge in (centers - left[:, None] * normal, centers + right[:, None] * normal):
            complete &= ((edge >= 0) & (edge < mask.shape[::-1])).all(axis=1)
        for side in (-1, 1):
            wide = complete & (width >= max(9., .36 * length)) & (side * shift >= .38)
            runs = np.flatnonzero(np.diff(np.r_[False, wide, False])).reshape(-1, 2)
            if not len(runs) or (runs[:, 1] - runs[:, 0]).max() < 8:
                continue
            # A second measured limb in the wider half explains the silhouette.
            med = np.median(centers[wide], axis=0)
            reach = np.median((right if side > 0 else left)[wide])
            tip = med + side * normal * .65 * reach
            other = measured.copy()
            other[[a, b]] = False
            if (np.linalg.norm(points[other]-tip, axis=1) < .6 * reach).any():
                continue
            flagged.append(dict(segment=[a, b], tip=tip.tolist(), width=round(float(np.median(width[wide])), 1),
                                offset=round(float(np.median(abs(shift[wide]))), 3),
                                samples=int(wide.sum())))
    return flagged
