"""Spatially supported 10–90% transition widths on SapiensID luminance."""
import math

import cv2
import numpy as np

from . import body_edge_profiles as profiles
from .blur_quality import TILE
from .sharpness_gates import BODY_EDGE_METHOD
from .split_blur import DIRECTIONS

ANGLES = (0, 90, 45, 135)
MIN_TILES = 3


def empty(reason):
    return dict(width_px=None, reason=reason, tiles=0, centers=0, directions=[])


def _outline(mask):
    # Exclude interiors of holes. A crop can span several disconnected limbs.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outer = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(outer, contours, -1, 1, cv2.FILLED)
    signed = (cv2.distanceTransform(outer, cv2.DIST_L2, 5)
              - cv2.distanceTransform(1-outer, cv2.DIST_L2, 5))
    ny, nx = np.gradient(cv2.GaussianBlur(signed, (0, 0), 1.5))
    return outer, np.abs(signed) <= 3.5, ny, nx, np.hypot(ny, nx)


def _crosses_outline(geometry, dy, dx):
    outer, band, ny, nx, magnitude = geometry
    length = math.hypot(dx, dy)
    selected = band & (np.abs(dy*ny+dx*nx) >= .9*magnitude*length)
    for distance in (3, 5):
        oy, ox = round(distance*dy/length), round(distance*dx/length)
        selected &= np.roll(outer, (oy, ox), (0, 1)) != np.roll(outer, (-oy, -ox), (0, 1))
    return selected


def _spatial_summary(y, x, widths, strength, ncols):
    # One strongest representative per 4px cell. A long edge in one tile
    # then has the same vote as any other supported 32px tile.
    subcells = y//4*((strength.shape[1]+3)//4)+x//4
    order = np.lexsort((-strength[y, x], subcells))
    keep = order[np.r_[True, np.diff(subcells[order]) != 0]]
    tile_ids = y[keep]//TILE*ncols+x[keep]//TILE
    tiles, counts = np.unique(tile_ids, return_counts=True)
    tiles = tiles[counts >= 2]
    if len(tiles) < MIN_TILES:
        return None
    ty, tx = np.divmod(tiles, ncols)
    if max(np.ptp(ty), np.ptp(tx)) < 2:
        return None
    medians = [np.median(widths[keep[tile_ids == tile]]) for tile in tiles]
    return float(np.median(medians)), tiles, keep[np.isin(tile_ids, tiles)]


def _measure(features, support, outline=None):
    smooth, gy, gx, magnitude, coherence, highpass = features
    summary = empty('insufficient_edge_support')
    marks = np.zeros(support.shape, np.uint8)
    eligible = profiles.erode(support, 11) & (coherence >= .8)
    # Bound even the longest profile indices before sampling.
    eligible[:8] = eligible[-8:] = False
    eligible[:, :8] = eligible[:, -8:] = False
    if not eligible.any():
        return summary, marks
    smooth_support = profiles.erode(support, 5)
    noise = profiles.tile_noise(highpass, support)
    used_tiles = set()
    for index, (dy, dx) in enumerate(DIRECTIONS):
        strength = np.abs(gx*dx+gy*dy)/math.hypot(dy, dx)
        selected = eligible & (strength >= math.cos(math.pi/8)*magnitude) & (strength > 1.)
        selected &= (strength > np.roll(strength, (dy, dx), (0, 1)))
        selected &= (strength >= np.roll(strength, (-dy, -dx), (0, 1)))
        if outline is not None:
            selected &= _crosses_outline(outline, dy, dx)
        y, x = np.nonzero(selected)
        if not len(y):
            continue
        sigma = noise[y//TILE, x//TILE]
        widths = profiles.widths(smooth, smooth_support, y, x, index, 8, sigma)
        missing = ~np.isfinite(widths)
        if missing.any():
            widths[missing] = profiles.widths(smooth, smooth_support, y[missing], x[missing], index, 5, sigma[missing])
        valid = np.isfinite(widths)
        if not valid.any():
            continue
        y, x, widths = y[valid], x[valid], widths[valid]
        spatial = _spatial_summary(y, x, widths, strength, noise.shape[1])
        if spatial is None:
            continue
        median, tiles, keep = spatial
        used_tiles.update(tiles.tolist())
        summary['directions'].append(dict(angle=ANGLES[index], width_px=median, tiles=len(tiles), centers=len(keep)))
        summary['centers'] += len(keep)
        # Preview-only quantization to quarter pixels. Thresholds use the float.
        marks[y[keep], x[keep]] = index*64 + np.clip(np.rint(widths[keep]*4), 1, 63).astype(np.uint8)
    summary['tiles'] = len(used_tiles)
    if len(summary['directions']) >= 2:
        summary.update(width_px=max(item['width_px'] for item in summary['directions']), reason='measured')
    return summary, marks


def measure(gray, interior, real, silhouette):
    """Interior profiles stay fully inside foreground; outline profiles cross real RGB."""
    finite = np.isfinite(gray)
    features = profiles.features(np.where(finite, gray, 0).astype(np.float32))
    inside, inside_marks = _measure(features, interior & finite)
    if silhouette.any() and not silhouette.all():
        from .body_quality_cache import outline
        boundary, outline_marks = outline(gray,real,silhouette,
            lambda: _measure(features, real & finite, _outline(silhouette)))
    else:
        boundary, outline_marks = empty('no_outer_contour'), np.zeros(gray.shape, np.uint8)
    return dict(method=BODY_EDGE_METHOD, interior=inside, outline=boundary), (inside_marks, outline_marks)
