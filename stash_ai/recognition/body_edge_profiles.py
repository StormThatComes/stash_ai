"""Photometric edge profiles sampled at equal distances on the encoder lattice."""
import math

import cv2
import numpy as np

from .blur_quality import SMOOTH, TILE
from .split_blur import DIRECTIONS, PROFILES, profile_taps

KERNEL = np.asarray(SMOOTH, np.float32)
LONG_PROFILES = tuple(tuple(profile_taps(k*dy/math.hypot(dy, dx), k*dx/math.hypot(dy, dx))
                            for k in range(-8, 9)) for dy, dx in DIRECTIONS)


def erode(mask, size):
    return cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def features(image):
    smooth = cv2.sepFilter2D(image, -1, KERNEL, KERNEL)
    gy, gx = np.gradient(smooth)
    xx = cv2.boxFilter(gx*gx, -1, (5, 5))
    yy = cv2.boxFilter(gy*gy, -1, (5, 5))
    xy = cv2.boxFilter(gx*gy, -1, (5, 5))
    coherence = np.hypot(xx-yy, 2*xy) / np.maximum(xx+yy, 1e-8)
    derivative = np.array([1, -2, 1], np.float32)
    highpass = np.abs(cv2.sepFilter2D(image, -1, derivative, derivative))
    return smooth, gy, gx, np.hypot(gy, gx), coherence, highpass


def tile_noise(highpass, mask):
    """Estimate noise from valid second differences; ignore the mask boundary."""
    valid = erode(mask, 3)
    height, width = mask.shape
    result = np.zeros(((height+TILE-1)//TILE, (width+TILE-1)//TILE), np.float32)
    for ty, tx in np.ndindex(result.shape):
        tile = np.s_[ty*TILE:(ty+1)*TILE, tx*TILE:(tx+1)*TILE]
        values = highpass[tile][valid[tile]]
        if values.size:
            result[ty, tx] = np.median(values) / (6*.67449)
    return result


def _crossing(profiles, level):
    right = (profiles >= level).argmax(axis=1)
    rows = np.arange(len(right))
    left_value = profiles[rows, right-1]
    rise = profiles[rows, right] - left_value
    return right-1 + (level-left_value)/rise


def widths(smooth, support, y, x, direction, radius, noise):
    taps = (LONG_PROFILES if radius == 8 else PROFILES)[direction]
    offsets = {(oy, ox) for sample in taps for oy, ox, _ in sample}
    valid = np.logical_and.reduce([support[y+oy, x+ox] for oy, ox in offsets])
    profile = np.stack([sum(weight*smooth[y+oy, x+ox] for oy, ox, weight in sample)
                        for sample in taps], axis=1)
    # Remove a common lighting slope, then require a step with two plateaus.
    flank = 3 if radius == 8 else 2
    jumps = np.diff(profile, axis=1)
    slope = (jumps[:, :flank].mean(1) + jumps[:, -flank:].mean(1))*.5
    profile -= slope[:, None]*np.arange(-radius, radius+1, dtype=np.float32)
    low = profile[:, :2].mean(1)
    high = profile[:, -2:].mean(1)
    sign = np.sign(high-low)
    contrast = np.abs(high-low)
    jumps = np.diff(profile, axis=1)*sign[:, None]
    peak = (profile[:, radius+1]-profile[:, radius-1])*.5*sign
    tail = np.maximum(np.abs(jumps[:, :flank]).mean(1), np.abs(jumps[:, -flank:]).mean(1))
    valid &= (contrast > np.maximum(8., 6*noise)) & (peak > np.maximum(1., 2.5*noise))
    valid &= (tail < .4*peak) & (np.abs(2*radius*slope) < 1.1*contrast)
    valid &= np.abs(jumps).sum(1) <= 1.1*np.abs(profile[:, -1]-profile[:, 0])
    valid &= ((jumps[:, :-1]+jumps[:, 1:])*.5).max(1) <= 1.08*peak
    normalized = (profile-low[:, None])*sign[:, None]/np.maximum(contrast[:, None], .001)
    valid &= (normalized[:, radius] >= .25) & (normalized[:, radius] <= .75)
    normalized = np.maximum.accumulate(np.clip(normalized, 0, 1), axis=1)
    valid &= (normalized[:, 0] < .1) & (normalized[:, -1] >= .9)
    result = np.full(len(x), np.nan)
    if valid.any():
        kept = normalized[valid]
        result[valid] = _crossing(kept, .9) - _crossing(kept, .1)
    return result
