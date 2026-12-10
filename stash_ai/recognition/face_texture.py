"""Fine spatial-frequency detail across visible facial features on the encoder input."""
from functools import lru_cache

import cv2
import numpy as np

from . import regional_sharpness as regional

METHOD = 'face-regional-dct-v1'
PATCH = 8
STRIDE = 2
MIN_PATCHES = 8
FOOTPRINT = np.ones((PATCH, PATCH), np.uint8)


def layout(kind, landmarks, matrix):
    if kind != 'profile':
        return {'kind': kind}
    points = np.asarray(landmarks, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]
    # The two detector eye landmarks may describe the same visible eye in profile.
    centers = [points[:2].mean(axis=0), points[2], points[3:].mean(axis=0)]
    return {'kind': 'profile', 'centers': np.asarray(centers).tolist()}


def _labels(geometry, mask):
    if geometry.get('kind') == 'frontal':
        return regional.region_labels(geometry, mask)
    labels = np.zeros(mask.shape, np.uint8)
    if geometry.get('kind') != 'profile':
        return (), labels
    centers = np.asarray(geometry.get('centers'), dtype=np.float64)
    if centers.shape != (3, 2) or not np.isfinite(centers).all():
        return (), labels
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    overlap = np.zeros_like(mask)
    placed = []
    # Keep one vote per location. Prefer the eye and mouth endpoints when
    # a foreshortened nose projects within one patch of either.
    for index in (0, 2, 1):
        cx, cy = centers[index]
        if any(np.linalg.norm(centers[index] - previous) < PATCH for previous in placed):
            continue
        placed.append(centers[index])
        rx, ry = regional.FACE[index + 1][3:]
        inside = ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1
        overlap |= inside & (labels != 0)
        labels[inside] = index + 1
    labels[overlap] = 0
    return ('eye', 'nose', 'mouth'), labels


def centers(geometry, mask):
    """Eligible 8×8 patch centers, shared with the verified inspector overlay."""
    mask = np.asarray(mask, dtype=bool)
    names, labels = _labels(geometry, mask)
    valid = cv2.erode(mask.astype(np.uint8), FOOTPRINT, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    sampled = np.zeros_like(labels)
    sampled[::STRIDE, ::STRIDE] = (labels * valid)[::STRIDE, ::STRIDE]
    return names, labels, sampled


@lru_cache(maxsize=1)
def _bands():
    # Project out the best fitting illumination plane before taking the 2-D DCT.
    axis = np.arange(PATCH)
    y, x = np.indices((PATCH, PATCH))
    plane = np.column_stack((np.ones(PATCH**2), y.ravel(), x.ravel()))
    basis = np.cos(np.pi * (axis + .5) * axis[:, None] / PATCH) * np.sqrt(2 / PATCH)
    basis[0] /= np.sqrt(2)
    filters = np.kron(basis, basis) @ (np.eye(PATCH**2) - plane @ np.linalg.pinv(plane))
    frequency = np.hypot(y, x).ravel()
    bands = []
    for select in ((frequency >= 1.5) & (frequency < 4), (frequency >= 4) & (frequency <= 8)):
        bank = np.ascontiguousarray(filters[select].T, dtype=np.float32)
        covariance = bank.T @ bank
        bands.append((bank, float(np.trace(covariance)), float(np.sqrt(2*np.sum(covariance**2)))))
    return bands


def measure(gray, mask, geometry):
    gray = np.asarray(gray, np.float32)
    finite = np.isfinite(gray)
    names, labels, sampled = centers(geometry, np.asarray(mask, bool) & finite)
    y, x = np.nonzero(sampled)
    regions, scores = {}, []
    if len(y):
        gray = np.where(finite, gray, 0)
        sliding = np.lib.stride_tricks.sliding_window_view(gray, (PATCH, PATCH))
        patches = sliding[y - PATCH//2, x - PATCH//2].reshape(-1, PATCH**2)
        patches -= patches.mean(axis=1, keepdims=True)
        energies = []
        for bank, gain, spread in _bands():
            coefficients = cv2.gemm(patches, bank, 1, None, 0)
            energies.append((np.sum(coefficients**2, axis=1), gain, spread))
        # All stride phases contribute to the regional noise estimate. These
        # central 2×2 cells are disjoint and their derivatives fit inside each patch.
        residual = np.abs(cv2.sepFilter2D(gray, -1, regional.SECOND, regional.SECOND))
        cells = np.lib.stride_tricks.sliding_window_view(residual, (STRIDE, STRIDE))
        noise_samples = cells[y - STRIDE//2, x - STRIDE//2]
    for index, name in enumerate(names, 1):
        selected = sampled[y, x] == index
        count = int(selected.sum())
        possible = int(np.count_nonzero(labels[::STRIDE, ::STRIDE] == index))
        score = None
        if count >= MIN_PATCHES and count >= regional.MIN_COVERAGE * possible:
            # The mixed second difference has noise gain 6. The median
            # absolute standard-normal residual is approximately 0.67449.
            variance = (float(np.median(noise_samples[selected])) / (6 * .67449))**2
            signal = []
            for energy, gain, spread in energies:
                excess = energy[selected] - variance * gain
                signal.append(np.where(excess > 2 * variance * spread, excess, 0.))
            medium, fine = signal
            total = medium + fine
            ratios = np.divide(fine, total, out=np.zeros_like(total), where=total >= 1.)
            score = 100 * float(np.median(ratios))
            scores.append(score)
        regions[name] = dict(score=score, patches=count, possible=possible)
    # With exactly two regions both must clear the floor. A single sharp feature
    # cannot authorize a face even when the remaining regions are occluded.
    combined = None
    if len(scores) >= regional.MIN_REGIONS:
        combined = min(scores) if len(scores) == 2 else float(np.median(scores))
    return dict(texture_sharpness=combined,
                texture_sharpness_regions=len(scores),
                face_texture=dict(method=METHOD, layout=geometry['kind'], regions=regions))
