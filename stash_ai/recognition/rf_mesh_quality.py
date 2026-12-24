"""Compare projected MHR joints with visible COCO joints in source pixels."""
from dataclasses import dataclass

import numpy as np

from .mask_cleanup import inside

# Compose MHR70_TO_OPENPOSE with OPENPOSE_TO_COCO in the pinned Meta metadata.
COCO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
SEGMENTS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
WEIGHTS = dict(joints=40, limbs=25, separation=20, parts=10, rf=5, rgb=20, temporal=15)


@dataclass
class Candidate:
    source: str
    xy: np.ndarray | None
    plane: np.ndarray | None
    joints: np.ndarray | None
    metrics: dict
    score: float | None

    def summary(self):
        return dict(source=self.source, score=self.score, **self.metrics)


def coco(points):
    values = np.asarray(points, dtype=np.float64)
    if values.ndim == 2 and values.shape[0] >= 70 and values.shape[1] == 2:
        return values[COCO]


def scale(box):
    return max(12., float(np.linalg.norm(np.subtract(box[2:], box[:2]))))


def joint_weights(valid, confidence):
    weights = np.ones(17) if confidence is None else np.clip(np.nan_to_num(confidence), .05, 1.)
    # Five facial landmarks must not outweigh an entire leg.
    weights[:5] /= max(1, valid[:5].sum())
    return weights


def measure(joints, plane, box, size, pose, confidence=None, peer=None, parts=None, mask=None, reference=None,
            part_limbs=False, temporal=None):
    """Missing cues have no weight. Never use inferred points to complete a partial pose."""
    xy, valid = pose
    valid = valid & np.isfinite(xy).all(1)
    if (joints is None or plane is None or valid.sum() < 3 or not np.isfinite(joints[valid]).all()
            or np.ptp(xy[valid], axis=0).max() < 5):
        return {}, None
    unit = scale(box)
    weights = joint_weights(valid, confidence)
    error = np.linalg.norm(joints[valid] - xy[valid], axis=1) / unit
    quality = np.average(1 / (1 + (error / .065)**2), weights=weights[valid])
    metrics = dict(joints=float(quality))
    alignment, importance = [], []
    for a, b in SEGMENTS:
        if not (valid[a] and valid[b]):
            continue
        bone, projected = xy[b] - xy[a], joints[b] - joints[a]
        length, extent = np.linalg.norm(bone), np.linalg.norm(projected)
        if length < max(4., .025 * unit):
            continue
        cosine = np.dot(bone, projected) / max(length * extent, 1.e-6)
        alignment.append(max(0., cosine) * min(length, extent) / max(length, extent))
        importance.append(min(weights[a], weights[b]))
    if alignment:
        metrics['limbs'] = float(np.average(alignment, weights=importance))
    factor = np.array(plane.shape[::-1]) / size
    if peer is not None:
        other = peer[0][peer[1]]
        separate = np.linalg.norm(other[:, None] - xy[valid], axis=-1).min(axis=1) > .05 * unit
        if separate.any():
            metrics['separation'] = 1. - float(inside(plane, other[separate] * factor).mean())
    if reference is not None:
        rgb, ok = reference
        ok = ok & np.isfinite(joints).all(1)
        if ok[5:].sum() >= 3:
            delta = np.linalg.norm(joints[ok] - rgb[ok], axis=1) / unit
            metrics['rgb'] = float(np.average(1 / (1 + (delta / .07)**2), weights=joint_weights(ok, None)[ok]))
    projection_ok = True
    if parts is not None or mask is not None:
        import cv2
        for key, field in (('parts', parts), ('rf', mask)):
            if field is not None:
                support = cv2.resize(field.astype(np.uint8), plane.shape[::-1], interpolation=cv2.INTER_NEAREST)
                if plane.any() and support.any():
                    shared = np.count_nonzero(support[plane])
                    metrics[key] = float(shared / np.count_nonzero(plane))
                    if key == 'rf':
                        projection_ok = (shared >= .05 * np.count_nonzero(support)
                                         and inside(plane, joints[valid] * factor).sum() >= 3)
    if part_limbs and parts is not None:
        from .rf_parts_limbs import alignment
        aligned = alignment(parts, joints, size, valid)
        if aligned is not None:
            metrics['parts'] = aligned
    if temporal:
        delta = np.array([np.linalg.norm(joints[k]-point) / unit for k, point in temporal.items()])
        metrics['temporal'] = float(np.mean(1 / (1 + (delta / .07)**2)))
    score = sum(WEIGHTS[k] * v for k, v in metrics.items()) / sum(WEIGHTS[k] for k in metrics)
    # Veto only the adaptive shortcut. Preserve the calibrated ranking score.
    if not projection_ok:
        metrics['projection_valid'] = 0.
    # A good silhouette alone cannot rescue an unrelated skeleton.
    return ({k: round(v, 4) for k, v in metrics.items()},
            round(float(score), 5) if quality >= .25 and np.count_nonzero(error <= .15) >= 3 else None)
