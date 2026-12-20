"""Only a separately anchored part can make a repeated region suspicious."""
import numpy as np

from .mask_cleanup import inside
from .rf_mesh_quality import SEGMENTS

# Sapiens2 SEG class IDs, in the same order as the COCO limb segments.
CLASSES = (11, 7, 20, 16, 12, 8, 21, 17)
NAMES = ('left upper arm', 'left forearm', 'right upper arm', 'right forearm',
         'left thigh', 'left calf', 'right thigh', 'right calf')


def alignment(parts, joints, size, valid):
    """Only score visible limb labels. Clothing and other unlabeled pixels abstain."""
    scale = np.array(parts.shape[::-1]) / size
    values = []
    for (a, b), kind in zip(SEGMENTS, CLASSES, strict=True):
        if not (valid[a] and valid[b]):
            continue
        coords = np.floor(np.linspace(joints[a], joints[b], 9)[1:-1] * scale).astype(int)
        coords = coords[((coords >= 0) & (coords < parts.shape[::-1])).all(1)]
        labels = parts[coords[:, 1], coords[:, 0]]
        measured = labels[np.isin(labels, CLASSES)]
        if len(measured) >= 3:
            values.append(float((measured == kind).mean()))
    return float(np.mean(values)) if values else None


def extras(mask, parts, xy, valid):
    import cv2
    from .rf_contact_parts import _components

    scale = np.array(parts.shape[::-1]) / mask.shape[::-1]
    measured = valid & inside(mask, xy)
    paths = {i: np.linspace(xy[a], xy[b], 13) for i, (a, b) in enumerate(SEGMENTS)
             if measured[a] and measured[b] and np.linalg.norm(xy[a]-xy[b]) >= 10}
    if not paths:
        return []
    protected = np.concatenate([xy[measured], *paths.values()])
    found = []
    for i, line in paths.items():
        bits, labels, regions = _components(mask, parts, [CLASSES[i]], .004)
        if len(regions) < 2:
            continue
        hits = np.floor(line[2:-2] * scale).astype(int)
        samples = labels[hits[:, 1], hits[:, 0]]
        anchors = [key for key, _ in regions if (samples == key).sum() >= 3]
        if len(anchors) != 1:
            continue
        separation = max(6., .35*np.linalg.norm(line[-1]-line[0]))
        for key, (x, y, w, h) in regions:
            if key == anchors[0] or np.any(samples == key):
                continue
            roi = np.s_[y:y+h, x:x+w]
            fg = (bits[roi] & (labels[roi] == key)).astype(np.uint8)
            depth = cv2.distanceTransform(np.pad(fg, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
            if depth.max() < 2:
                continue
            dy, dx = np.unravel_index(depth.argmax(), depth.shape)
            point = (np.array([x+dx, y+dy]) + .5) / scale
            if inside(mask, [point])[0] and np.linalg.norm(protected - point, axis=1).min() > separation:
                found.append(dict(part=NAMES[i], point=point.tolist(), depth=float(depth.max())))
    return sorted(found, key=lambda e: -e['depth'])[:3]
