"""Containment measurements shared between identity checks and audit exports."""
import math
import zlib


def _points(person):
    from .face_pose_points import pose_points
    try:
        if len(person.get('keypoints') or ()) == 17 and len(person.get('bounds') or ()) == 4:
            return pose_points(person)
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        # A partial legacy record is different from a measured pose with no head.
        return None


def overlap(payload, person, face):
    from .retained_body_masks import mask_pixels
    import numpy as np
    from scipy.ndimage import label

    record = person.get('pose_refinement') or {}
    box = person.get('bounds')
    if not record.get('mask_valid') or record.get('mask_conflict'):
        return dict(status='invalid_or_contested')
    if not box or len(box) != 4 or record.get('bounds') != box or not all(type(v) is int for v in box):
        return dict(status='invalid_crop')
    l,t,r,b = box
    if not payload:
        return dict(status='not_retained')
    try:
        mask = mask_pixels(payload, r-l, b-t)
    except (ValueError, zlib.error, TypeError, OverflowError):
        return dict(status='unreadable')
    area = int(mask.sum())
    if not area or record.get('mask_pixels', area) != area:
        return dict(status='area_mismatch')
    x,y,w,h = face.box
    x0,y0,x1,y1 = math.floor(x), math.floor(y), math.ceil(x+w), math.ceil(y+h)
    overlap = mask[max(0,y0-t):max(0,y1-t), max(0,x0-l):max(0,x1-l)]
    coverage = int(overlap.sum()) / ((x1-x0)*(y1-y0))
    left, top = math.floor(x+w/2)-l, math.floor(y+h/2)-t
    center = 0 <= left < r-l and 0 <= top < b-t and bool(mask[top,left])
    report = dict(status='measured', face_fraction=round(coverage, 6), center_inside=center)
    if not center:
        return report
    # Match the diagnostic mask replay's eight-neighbour connectivity. This
    # describes containment only, never the head/shoulder ownership proof.
    labels, _ = label(mask, structure=np.ones((3,3), dtype=bool))
    component = labels[top,left]

    def same(p):
        a,b = math.floor(p[0])-l, math.floor(p[1])-t
        return 0 <= a < labels.shape[1] and 0 <= b < labels.shape[0] and bool(labels[b,a] == component)

    if face.landmarks_available:
        report['landmarks_same'] = sum(map(same, face.landmarks))
    if (points := _points(person)) is not None:
        report.update(joints_same=sum(map(same, points.values())), joints_total=len(points),
                      shoulders_same=sum(same(points[k]) for k in (5,6) if k in points))
    return report
