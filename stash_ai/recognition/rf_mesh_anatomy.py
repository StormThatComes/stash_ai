"""Check an RF mask against anchored projections and measured COCO limbs.

Only compare visible evidence. A projection can extend behind another person or
outside the crop. Missing projected area alone is never an anatomy failure.
"""
import numpy as np

from .mask_cleanup import inside
from .rf_mesh_quality import SEGMENTS

LIMBS = ('left upper arm', 'left forearm', 'right upper arm', 'right forearm',
         'left thigh', 'left shin', 'right thigh', 'right shin')
STATUSES = ('no_mask', 'no_projection', 'insufficient_pose', 'unanchored',
            'partial', 'consistent', 'excess_foreground', 'limb_gap')


def public(result):
    """Keep Inspect and anonymous exports independent of model-specific geometry."""
    if not isinstance(result, dict) or result.get('status') not in STATUSES:
        return {}
    summary = dict(status=result['status'])
    for key in ('coverage', 'outside'):
        value = result.get(key)
        if type(value) in (float, int) and 0 <= value <= 1:
            summary[key] = value
    checked = result.get('checked')
    if type(checked) is int and 0 <= checked <= len(LIMBS):
        summary['checked'] = checked
    if isinstance(gaps := result.get('gaps'), (tuple, list)):
        summary['gaps'] = [i for i in gaps[:len(LIMBS)] if type(i) is int and 0 <= i < len(LIMBS)]
    return summary


def measure(mask, plane, pose, rival=None):
    """Return small JSON data, never camera geometry or an inferred foreground."""
    import cv2

    if mask is None or not mask.any():
        return dict(status='no_mask')
    if plane is None:
        return dict(status='no_projection')
    # Candidate validation can receive a plane enlarged to source resolution.
    if max(plane.shape) > 512:
        size = tuple(max(1, round(d * 512 / max(plane.shape))) for d in plane.shape[::-1])
        def resize(value):
            return cv2.resize(value.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        plane = resize(plane)
        if rival is not None:
            rival = resize(rival)
    if np.count_nonzero(plane) < 32:
        return dict(status='no_projection')
    xy, valid = pose
    scale = np.divide(plane.shape[::-1], mask.shape[::-1])
    points = xy * scale
    measured = valid & np.isfinite(points).all(axis=1)
    points[~measured] = -1
    measured &= (points >= 0).all(1) & (points < plane.shape[::-1]).all(1)
    if measured.sum() < 5 or measured[[5, 6, 11, 12]].sum() < 2:
        return dict(status='insufficient_pose')
    span = float(np.ptp(points[measured], axis=0).max())
    if span < 12:
        return dict(status='insufficient_pose')
    foreground = mask if mask.shape == plane.shape else cv2.resize(
        mask.astype(np.uint8), plane.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    area = int(foreground.sum())
    if area < 32:
        return dict(status='no_mask')

    radius = max(2, round(.05 * span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    envelope = cv2.dilate(plane.astype(np.uint8), kernel)
    anchored = measured & inside(envelope, points) & inside(foreground, points)
    overlap = int(np.count_nonzero(foreground & plane))
    coverage = overlap / int(plane.sum())
    if (anchored.sum() < max(5, .7 * measured.sum()) or anchored[[5, 6, 11, 12]].sum() < 2
            or coverage < .5 or overlap < .1 * area):
        return dict(status='unanchored', coverage=round(coverage, 4))

    # A thin seam around the fit and the measured limb corridors are uncertain.
    # Only flag gaps on long segments supported by the projected body itself.
    checked, gaps = 0, []
    for index, (a, b) in enumerate(SEGMENTS):
        if not (anchored[a] and anchored[b]):
            continue
        length = np.linalg.norm(points[a] - points[b])
        if not max(6, .05 * span) <= length <= .65 * span:
            continue
        samples = np.linspace(points[a], points[b], 13)
        cv2.line(envelope, tuple(points[a].astype(int)), tuple(points[b].astype(int)), 1, 2 * radius)
        if inside(plane, samples).mean() < .85:
            continue
        checked += 1
        if inside(foreground, samples).mean() < .6:
            gaps.append(index)
    if rival is None:
        outside = foreground & ~envelope.astype(bool)
    else:
        # The two fitted planes are exclusive. Pixels between them have unknown depth.
        outside = foreground & rival & ~envelope.astype(bool)
    _, _, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8))
    largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
    excess = checked > 0 and largest >= max(32, .12 * area)
    status = 'excess_foreground' if excess else 'limb_gap' if gaps else 'consistent' if checked else 'partial'
    return dict(status=status, coverage=round(coverage, 4), outside=round(largest / area, 4),
                checked=checked, gaps=gaps)


def describe(result):
    result = public(result)
    if not result:
        return 'Mask anatomy unavailable'
    fields = ['Mask anatomy: ' + result['status'].replace('_', ' ')]
    if 'coverage' in result:
        fields.append(f"projection covered={result['coverage']:.0%}")
    if 'outside' in result:
        fields.append(f"largest excess={result['outside']:.0%}")
    if result.get('gaps'):
        fields.append('gaps=' + ', '.join(LIMBS[i] for i in result['gaps']))
    return ' | '.join(fields)


def improves(before, after):
    """Require independent support for the new, less certain corrective path."""
    return (before['status'] == 'excess_foreground' and not before['gaps'] and 'outside' in after
            and after['checked'] >= before['checked']
            and after['outside'] <= before['outside'] - .05
            and after['coverage'] >= before['coverage'] - .03
            and not after['gaps'])
