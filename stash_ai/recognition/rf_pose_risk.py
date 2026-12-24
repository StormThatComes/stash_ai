"""Conservative evidence of unexplained foreground. Never use it as a cut line."""
import numpy as np

from .mask_cleanup import inside

BONES = ((0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def unsupported(mask, points, valid, *, diagnostic=None):
    import cv2
    trusted = valid & inside(mask, points)
    torso = [k for k in (5, 6, 11, 12) if trusted[k]]
    if len(torso) < 2 or trusted.sum() < 5:
        return None
    xy = np.floor(points).astype(np.int32)
    span = float(np.ptp(xy[trusted], axis=0).max())
    if span < 12:
        return None
    # Stay invariant to roll. Cover thick limbs and the torso, not the
    # entire bounding rectangle between a raised hand and an ankle.
    x,y,w,h = cv2.boundingRect(mask.view(np.uint8) if mask.dtype==np.bool_ else (mask!=0).astype(np.uint8))
    if not w or not h:
        return None
    mask = mask[y:y+h, x:x+w]
    xy -= (x,y)
    distance = np.ones((h,w), np.uint8)
    distance[tuple(xy[trusted, ::-1].T)] = 0
    for a, b in BONES:
        if trusted[a] and trusted[b]:
            cv2.line(distance, tuple(xy[a]), tuple(xy[b]), 0)
    if len(torso) >= 3:
        cv2.fillConvexPoly(distance, cv2.convexHull(xy[torso]), 0)
    far = mask & (cv2.distanceTransform(distance, cv2.DIST_L2, 3) > max(5, .14 * span))
    _, _, stats, _ = cv2.connectedComponentsWithStats(far.astype(np.uint8))
    areas = stats[1:, cv2.CC_STAT_AREA]
    total = mask.sum()
    if diagnostic is not None and len(areas) >= 2:
        diagnostic['pair'] = float(np.partition(areas, -2)[-2:].sum() / total)
    return float(areas.max(initial=0) / total)


def inspect(state, points, valid):
    target = state.matches.get(0)
    if target is None:
        return False
    fraction = unsupported(target.mask, points, valid)
    if fraction is None:
        return False
    state.trace[0]['unsupported_fraction'] = round(fraction, 4)
    return fraction >= .2


def check_recovered(records):
    # A missing shoulder or hip band on one side leaves the contact boundary
    # uncertain for both people, even if the two visible hips are distinct.
    for record in records:
        core = set(record.get('support_indices', record.get('rf_measured_core', ())))
        if not (core & {5, 6} and core & {11, 12}):
            for peer in records:
                peer['rf_pose']['merged_signal'] = 'partial_pair_torso'
            return
