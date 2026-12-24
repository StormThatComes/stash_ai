"""Subtract only unsupported detached components confirmed from two orientations."""
import hashlib

import numpy as np

from .mask_cleanup import inside


def islands(mask, points):
    import cv2
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 3:
        return
    total = int(mask.sum())
    points = np.asarray(points)
    valid = points[inside(mask, points)].astype(int)
    protected = set(labels[valid[:, 1], valid[:, 0]])
    for n in range(1, count):
        x, y, w, h, area = stats[n]
        if n in protected or not max(48, .003*total) <= area <= .06*total:
            continue
        coords = np.array(np.where(labels[y:y+h, x:x+w] == n))
        small, big = np.linalg.eigvalsh(np.cov(coords))
        if big >= 1.6**2 * max(.5, small):
            yield coords[0] + y, coords[1] + x


def alternatives(state, mask, own, distance):
    """The rival can be visible outside RF. Admit only distinct, nearby pose chains."""
    from .rf_contact_rtmo import anchors, views
    from .rf_instances import roi_for
    if next(islands(mask, own), None) is None:
        return []
    y, x = np.where(mask)
    roi = roi_for([(x.min(), y.min(), x.max()+1, y.max()+1)], state.size, .12)
    l, t, r, b = roi
    window = np.zeros_like(mask)
    window[t:b, l:r] = True
    options = []
    for angle, xy, conf, scores in views(state):
        hit = anchors(window, xy, conf, scores, own, distance)
        if hit:
            options.append((hit[0], angle, hit[1]))
    options.sort(key=lambda hit: -hit[0])
    if len(options) < 2:
        return []
    first = options[0][2]
    for option in options[1:]:
        second = option[2]
        closest = np.linalg.norm(first[:, None] - second, axis=-1).min(axis=1)
        if np.count_nonzero(closest < 3*distance) >= 2 and not np.array_equal(first, second):
            return [dict(angle=a, rival=p.tolist()) for _, a, p in (options[0], option)]
    return []


def decode(workflow, image, raw, report):
    own = np.asarray(report['own'], np.float32)
    views = report['island_views']
    if len(views) != 2 or views[0]['angle'] == views[1]['angle']:
        return None
    candidates = list(islands(raw, report['protected']))
    if not candidates:
        report['result'] = 'no_island'
        return None
    report['scores'] = []
    report['decoder_calls'] = 0
    for view in views:
        rival = np.asarray(view['rival'], np.float32)
        keep, a = workflow.prompted(image, own, rival)
        remove, b = workflow.prompted(image, rival, own)
        report['decoder_calls'] += 2
        report['scores'].extend([float(a), float(b)])
        if not all(workflow.settings['rf_negative_min_mask_score'] <= s <= 1 for s in (a, b)):
            report['result'] = 'low_sam_score'
            return None
        if any(m.shape != raw.shape or m.dtype != bool for m in (keep, remove)):
            raise ValueError('Island confirmation requires full-frame boolean masks.')
        foreign = remove & ~keep
        if not inside(keep, own).all() or not inside(foreign, rival).all():
            report['result'] = 'ambiguous_ownership'
            return None
        candidates = [m for m in candidates if foreign[m].mean() >= .80]
        if not candidates:
            report['result'] = 'island_disagreement'
            return None
    result = raw.copy()
    for part in candidates:
        result[part] = False
    report['removed_pixels'] = int(raw.sum()-result.sum())
    report['removed_fraction'] = report['removed_pixels'] / int(raw.sum())
    if not result.any() or report['removed_fraction'] > workflow.settings['rf_negative_max_removed_fraction']:
        report['result'] = 'unsafe_area'
        return None
    report['digest'] = hashlib.sha256(np.packbits(result)).hexdigest()
    return result
