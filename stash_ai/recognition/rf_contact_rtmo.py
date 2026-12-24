"""Find an independent rival segment without feeding RF masks into RTMO."""
import numpy as np
from PIL import Image

from .mask_cleanup import inside
from .refinement_budget import budget

CHAINS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))


def _predict(state, image, angle, offset):
    from . import rtmo_detector, rtmo_registry, contact_cache
    from .profiling import pipeline_timing
    w = state.workflow

    def compute():
        if w.contact_rtmo is None:
            with pipeline_timing('contact_rtmo_load'):
                w.contact_rtmo = rtmo_detector.load(w.config)
        with (image.transpose(getattr(Image.Transpose, f'ROTATE_{angle}')) if angle else image.copy()) as view:
            from .contact_profile import forward
            with forward('rtmo', getattr(w.contact_rtmo, 'device', None)):
                prediction = w.contact_rtmo.predict(view, conf=.32, iou=.6, max_det=12)[0]
        return prediction.keypoints.xy.numpy(), prediction.keypoints.conf.numpy(), prediction.boxes.conf.numpy()

    if contact_cache.cacheable(state.image):
        config = getattr(w.config, 'data', {})
        pose = config.get('sapiensid', {}).get('pose')
        contract = ('views-v1', rtmo_registry.contract(pose), str(w.device), .32, .6, 12)
        xy, confidence, scores = contact_cache.one('rtmo', contract, (image, angle), compute)
    else:
        xy, confidence, scores = compute()
    x, y = xy.transpose(2, 0, 1)
    if angle == 90:
        xy = np.stack((image.width-1-y, x), axis=-1)
    elif angle == 180:
        xy = np.stack((image.width-1-x, image.height-1-y), axis=-1)
    elif angle == 270:
        xy = np.stack((y, image.height-1-x), axis=-1)
    return angle, xy + np.asarray(offset, dtype=xy.dtype), confidence, scores


def views(state, *, reserve=2, limit=4):
    state = getattr(state, 'contact_source', state)
    allowance = budget(state.image, state.settings)
    if not hasattr(state, 'rtmo_views'):
        state.rtmo_views = []
    for angle in (0, 180, 90, 270)[len(state.rtmo_views):limit]:
        if angle == 0 and hasattr(state, 'rtmo_rgb'):
            state.rtmo_views.append(state.rtmo_rgb)
            continue
        if allowance.remaining <= reserve or not allowance.admit('rf_contact_rtmo'):
            break
        state.rtmo_views.append(_predict(state, state.image, angle, (0, 0)))
    return state.rtmo_views


def cropped(state, mask, trace):
    """Retry a small subject on unmasked RGB, keeping pose and SAM jobs in reserve."""
    from .rf_instances import roi_for
    state = getattr(state, 'contact_source', state)
    if hasattr(state, 'rtmo_crop') or not mask.any():
        return
    y, x = np.where(mask)
    roi = roi_for([(x.min(), y.min(), x.max()+1, y.max()+1)], state.size, .16)
    l, t, r, b = roi
    if (r-l)*(b-t) >= .75*mask.size:
        return
    allowance = budget(state.image, state.settings)
    reserve = 7 if state.settings.get('rf_contact_roi_retry') else 2
    if allowance.remaining <= reserve:
        return
    state.rtmo_crop = trace['rtmo_crop'] = roi
    with state.image.crop(roi) as image:
        for angle in (0, 180):
            if allowance.remaining <= reserve or not allowance.admit('rf_contact_rtmo_crop'):
                break
            yield _predict(state, image, angle, (l, t))


def _matching(edges):
    """Maximum number of one-to-one landmark matches (at most 17 joints)."""
    by_joint = {}
    def place(i, seen):
        for j in np.flatnonzero(edges[i]):
            if j in seen:
                continue
            seen.add(j)
            if j not in by_joint or place(by_joint[j], seen):
                by_joint[j] = i
                return True
        return False
    return sum(place(i, set()) for i in np.flatnonzero(edges.any(axis=1)))


def anchors(mask, xy, confidence, scores, own, distance):
    """Match the owner by multiple landmarks. Only an unambiguous other chain can prompt."""
    valid = (confidence >= .45) & (xy >= 0).all(axis=2)
    if len(xy) < 2 or len(own) < 2:
        return
    own = np.unique(own, axis=0)
    if len(own) < 2:
        return
    nearest = np.linalg.norm(xy[:, :, None] - own[None], axis=-1)
    edges = valid[:, :, None] & (nearest < 2*distance)
    # Duplicated coordinates under different landmark indices are one point.
    agreement = np.zeros(len(xy),dtype=int)
    for i, row in enumerate(edges):
        relevant = np.flatnonzero(row.any(axis=1))
        if len(relevant) >= 2:
            _, unique = np.unique(xy[i,relevant], axis=0, return_index=True)
            agreement[i] = _matching(row[relevant[unique]])
    first, second = np.argsort(-agreement, kind='stable')[:2]
    if agreement[first] < 2 or agreement[first] <= agreement[second] or scores[first] < .55:
        return
    avoid = np.concatenate((own, xy[first, valid[first]]))
    candidates = []
    for j, points in enumerate(xy):
        if first == j or scores[j] < .32:
            continue
        separate = np.linalg.norm(points[:, None] - avoid, axis=-1).min(axis=1) > distance
        good = valid[j] & separate & inside(mask, points)
        links = []
        for chain in CHAINS:
            for a, b in zip(chain, chain[1:]):
                if not (good[a] and good[b]):
                    continue
                start, end = points[a], points[b]
                if (distance < np.linalg.norm(start-end) < 14*distance and
                        inside(mask, np.linspace(start, end, 9)).mean() >= .75):
                    links.extend((a, b))
        if links:
            indices = list(dict.fromkeys(links))[:4]
            candidates.append((float(scores[j]), points[indices]))
    if len(candidates) == 1:
        return candidates[0]


def rivals(state, i, mask, own, distance):
    trace = state.trace[state.indices[i]]
    if not (trace.get('contact_signals') or trace.get('merged_signal')):
        return []
    found = []
    from .rf_contact_consensus import views as agreement
    reserve = 4 if state.settings.get('rf_contact_islands') and 'unsupported_area' in trace.get('contact_signals', ()) else 2
    start = 0
    for keep, limit in (((4, 2), (4, 4), (2, 4)) if reserve == 4 else ((2, 4),)):
        ready = views(state, reserve=keep, limit=limit)
        for angle, xy, conf, scores in ready[start:]:
            hit = anchors(mask, xy, conf, scores, own, distance)
            if hit:
                found.append((hit[0], angle, hit[1]))
        start = len(ready)
        if keep == 4 and agreement(sorted(found, key=lambda x: -x[0]), distance):
            break
    if not found and state.settings.get('rf_contact_roi_retry'):
        for angle, xy, conf, scores in cropped(state, mask, trace):
            hit = anchors(mask, xy, conf, scores, own, distance)
            if hit:
                found.append((hit[0], angle, hit[1]))
    found.sort(key=lambda hit: -hit[0])
    trace['rtmo_rivals'] = [dict(angle=a, score=round(s, 4), points=p.tolist()) for s, a, p in found]
    return found
