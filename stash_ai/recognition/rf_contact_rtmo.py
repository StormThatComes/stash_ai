"""Find an independent rival segment without feeding RF masks into RTMO."""
import numpy as np
from PIL import Image

from .mask_cleanup import inside
from .refinement_budget import budget

CHAINS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))


def views(state):
    if hasattr(state, 'rtmo_views'):
        return state.rtmo_views
    from . import rtmo_detector
    w = state.workflow
    allowance = budget(state.image, state.settings)
    state.rtmo_views = []
    for angle in (0, 180, 90, 270):
        if allowance.remaining <= 2 or not allowance.admit('rf_contact_rtmo'):
            break
        if w.contact_rtmo is None:
            w.contact_rtmo = rtmo_detector.load(w.config)
        image = state.image
        with (image.transpose(getattr(Image.Transpose, f'ROTATE_{angle}')) if angle else image.copy()) as view:
            prediction = w.contact_rtmo.predict(view, conf=.32, iou=.6, max_det=12)[0]
        xy = prediction.keypoints.xy.numpy()
        x, y = xy.transpose(2, 0, 1)
        if angle == 90:
            xy = np.stack((image.width-1-y, x), axis=-1)
        elif angle == 180:
            xy = np.stack((image.width-1-x, image.height-1-y), axis=-1)
        elif angle == 270:
            xy = np.stack((y, image.height-1-x), axis=-1)
        state.rtmo_views.append((angle, xy, prediction.keypoints.conf.numpy(), prediction.boxes.conf.numpy()))
    return state.rtmo_views


def anchors(mask, xy, confidence, scores, own, distance):
    """Match the owner by multiple landmarks. Only an unambiguous other chain can prompt."""
    valid = (confidence >= .45) & (xy >= 0).all(axis=2)
    if len(xy) < 2 or len(own) < 2:
        return
    nearest = np.linalg.norm(xy[:, :, None] - own[None], axis=-1)
    agreement = (np.where(valid[:, :, None], nearest, np.inf).min(axis=1) < 2*distance).sum(axis=1)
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
    for angle, xy, conf, scores in views(state):
        hit = anchors(mask, xy, conf, scores, own, distance)
        if hit:
            found.append((hit[0], angle, hit[1]))
    found.sort(key=lambda hit: -hit[0])
    trace['rtmo_rivals'] = [dict(angle=a, score=round(s, 4), points=p.tolist()) for s, a, p in found]
    return found
