"""Independent full-frame RTMO landmarks for checking a fitted owner."""
import numpy as np

from .rf_mesh_quality import scale
from .rf_instances import assignment


def match(view, boxes, poses, size):
    _, xy, confidence, scores = view
    valid = ((confidence >= .55) & (scores[:, None] >= .45) &
             (xy >= 0).all(-1) & (xy < size).all(-1))
    costs = np.zeros((len(poses), len(xy)))
    for i, (points, measured) in enumerate(poses):
        unit = scale(boxes[i])
        for j, candidate in enumerate(xy):
            close = measured & valid[j] & (np.linalg.norm(points-candidate, axis=1) < .085*unit)
            # Do not let a cluster of facial points decide ownership.
            if close[5:].sum() < 3 or np.ptp(points[close], axis=0).max() < .12*unit:
                continue
            costs[i, j] = close[5:].sum() / max(1, measured[5:].sum())
    return {i: (xy[j], valid[j]) for i, j, _ in assignment(costs, .12)}


def references(state, boxes, poses, allowance, reserve, report):
    from . import rf_contact_rtmo
    if not state.settings.get('rf_contact_mesh_rgb_verification'):
        return {}
    views = getattr(state, 'rtmo_views', ())
    if not views and not hasattr(state, 'rtmo_rgb'):
        if allowance.remaining <= reserve or not allowance.admit('rf_mesh_rgb'):
            report['mesh_rgb'] = 'budget'
            return {}
        state.rtmo_rgb = rf_contact_rtmo._predict(state, state.image, 0, np.zeros(2))
    options = [(v[0], match(v, boxes, poses, state.image.size))
               for v in (views or [state.rtmo_rgb])]
    # Choose the most complete unambiguous view, independently of mesh scores.
    angle, refs = max(options, key=lambda x: (len(x[1]), sum(v.sum() for _, v in x[1].values())))
    report['mesh_rgb'] = dict(angle=angle, matched=sorted(refs))
    return refs


def checked_confidence(confidence, poses, refs, boxes):
    if not refs or confidence is None:
        return confidence
    result = list(confidence)
    for i, (reference, valid) in refs.items():
        if result[i] is not None:
            disputed = valid & (np.linalg.norm(reference - poses[i][0], axis=1) > .08 * scale(boxes[i]))
            result[i] = np.where(disputed, 0., result[i])
    return result
