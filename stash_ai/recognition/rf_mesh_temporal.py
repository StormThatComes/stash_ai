"""Check mesh endpoints against independent neighbours in the current camera view."""
import numpy as np

from .rf_instances import assignment
from .rf_mesh_quality import scale
from .rf_rotation import LIMBS
from .temporal_prompts import TORSO, borrow


def references(state, boxes, poses, report):
    neighbours, current = getattr(state, 'contact_window', ([], None))
    if not current or not state.settings.get('rf_contact_mesh_temporal'):
        return {}
    # Re-associate after deduplication and retries. Do not rely on slot order.
    costs = np.zeros((len(poses), len(current[1])))
    for i, (xy, valid) in enumerate(poses):
        for j, (_, points) in enumerate(current[1]):
            common = [k for k in TORSO if valid[k] and k in points]
            if len(common) < 2:
                continue
            distance = np.mean([np.linalg.norm(points[k]-xy[k]) for k in common]) / scale(boxes[i])
            if distance < .08:
                costs[i, j] = len(common) / 4 - 2*distance

    unique = {}
    for other in neighbours:
        if other is None:
            continue
        key = tuple(other[0][:2]) if isinstance(other, (tuple,list)) else other
        unique.setdefault(key, other)
    refs = {}
    support = report['mesh_temporal_support'] = [{} for _ in poses]
    for i, j, _ in assignment(costs, .12):
        xy, valid = poses[i]
        core = [k for k in TORSO if valid[k] and k in current[1][j][1]]
        expected = {}
        for k in LIMBS:
            if not valid[k]:
                continue
            samples = []
            for other in unique.values():
                predicted = {}
                borrow(other, current, j, core, 1, {}, local={k: xy[k]}, projected=predicted)
                if k in predicted:
                    samples.append(predicted[k])
            if not samples:
                continue
            status = 'single' if len(samples) == 1 else 'agreed'
            if len(samples) > 1 and np.linalg.norm(np.ptp(samples, axis=0)) > .08 * scale(boxes[i]):
                status = 'conflict'
            support[i][str(k)] = dict(sources=len(samples), status=status)
            if status != 'conflict':
                expected[k] = np.mean(samples, axis=0)
        if len(expected) >= 2:
            refs[i] = expected
    report['mesh_temporal_joints'] = [sorted(refs.get(i, {})) for i in range(len(poses))]
    return refs
