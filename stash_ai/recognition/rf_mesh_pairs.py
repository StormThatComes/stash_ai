"""Joint selection of two fitted bodies with a fixed, measured assignment."""
from itertools import product

import numpy as np

from .mask_cleanup import inside


def conflict(rows, poses, size):
    """Ignore actual crossings. Only penalize stealing spatially separate landmarks."""
    losses = []
    for i, (xy, valid) in enumerate(poses):
        other, measured = poses[1-i]
        if not measured.any():
            continue
        own = rows[i].joints
        peer = rows[1-i].joints
        plane = rows[1-i].plane
        radius = max(4., .045*np.linalg.norm(np.ptp(xy[valid], axis=0)))
        distinct = np.linalg.norm(xy[:, None] - other[measured], axis=-1).min(axis=1) > radius*1.5
        use = valid & distinct & np.isfinite(peer).all(1)
        if not use.any():
            continue
        distance = np.linalg.norm(xy[use]-peer[use], axis=1)
        own_distance = np.linalg.norm(xy[use]-own[use], axis=1)
        in_peer = inside(plane, xy[use] * np.array(plane.shape[::-1])/size)
        losses.append(float(np.mean((distance < radius) | (in_peer & (distance < own_distance)))))
    return sum(losses) / max(len(losses), 1)


def combinations(groups, poses, size, joint, report):
    from .rf_contact_mesh import exclusive
    from .rf_mesh_review import score

    choices = groups
    if joint and len(poses) == 2:
        # A partial correction can keep an original slot by reference.
        pools = [list({id(c): c for c in column}.values()) for column in zip(*groups, strict=True)]
        choices = product(*pools)
    ranked = []
    trace = []
    for rows in choices:
        value = score(rows)
        if value < 0:
            continue
        planes = exclusive([c.plane for c in rows], len(rows))
        if planes is None:
            continue
        if joint and len(poses) == 2:
            loss = conflict(rows, poses, size)
            value -= .30 * loss
            trace.append(dict(sources=[c.source for c in rows], conflict=round(loss, 4), score=round(value, 5)))
        ranked.append((value, rows, planes))
    if trace:
        report['mesh_pairs'] = trace
    # Prefer the original complete group on equal evidence.
    return sorted(ranked, key=lambda entry: (entry[0], entry[1][0].source == entry[1][-1].source), reverse=True)
