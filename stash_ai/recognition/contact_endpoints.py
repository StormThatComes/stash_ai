"""Rescue a clipped participant at the boundary of an ordered contact clip."""

from dataclasses import replace
import numpy as np


def _grids(regions):
    return np.stack([r.grid.ravel() for r in regions]).astype(np.float32)


def _endpoint(frame, current, other):
    anchor = _grids(current.ordered)
    neighbors = np.stack([_grids(d.ordered) for d in other])
    # Require the adjacent view to be the unique closest on foreground,
    # independent of its assigned order. Avoid skipping intervening frames.
    union = anchor.max(axis=0)
    context = neighbors.max(axis=1)
    common = context @ union
    similarity = common / (union.sum() + context.sum(axis=1) - common)
    if similarity[0] < 0.4 or similarity[0] <= similarity[1:].max():
        return current

    targets = neighbors[0]
    masks = np.stack([_grids(p.regions) for p in frame.pairs])
    overlap = masks @ targets.T
    iou = overlap / (
        masks.sum(axis=2)[:, :, None] + targets.sum(axis=1) - overlap
    )
    owned = np.stack([
        np.diagonal(iou[:, ::step], axis1=1, axis2=2) for step in (1, -1)
    ])
    baseline = owned[int(current.reverse), current.rank - 1]
    # One side must provide a spatial anchor. A simultaneous displacement
    # (pan, throw, swap) does not identify a missing participant.
    if baseline.min() > 0.05 or baseline.max() < 0.15:
        return current
    floor = owned.min(axis=2)
    reverse, k = np.unravel_index(floor.argmax(), floor.shape)
    if (
        floor[reverse, k] < 0.2
        or np.any(owned[reverse, k] < baseline)
        or floor[1 - reverse, k] >= floor[reverse, k]
        or frame.pairs[k].score < current.pair.score / 3
    ):
        return current
    return replace(
        current, pair=frame.pairs[k], reverse=bool(reverse), rank=int(k) + 1,
        endpoint_retry=True,
    )


def rescue(frames, decisions):
    if (
        len(frames) < 4
        or any(d is None or d.status != "candidate" or d.color_retry for d in decisions)
    ):
        return decisions
    result = list(decisions)
    result[0] = _endpoint(frames[0], decisions[0], decisions[1:])
    result[-1] = _endpoint(frames[-1], decisions[-1], decisions[-2::-1])
    return result
