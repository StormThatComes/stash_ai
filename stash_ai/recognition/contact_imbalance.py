"""Detect a merged main subject tracked alongside a tiny background figure."""

from dataclasses import replace
import numpy as np


def _dominant(decision):
    small, large = sorted(decision.ordered, key=lambda r: int(r.grid.sum()))
    if int(small.grid.sum()) * 8 < int(large.grid.sum()):
        return large.grid
    return None


def _splits(frame, foreground):
    indices = []
    for k, pair in enumerate(frame.pairs):
        a, b = (r.grid for r in pair.regions)
        left, right = int(a.sum()), int(b.sum())
        if min(left, right) * 5 < max(left, right):
            continue
        union = a | b
        # Both masks together should explain the previous large silhouette.
        common = np.count_nonzero(union & foreground)
        if common * 2 >= np.count_nonzero(union | foreground):
            indices.append(k)
    return indices


def recover(frames, decisions, solve):
    affected = {
        i: mask for i, d in enumerate(decisions)
        if d is not None and d.status == "candidate" and (mask := _dominant(d)) is not None
    }
    if len(affected) < 2:
        return decisions
    choices = {i: _splits(frames[i], mask) for i, mask in affected.items()}
    retry = list(frames)
    for i, indices in choices.items():
        f = frames[i]
        retry[i] = replace(
            f, pairs=tuple(f.pairs[k] for k in indices),
            differences=f.differences[indices],
            chroma=None if f.chroma is None else f.chroma[indices],
        ) if indices else None
    result = list(decisions)
    if sum(bool(c) for c in choices.values()) >= 2:
        proposed = solve(retry)
        if all(d is None or d.status == "candidate" for d in proposed):
            for i, d in enumerate(proposed):
                if d is not None:
                    rank = choices[i][d.rank - 1] + 1 if i in choices else d.rank
                    result[i] = replace(d, rank=rank, imbalance_retry=True)
    for i in affected:
        if not result[i].imbalance_retry:
            result[i] = replace(decisions[i], status="ambiguous", imbalance_retry=True)
    return result
