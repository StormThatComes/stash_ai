"""Clip-local two-subject association. A track label is relative to the first
usable frame and has no meaning in a different clip, scan or identity bank.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from .contact_proposals import Pair


@dataclass(frozen=True)
class Frame:
    pairs: tuple[Pair, ...]
    differences: np.ndarray


@dataclass(frozen=True)
class Assignment:
    pair: Pair
    reverse: bool
    rank: int
    margin: float
    status: str
    refined: bool = False

    @property
    def ordered(self):
        return self.pair.regions[::-1] if self.reverse else self.pair.regions


def _unit(values):
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, 1e-8)


def prepare(image, pairs, features):
    """Pool appearance on each unique mask, then discard the feature maps.

    Input features are the first two spatial maps of the upright RF-DETR
    encoder. No face or global identity evidence enters this comparison.
    """
    import cv2
    from math import sqrt

    if not pairs:
        return None
    if len(pairs) > 256 or any(
        r.size != image.size for pair in pairs for r in pair.regions
    ):
        raise ValueError("invalid contact shortlist or image size")
    by_key = {r.key: r for pair in pairs for r in pair.regions}
    index = {key: i for i, key in enumerate(by_key)}
    left, right = np.array([[index[r.key] for r in p.regions] for p in pairs]).T
    grid = np.stack([r.grid for r in by_key.values()])
    flat = grid.reshape(len(grid), -1).astype(np.float32)
    pixels = cv2.resize(np.asarray(image), (96, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)

    def histogram(planes, bins, other):
        codes = (
            planes[:, :, 0].astype(int) * bins // 256 * other
            + planes[:, :, 1].astype(int) * other // 256
        )
        # Square roots put the dot product on the Bhattacharyya scale.
        return np.sqrt(
            np.stack(
                [
                    np.bincount(codes.ravel(), weights=mask, minlength=bins * other)
                    for mask in flat
                ]
            )
            / flat.sum(1, keepdims=True)
        )

    channels = [
        histogram(pixels, 16, 16),
        histogram(hsv, 24, 8),
        histogram(hsv[:, :, [2, 1]], 16, 8),
        histogram(lab[:, :, [1, 2]], 32, 32),
    ]
    features = np.asarray(features, dtype=np.float32)
    if (
        features.ndim != 4
        or len(features) != 2
        or not features.size
        or not np.isfinite(features).all()
    ):
        raise ValueError("expected two finite contact feature maps")
    _, depth, h, w = features.shape
    weights = (
        np.stack(
            [
                cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
                for m in grid
            ]
        ).reshape(len(grid), -1)
        ** 2
    )
    for layer in features:
        channels.append(_unit(weights @ _unit(layer.reshape(depth, -1).T)))
    # Subtract the co-present subject. One shared background or exposure
    # should add little evidence in either direction.
    diff = np.concatenate([_unit(v[left] - v[right]) for v in channels], axis=1) / sqrt(
        len(channels)
    )
    return Frame(tuple(pairs), diff)


def _orient(matrix):
    # At most 2048 orientations. Pin the first sign to remove mirror symmetry.
    n = len(matrix)
    signs = np.array([(1, *tail) for tail in product((1, -1), repeat=n - 1)])
    total = ((signs @ matrix) * signs).sum(1)
    best = int(total.argmax())
    runner_up = np.partition(total, -2)[-2]
    return signs[best], float((total[best] - runner_up) / (4 * (n - 1)))


def _solve(frames):
    unary = [
        np.log([pair.score / frame.pairs[0].score for pair in frame.pairs])
        for frame in frames
    ]
    chosen = [0] * len(frames)
    seen = set()
    best = None
    for _ in range(5):
        if tuple(chosen) in seen:
            break
        seen.add(tuple(chosen))
        matrix = np.stack([f.differences[j] for f, j in zip(frames, chosen)])
        signs, margin = _orient(matrix @ matrix.T)
        signed = matrix * signs[:, None]
        peers = (signed.sum(0) - signed) / (len(frames) - 1)
        value = sum(u[k] for u, k in zip(unary, chosen)) + (peers * signed).sum()
        if best is None or value > best[0]:
            best = (value, chosen, signs, peers, margin)
        # Re-evaluate each silhouette against the other frames only.
        chosen = [
            int((prior + 2 * np.abs(f.differences @ peer)).argmax())
            for f, prior, peer in zip(frames, unary, peers)
        ]
    return best[1:]


def _boundary(region):
    # A two-cell inset tolerates slight padding in the proposal decoder.
    g = region.grid
    perimeter = g[2].sum() + g[-3].sum() + g[:, 2].sum() + g[:, -3].sum()
    return float(perimeter) / np.sqrt(float(g.sum()))


def _refine(frame, current, sign, peer):
    """Compare alternatives without letting replacements vote for each other."""
    if len(frame.pairs) < 2:
        return current, sign
    costs = {}

    def penalty(pair):
        a, b = pair.regions
        for r in (a, b):
            if r.key not in costs:
                costs[r.key] = _boundary(r)
        # Border truncation often indicates a referee or another bystander.
        # Overlap and confidence imbalance are additional leakage risks.
        return (
            0.6 * (costs[a.key] + costs[b.key])
            + 2 * pair.overlap
            + abs(a.score - b.score)
        )

    appearance = frame.differences @ peer
    utility = np.array(
        [np.log(p.score) - penalty(p) for p in frame.pairs]
    ) + 2 * np.abs(appearance)
    best = int(utility.argmax())
    if utility[best] - utility[current] <= 0.5 or abs(appearance[best]) <= 1e-6:
        return current, sign
    return best, np.sign(appearance[best])


def assign(frames):
    """Return one mutually exclusive pair per usable cue or an explicit gap."""
    if not 1 <= len(frames) <= 12:
        raise ValueError("contact clips need 1 to 12 frames")
    valid = [f for f in frames if f is not None]
    if len(valid) < 2:
        return [
            None if f is None else Assignment(f.pairs[0], False, 1, 0.0, "isolated")
            for f in frames
        ]
    indices, signs, peers, margin = _solve(valid)
    result = []
    for f, k, sign, peer in zip(valid, indices, signs, peers):
        original = k
        if margin > 1e-6 and len(valid) >= 3:
            k, sign = _refine(f, k, sign, peer)
        score = float(sign * (f.differences[k] @ peer))
        state = "candidate" if min(margin, score) > 1e-6 else "ambiguous"
        result.append(
            Assignment(
                f.pairs[k],
                bool(sign < 0),
                k + 1,
                min(margin, score),
                state,
                k != original,
            )
        )
    it = iter(result)
    return [next(it) if f is not None else None for f in frames]
