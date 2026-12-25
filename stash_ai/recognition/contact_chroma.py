"""Use repeated, opposed garment hues only to resolve a weak local orientation."""

from dataclasses import replace
import numpy as np


def signals(hsv, masks, left, right):
    """Saturation-weighted area in twelve circular bins on the common grid."""
    hue, sat, value = hsv.reshape(-1, 3).T
    code = ((hue.astype(int) + 7) // 15) % 12
    weight = (sat.astype(np.float32) / 255) ** 2 * (sat > 90) * (value > 35)
    bins = masks @ (np.eye(12, dtype=np.float32)[code] * weight[:, None])
    return np.stack((bins[left], bins[right]), axis=1)


def _opponents(data):
    # Require two well separated hues with appreciable support on opposite
    # sides. A very large bright mask in just one frame cannot carry the clip.
    i, j = np.triu_indices(12, 1)
    apart = np.minimum(j - i, 12 - j + i) >= 3
    i, j = i[apart], j[apart]
    votes = np.zeros(len(i), dtype=int)
    mass = np.zeros(len(i))
    for count in data:
        diff = count[:, 0] - count[:, 1]
        a, b = diff[:, i], diff[:, j]
        valid = (a * b < 0) & (np.minimum(abs(a), abs(b)) >= 40)
        votes += valid.any(axis=0)
        mass += np.sqrt(np.where(valid, -a * b, 0)).max(axis=0).clip(max=160)
    mass[votes < votes.max()] = 0
    k = mass.argmax()
    if votes[k] * 2 < len(data) or np.count_nonzero(mass >= 0.9 * mass[k]) != 1:
        return None
    return i[k], j[k]


def resolve(frames, decisions):
    """Do not resolve missing masks, gray clips or an ambiguous hue pairing."""
    if (
        len(frames) < 3
        or any(d.status != "candidate" for d in decisions)
        or min(d.margin for d in decisions) >= 0.05
        or any(f.chroma is None for f in frames)
    ):
        return decisions
    data = [f.chroma for f in frames]
    opposed = _opponents(data)
    if opposed is None:
        return decisions
    i, j = opposed
    chosen = []
    for f, d, count in zip(frames, decisions, data, strict=True):
        diff = count[:, 0] - count[:, 1]
        separation = -diff[:, i] * diff[:, j]
        k = d.rank - 1
        # Both colors in one region can indicate a merged foreground.
        # Only replace it when another proposal clearly separates the hues.
        if separation[k] <= 0 and separation.max() >= 40**2:
            k = int(separation.argmax())
        # Shrink tiny signals towards zero, including after a camera cut.
        contrast = diff[k] / (10 + count[k].sum(axis=0))
        polarity = float(contrast[i] - contrast[j])
        if abs(polarity) < 0.2:
            return decisions
        chosen.append((k, (polarity < 0) != d.reverse))
    # Keep the first track convention. Preserve the low margin for review.
    flip = chosen[0][1]
    if all(k == d.rank - 1 and sign == flip for d, (k, sign) in zip(decisions, chosen)):
        return decisions
    return [
        replace(
            d,
            pair=f.pairs[k],
            rank=k + 1,
            reverse=(d.reverse != sign) != flip,
            color_retry=True,
        )
        for f, d, (k, sign) in zip(frames, decisions, chosen, strict=True)
    ]
