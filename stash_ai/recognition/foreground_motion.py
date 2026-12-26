"""Simultaneous foreground correspondences with reciprocal spatial vetoes."""
import json
import math

from .body_identity import independent, quality
from .track_geometry import torso_points


def signature(row):
    raw = quality(row).get('frame_signature')
    if isinstance(raw, str) and len(raw) == 96:
        try:
            values = bytes.fromhex(raw)
        except ValueError:
            return
        if len(values) == 48:
            return values


def frame_distance(a, b):
    x, y = signature(a), signature(b)
    if x and y and quality(a).get('frame_size') == quality(b).get('frame_size'):
        return sum(abs(u - v) for u, v in zip(x, y)) / len(x)
    return math.inf


def torso(row):
    pose = json.loads(row['geometry'])
    points = torso_points(pose)
    if len(points) != 4:
        return
    x, y, right, bottom = pose['bounds']
    if not 0 < right - x < bottom - y:
        return
    return tuple(sum(values) / 4 for values in zip(*points.values())), bottom - y


def align(first, second, settings, score, allows):
    """Match complete frames or abstain. A good mean cannot hide one swap."""
    if len(first) < 3 or len(first) != len(second) or len(first) > 12:
        return
    delta = frame_distance(first[0], second[0])
    if delta > 3:
        return
    left, right = ([torso(r) for r in group] for group in (first, second))
    if not all(left + right):
        return
    distances = [[math.dist(x, y) for y, _ in right] for x, _ in left]
    pairs = []
    for i, (a, (_, h)) in enumerate(zip(first, left)):
        j = min(range(len(right)), key=distances[i].__getitem__)
        b = second[j]
        size = min(h, right[j][1])
        travel = distances[i][j]
        rival = min(min(d for k, d in enumerate(distances[i]) if k != j),
                    min(row[j] for k, row in enumerate(distances) if k != i))
        if (max(h, right[j][1]) > 1.25 * size or travel > .16 * size
                or rival < travel + .12 * size or not allows(a, b)
                or len(independent([a, b], settings)) != 2):
            return
        value = score(a, b)
        if not math.isfinite(value) or value < settings['cohesion_threshold']:
            return
        pairs.append((a, b, dict(score=value, motion=float(travel / size), frame_distance=delta)))
    if sum(p['score'] for _, _, p in pairs) / len(pairs) >= settings['match_threshold'] + .1:
        return pairs


def neighbours(scene, reference, frames):
    for group in frames:
        if group is reference or abs(group[0]['cue'] - reference[0]['cue']) != 1:
            continue
        a, b = sorted((group[0], reference[0]), key=lambda r: r['cue'])
        if (not quality(b).get('transition_verified') or quality(a).get('view_shot') is None
                or quality(a)['view_shot'] != quality(b).get('view_shot')):
            continue
        def compatible(x, y):
            return scene.guard.allows(x, [y]) and scene.guard.allows(y, [x])
        yield from align(reference, group, scene.settings, scene.score, compatible) or ()


def distinctive(scene, reference, other):
    """Both cross-frame and simultaneous rivals must lose to a returning subject."""
    if len(other) < 2:
        return
    from .foreground_cohort import clear
    for b in other:
        if not clear(b, scene):
            continue
        values = [(scene.score(a, b), a) for a in reference]
        value, a = max(values, key=lambda pair: pair[0])
        if value < scene.floor + 2 * scene.margin:
            continue
        rival = max(scene.rival(a, b), scene.rival(b, a), scene.rival(a, a), scene.rival(b, b))
        if (value - rival < scene.margin or not scene.guard.allows(a, [b])
                or not scene.guard.allows(b, [a]) or len(independent([a, b], scene.settings)) != 2):
            continue
        yield a, b, dict(score=value, rival=rival)
