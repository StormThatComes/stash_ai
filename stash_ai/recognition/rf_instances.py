"""One-to-one detector/instance matching and temporary contact mattes."""

from dataclasses import dataclass

import numpy as np

from .profiling import pipeline_stage

MAX_SHARED = .15


@dataclass
class Proposal:
    query: int
    mask: np.ndarray
    score: float
    probability: np.ndarray | None = None

    def extent(self):
        import cv2
        if not self.mask.flags.writeable and getattr(self, '_source', None) is self.mask:
            return self._extent
        plane = self.mask.view(np.uint8) if self.mask.dtype == np.bool_ else (self.mask != 0).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(plane)
        result = (x, y, x+w, y+h)
        if not self.mask.flags.writeable:
            self._source, self._extent = self.mask, result
        return result

    def area(self):
        if self.mask.flags.writeable:
            return int(np.count_nonzero(self.mask))
        if getattr(self, '_area_source', None) is not self.mask:
            self._area_source, self._area = self.mask, int(np.count_nonzero(self.mask))
        return self._area


def proposals(source, size, roi, limit):
    """Expand local predictions into source coordinates, without retaining any GPU features."""

    def restore(plane):
        if roi is None:
            return plane
        l, t, r, b = roi
        full = np.zeros(size[::-1], plane.dtype)
        full[t:b, l:r] = plane
        return full

    result = []
    for query, (mask, score) in source.iter_instances():
        if mask.any():
            probability = source.probabilities.get(query)
            result.append(
                Proposal(
                    query,
                    restore(mask),
                    float(score),
                    restore(probability) if probability is not None else None,
                )
            )
            if len(result) >= limit:
                break
    for item in result:
        item.mask.flags.writeable = False
    return result


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    area = max(0, min(a[2], b[2]) - x) * max(0, min(a[3], b[3]) - y)
    return area / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area)


def assignment(scores, margin):
    """Measure the cost of forbidding each chosen edge, with private no-match columns."""
    from scipy.optimize import linear_sum_assignment

    table = np.pad(scores, ((0, 0), (0, len(scores))))
    rows, cols = linear_sum_assignment(table, maximize=True)
    total = table[rows, cols].sum()
    for i, j in zip(rows, cols):
        if table[i, j] <= 0:
            continue
        alt = table.copy()
        alt[i, j] = -1
        advantage = float(total - alt[linear_sum_assignment(alt, maximize=True)].sum())
        if advantage > max(margin, 1.0e-8):
            yield int(i), int(j), advantage


@pipeline_stage('rf_box_assignment')
def match(bounds, pool, settings, faces=(), evidence=None):
    from .mask_cleanup import inside

    counts = np.zeros(pool[0].mask.shape, dtype=np.uint16) if pool else None
    for l, t, r, b in bounds:
        if counts is not None:
            counts[t:b, l:r] += 1
    scores = np.zeros((len(bounds), len(pool)))
    for j, candidate in enumerate(pool):
        extent = candidate.extent()
        mask = candidate.mask
        pixels = candidate.area()
        if pixels < settings['min_island_pixels']:
            continue
        for i, box in enumerate(bounds):
            l, t, r, b = box
            part = mask[t:b, l:r]
            coverage = part.sum() / pixels
            overlap = iou(box, extent)
            if coverage < settings['rf_min_coverage'] or overlap < 1 / settings['max_box_area_ratio']:
                continue
            exclusive = np.count_nonzero(part & (counts[t:b, l:r] == 1)) / pixels
            face_support = 0
            for face in faces:
                x, y, w, h = face.box
                x, y = int(x + w / 2), int(y + h / 2)
                if l <= x < r and t <= y < b and counts[y, x] == 1 and mask[y, x]:
                    face_support = 1
            support = 0.0
            if evidence and i in evidence:
                xy = evidence[i]
                valid = (xy >= 0).all(axis=1)
                if valid.sum() >= 3:
                    support = 2 * inside(mask, xy[valid]).mean() - 1
            scores[i, j] = (
                0.45 * overlap + 0.3 * coverage + 0.15 * exclusive + 0.1 * face_support + 0.25 * support
            )
    matches, margins = {}, {}
    for i, j, margin in assignment(scores, settings['rf_match_margin']):
        matches[i] = pool[j]
        margins[i] = margin
    return matches, margins


def torso_trial(box, pool, settings, record, positive, negative):
    """Diagnostic only. Require named, separated landmarks and a genuine ambiguity."""
    from .mask_cleanup import inside
    indices = sorted(set(record.get('support_indices', ())))
    if (len(indices) != 2 or indices[0] not in (5,6) or indices[1] not in (11,12)
            or len(positive) != 2 or record.get('first_pass_pixels') is None):
        return 'unverified'
    points = np.asarray(record['first_pass_pixels'])[indices]
    if (not (np.allclose(points, positive, atol=.5) or np.allclose(points[::-1], positive, atol=.5))
            or np.linalg.norm(points[1]-points[0]) < .1*max(box[2]-box[0], box[3]-box[1])):
        return 'unverified'
    strong = [p for p in pool if p.score >= settings['min_mask_score']]
    if len(strong) < 2 or match([box], strong, settings)[0]:
        return 'no_tie'
    clear = [p for p in strong if inside(p.mask, points).all() and not inside(p.mask, negative).any()]
    return 'unique' if len(clear) == 1 and match([box],clear,settings)[0] else 'ambiguous'


def shared(one, two):
    return np.count_nonzero(one.mask & two.mask) / max(1, min(one.area(), two.area()))


def separate(matches):
    """Only independent raw silhouettes may prevent duplicate suppression."""
    return {i: p for i, p in matches.items() if all(j == i or shared(p, q) <= MAX_SHARED for j, q in matches.items())}


def exclusive_mask(target, others):
    """The pose was measured after discarding every shared pixel."""
    mask = target.mask.copy()
    for peer in others:
        mask[peer.mask] = False
    return mask


def owned_mask(target, others, settings):
    mask = target.mask.copy()
    if settings['rf_soft_masks']:
        delta = settings['rf_pixel_margin'] * 255
        for peer in others:
            # The bounded soft-plane pool can run out before the binary
            # proposals do. Neither direction has evidence of a winning margin.
            if target.probability is None or peer.probability is None:
                mask[peer.mask] = False
                continue
            shared_pixels = mask & peer.mask
            mask[shared_pixels] &= (
                target.probability[shared_pixels].astype(np.int16) - peer.probability[shared_pixels] > delta
            )
    return mask


def condition(rgb, target, others, settings):
    """Never use a rival rectangle to erase a person. Keep uncertain contact at background gain."""
    import cv2

    # A byte lookup table gives the same float32 ties-to-even rounding as
    # scaling every channel, without two full RGB float32 intermediates.
    values = np.arange(256, dtype=np.float32)

    def attenuate(gain):
        table = np.rint(values * np.float32(gain)).astype(np.uint8)
        return cv2.LUT(rgb, table)

    others = tuple(others)
    own = owned_mask(target, others, settings)
    result = attenuate(settings['rf_background'])
    if others:
        rivals = np.zeros(own.shape, dtype=bool)
        for peer in others:
            rivals |= peer.mask
        rivals[target.mask] = False
        cv2.copyTo(attenuate(settings['rf_rival']), rivals.view(np.uint8), result)
    cv2.copyTo(rgb, own.view(np.uint8), result)
    return result


def roi_for(bounds, size, fraction):
    l, t = np.min(np.asarray(bounds)[:, :2], axis=0)
    r, b = np.max(np.asarray(bounds)[:, 2:], axis=0)
    dx, dy = round((r - l) * fraction), round((b - t) * fraction)
    return [int(x) for x in (max(0, l - dx), max(0, t - dy), min(size[0], r + dx), min(size[1], b + dy))]
