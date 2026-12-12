"""Compare competing measurements of the same COCO17 limb in source pixels."""

from dataclasses import dataclass
from math import dist

import numpy as np

from .limb_ownership import OPPOSITE, rival_chain
from .mask_cleanup import inside
from .pose_anchor_rules import GROUPS
from .prompt_recovery import eligible

LIMBS = ('left_leg', 'right_leg', 'left_arm', 'right_arm')
REFERENCE_FRACTION = .08


@dataclass(frozen=True)
class View:
    prediction: tuple
    index: int = 0
    adjacent: tuple = ()

    @property
    def points(self):
        return self.prediction[0][self.index]

    @property
    def scores(self):
        return self.prediction[1][self.index]

    def copy_into(self, destination, joints):
        """Coordinates, confidence, flip checks and secondary peaks travel together."""
        xy, scores, meta = destination
        source, confidence, evidence = self.prediction
        xy[joints] = source[self.index, joints]
        scores[joints] = confidence[self.index, joints]
        for key in meta:
            meta[key][joints] = evidence[key][self.index, joints]

    def supported(self, box, settings, mask, rivals):
        xy, scores, meta = self.prediction
        row = slice(self.index, self.index + 1)
        valid, _ = eligible(xy[row], scores[row], {k: v[row] for k, v in meta.items()}, [box], settings)
        if mask is not None:
            valid[0] &= inside(mask, self.points)
        for rival in rivals:
            valid[0] &= ~inside(rival.mask, self.points)
        return valid[0]


def _connected(points, mask, rivals, minimum):
    # Sample the interiors of both bones, including the join to the selected torso.
    if mask is None and not rivals:
        return True
    samples = np.linspace(points[:-1], points[1:], 7)[1:-1].reshape(-1, 2)
    if mask is not None and (inside(mask, samples).reshape(-1, len(points) - 1).mean(axis=0) < minimum).any():
        return False
    return not any(inside(rival.mask, samples).any() for rival in rivals)


def _outside(point, box):
    x, y = point
    return not (box[0] <= x < box[2] and box[1] <= y < box[3])


def _confirmed(view, joint, reference, diagonal):
    if joint in view.adjacent:
        return True
    return (reference is not None and min(reference[joint]) >= 0
            and dist(view.points[joint], reference[joint]) < REFERENCE_FRACTION * diagonal)


def select(views, selected, box, mask, settings, *, rivals=(), reference=None, detector_box=None):
    """Map each disputed limb to its source view and joints. View 0 is the preceding pass."""
    fraction = settings.get('limb_drift_fraction', 0)
    if not fraction or selected == 0:
        return {}
    first, winner = views[0], views[selected]
    diagonal = dist(box[:2], box[2:])
    limit = fraction * diagonal
    movement = np.linalg.norm(winner.points - first.points, axis=1)
    # A moving wrist or ankle alone must never replace a stable elbow or knee.
    if not any(movement[GROUPS[limb][1]] > limit for limb in LIMBS):
        return {}

    valid = {key: view.supported(box, settings, mask, rivals) for key, view in views.items()}
    tolerance = max(settings['limb_peer_min_pixels'], settings['limb_peer_distance_fraction'] * diagonal)
    ratio = settings['max_limb_length_ratio']
    overrides = {}
    for limb in LIMBS:
        root, middle, tip = GROUPS[limb]
        # If both crops miss the wrist/ankle, only compare the visible segment.
        # A newly recovered endpoint must remain with its own elbow/knee.
        joints = [middle, tip]
        if max(first.scores[tip], winner.scores[tip]) <= settings['min_keypoint_score']:
            joints = [middle]
        indices = [root, *joints]
        moved = [k for k in joints if movement[k] > limit]
        if middle not in moved or not valid[selected][root] or movement[root] > tolerance:
            continue
        if not valid[0][indices].all():
            continue
        # A wider masked crop can reveal an endpoint outside the original view.
        if detector_box is not None and any(
            valid[selected][k] and _outside(winner.points[k], detector_box) for k in moved
        ):
            continue
        # Masked passes have the other people's first-pass skeletons. A
        # contested old limb cannot overrule the new crop, even without fusion.
        if len(first.prediction[0]) > 1 and any(
            rival_chain(first.prediction, first.index, k, first.points[k], tolerance) <= tolerance
            for k in joints
        ):
            continue
        # Compare lengths in the same frame. A bent or foreshortened limb
        # need not have equal segments and can point in any direction.
        anchor = winner.points[root]
        before = np.linalg.norm(np.diff(first.points[indices], axis=0), axis=1)
        if min(before) <= tolerance or max(before) > ratio * min(before):
            continue

        ranks = {}
        for key, view in views.items():
            if not valid[key][indices].all() or dist(view.points[root], anchor) > tolerance:
                continue
            # A roll can resolve swapped sides. Restoring a measurement that
            # now belongs to the opposite limb would duplicate that limb.
            if key != selected and all(
                valid[selected][OPPOSITE[k]] and dist(view.points[k], winner.points[OPPOSITE[k]]) <= tolerance
                for k in moved
            ):
                continue
            # A third orientation cannot introduce a new jump at a stable joint.
            if any(k not in moved and dist(view.points[k], first.points[k]) > limit for k in joints):
                continue
            chain = view.points[indices]
            chain[0] = anchor
            if not _connected(chain, mask, rivals, settings['min_limb_path_coverage']):
                continue
            lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1)
            stable = (max(lengths) <= ratio * min(lengths) and min(lengths) > tolerance
                      and (lengths <= ratio * before).all() and (before <= ratio * lengths).all())
            confirmed = sum(_confirmed(view, k, reference, diagonal) for k in moved)
            # Only displaced joints vote. Deduct travel beyond the drift threshold
            # in box-diagonal units so the same motion costs the same at any zoom.
            score = min(view.scores[k] - max(0., dist(first.points[k], view.points[k]) - limit) / diagonal
                        for k in moved)
            ranks[key] = (confirmed, stable, score)
        if 0 not in ranks or not ranks[0][1]:
            continue
        best = max(ranks, key=ranks.get)
        if best != selected:
            overrides[limb] = best, joints
    return overrides
