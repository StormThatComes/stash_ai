"""One view at a time for empty poses after the instance-count bypass."""
import numpy as np
from PIL import Image

from . import rf_instances
from .mask_cleanup import inside
from .pose_refinement import CORE, overlaps
from .profiling import pipeline_count
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget


def remeasure(workflow, image, boxes, original):
    from .rf_workflow import extract

    s = workflow.settings
    if len(boxes) < 2:
        return original, {}
    valid = eligible(*original, boxes, s)[0]
    empty = [i for i, box in enumerate(boxes) if not valid[i, CORE].any()
             and any(j != i and overlaps(box, b, s['overlap_threshold']) for j, b in enumerate(boxes))]
    allowance = budget(image, s)
    if not empty or allowance.remaining < 2 or not allowance.admit('rf_overflow_seg'):
        return original, {}

    # Never increase the proposal cap or let an overflow proposal bypass dedup.
    pool = extract(workflow, image, None)
    matched, _ = rf_instances.match(boxes, pool, s, faces_for(image))
    distinct = rf_instances.separate(matched)
    floor = max((1 + s['min_mask_score']) / 2, s.get('min_recovery_mask_score') or 0)
    strong = {i: p for i, p in distinct.items() if p.score >= floor}
    result, trace = original, {}
    for i in empty:
        if i not in strong or not any(j != i and overlaps(boxes[i], boxes[j], s['overlap_threshold'])
                                     for j in strong):
            continue
        target = strong[i]
        own = target.mask.copy()
        for j, other in matched.items():
            if j != i:
                own[other.mask] = False
        if np.count_nonzero(own) < s['rf_min_coverage'] * target.area():
            continue
        if any(inside(own, original[0][j, list(CORE)][valid[j, CORE]]).any()
               for j in range(len(boxes)) if j != i):
            continue
        if not allowance.admit('rf_overflow_pose'):
            break
        trace[i] = 'unsupported'
        with image.convert('RGB') as view:
            with Image.fromarray(~own) as background:
                view.paste('white', mask=background)
            trial, = workflow.refined.pose.predict_many([(view, [list(target.extent())])])

        supported = eligible(*trial, [boxes[i]], s)[0][0]
        hits = inside(own, trial[0][0])
        reliable = set(np.flatnonzero(supported & hits))
        if (len(reliable) < s['rf_min_joints'] or not reliable.intersection((5, 6))
                or not reliable.intersection((11, 12)) or not reliable.intersection(range(5))
                or (supported & ~hits)[list(CORE)].any()):
            continue
        if result is original:
            result = original[0].copy(), original[1].copy(), {k: v.copy() for k, v in original[2].items()}
        result[0][i], result[1][i] = trial[0][0], trial[1][0]
        # An occluded extremity on padding or on the rival cannot seed another mask.
        result[1][i, ~hits] = 0
        for k, values in result[2].items():
            values[i] = trial[2][k][0]
        trace[i] = 'recovered'
        excluded = sorted(int(p.query) for j, p in matched.items() if j != i and np.any(p.mask & target.mask))
        if excluded:
            image._rf_exclusions[i] = (int(target.query), excluded)
        pipeline_count('rf_overflow_recovered')
    return result, trace


def exclusive_mask(source, query, peers):
    """Use the pose view's exact peer exclusion during validation and backfill."""
    selected = source.predict_instance(query)
    if selected is None:
        return None
    mask, score = selected
    mask = mask.copy()
    for peer in peers:
        other = source.predict_instance(peer)
        if other is None or peer == query:
            return None
        mask[other[0]] = False
    return mask, score


class Exclusive:
    """Never substitute a rival proposal for a remeasured pose."""
    def __init__(self, source, query, peers):
        self.source, self.size = source, source.size
        self.query, self.peers = query, peers

    def iter_instances(self):
        variant = exclusive_mask(self.source, self.query, self.peers)
        if variant is not None:
            yield self.query, variant


class Handoff:
    """One-use CPU encoding within one overflow window, never a capped proposal list."""
    def __init__(self, limit):
        self.limit = limit
        self.entry = None

    @staticmethod
    def _key(image, source):
        from hashlib import sha256
        # The diagnostic image may be edited between calls. Do not rely on
        # the persistent image digest or size alone.
        return (image.mode, image.size, sha256(image.tobytes()).digest(), source.threshold,
                source.precision, source.resolution, source.settings.get('rf_soft_masks'))

    def put(self, image, source):
        from weakref import ref
        size = (source.scores.nbytes + sum(bits.nbytes for bits in source.masks)
                + sum(p.nbytes for p in source.probabilities.values()))
        if size <= self.limit:
            self.entry = (ref(source), self._key(image, source), source.instance_ids,
                          source.scores, source.masks, source.probabilities.copy())

    def take(self, image, source):
        entry, self.entry = self.entry, None
        if entry is None or entry[0]() is not source or entry[1] != self._key(image, source):
            return False
        source.instance_ids, source.scores, source.masks, probabilities = entry[2:]
        source.probabilities.update(probabilities)
        pipeline_count('rf_overflow_reused')
        return True
