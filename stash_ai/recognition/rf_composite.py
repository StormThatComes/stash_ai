"""Resolve a redundant RF mask spanning two independently proposed people."""
import numpy as np

from . import rf_instances as rf
from .pose_refinement_config import additional_instance
from .profiling import pipeline_count


def resolve(frame, pool, matches, margins, faces, evidence):
    """Retry just the assignment, keeping the complete pool for validation."""
    original = matches, margins
    boxes, settings = frame.bounds, frame.settings
    if (len(matches) != len(boxes) - 2 or len(pool) != len(boxes) + 1
            or not additional_instance(settings) or len(rf.separate(matches)) != len(matches)):
        return original
    used = {p.query for p in matches.values()}
    free = sorted((p for p in pool if p.query not in used), key=lambda p: -p.score)
    if len(free) != 3 or len({p.query for p in free}) != 3:
        return original
    first, second, mixed = free
    if second.score <= mixed.score or second.score < settings['min_mask_score']:
        return original
    # The two better masks must be distinct by the ordinary RF rule. The
    # weaker alternative must duplicate one in both directions AND trespass
    # on the other. A second plausible outline by itself is not a composite.
    limit = rf.MAX_SHARED
    if rf.shared(first, second) > limit:
        return original
    coverage = []
    for person in (first, second):
        common = np.count_nonzero(mixed.mask & person.mask)
        if common <= limit * min(mixed.area(), person.area()):
            return original
        coverage.append(common / max(1, mixed.area(), person.area()))
    if max(coverage) < 1 - limit:
        return original
    rerun, advantage = rf.match(boxes, [p for p in pool if p is not mixed],
                                settings, faces, evidence)
    if (len(rf.separate(rerun)) != len(boxes)
            or any(rerun.get(i) is not p for i, p in matches.items())):
        return original
    for i in rerun.keys() - matches.keys():
        frame.trace[i]['composite_query'] = int(mixed.query)
    pipeline_count('rf_composite_assignment')
    return rerun, advantage
