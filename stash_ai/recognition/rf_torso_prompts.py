"""Withhold displaced torso prompts before building either person's mask."""
import numpy as np

from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import eligible


def resolve(state, prediction, boxes):
    """Use only distinct reservations from the same segmentation forward."""
    s = state.settings
    if (len(boxes) < 2 or not s.get('rf_local_retry') or not s.get('rf_soft_masks')
            or not s.get('recover_prompt_points') or getattr(state, 'local_rois', None)
            or s.get('rf_rerank_candidates') or s.get('rf_negative_enabled')):
        return prediction
    floor = max((1 + s['min_mask_score']) / 2, s.get('min_recovery_mask_score') or 0)
    proposals = {i: state.matches[k] for i, k in enumerate(state.indices)
                 if k in state.active and k in state.matches}
    if sum(p.score >= floor for p in proposals.values()) < 2:
        return prediction

    from .pose_refinement import CORE
    xy, scores, meta = prediction
    valid = eligible(*prediction, boxes, s)[0]
    own, rivals, supported = {}, {}, {}
    for i, mask in proposals.items():
        own[i] = inside(mask.mask, xy[i])
        rivals[i] = {j: inside(p.mask, xy[i]) for j, p in proposals.items() if j != i}
        foreign = np.logical_or.reduce(list(rivals[i].values()))
        supported[i] = set(np.flatnonzero(valid[i] & own[i] & ~foreign))

    result = scores
    for i, p in proposals.items():
        if p.score < floor:
            continue
        # The occluded skeleton still needs independent evidence on its side.
        keep = supported[i]
        if not (keep.intersection((11, 12)) and (keep.intersection(range(5))
                or {11, 12, 13, 14} <= keep)):
            continue
        conflicts = {j: [k for k in CORE if valid[i, k] and hits[k]]
                     for j, hits in rivals[i].items()}
        claims = [(j, ks) for j, ks in conflicts.items() if ks]
        if len(claims) != 1:
            continue
        j, crossed = claims[0]
        if (proposals[j].score < floor or own[i][crossed].any()
                or not set(crossed) <= {5, 6, 11, 12}
                or {5, 6} <= set(crossed) or {11, 12} <= set(crossed)):
            continue
        # Never settle a reciprocal dispute or erase a head. The other person
        # needs both shoulders, both hips and their own independently located head.
        if (not {5, 6, 11, 12} <= supported[j] or not supported[j].intersection(range(5))
                or any(hits[k] and valid[j, k] for hits in rivals[j].values() for k in CORE)):
            continue
        if result is scores:
            result = scores.copy()
        result[i, crossed] = 0
        state.trace[state.indices[i]]['disputed_torso'] = crossed
        other = state.trace[state.indices[j]]
        other['opposing_prompts_removed'] = other.get('opposing_prompts_removed', 0) + len(crossed)
        pipeline_count('rf_disputed_torso_points', len(crossed))
    return prediction if result is scores else (xy, result, meta)
