"""Recheck a hand lying over another person's leg in one pose-aligned local crop."""
from copy import copy

import numpy as np

from . import rf_contact_roi, rf_instances as rf
from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget


def _contact(state, points, scores, valid, tests):
    for i, trace in enumerate(state.trace):
        if trace.get('disputed_torso') not in ([5], [6]) or trace.get('angle') not in (90, 270):
            continue
        shoulder, = trace['disputed_torso']
        elbow, wrist, j = shoulder + 2, shoulder + 4, 1 - i
        # A low-confidence wrist can trigger a check but is never promoted.
        if (not valid[i, elbow] or not 0 < scores[i, wrist] <= 1
                or any(not passed[i, wrist] for k, passed in tests.items() if k != 'score')
                or inside(state.matches[i].mask, points[i, [elbow, wrist]]).tolist() != [True, False]
                or inside(state.matches[j].mask, points[i, [elbow, wrist]]).tolist() != [False, True]):
            continue
        forearm = np.linalg.norm(points[i, elbow] - points[i, wrist])
        for ankle in (15, 16):
            if not valid[j, ankle] or not valid[j, ankle - 2]:
                continue
            shin = np.linalg.norm(points[j, ankle] - points[j, ankle - 2])
            if (np.linalg.norm(points[i, wrist] - points[j, ankle]) <= (forearm + shin) / 2
                    and inside(state.matches[j].mask, points[j, [ankle - 2, ankle]]).all()):
                yield i, wrist, ankle


def retry(state, owner, boxes, prediction, apply):
    from .pose_refinement_config import additional_instance
    s = state.settings
    if (len(boxes) != 2 or len(state.bounds) != 2 or list(state.indices) != [0, 1]
            or state.seg_angle or state.roi or state.local_rois or hasattr(state, 'retry_budget')
            or len(state.pool) != 2 or set(state.matches) != {0, 1}
            or not additional_instance(s) or s.get('rf_rotation') not in ('adaptive', 'targeted')
            or owner.requires_second_pass or s.get('rf_sam_fallback')):
        return
    xy, scores, meta = prediction
    valid, tests = eligible(*prediction, boxes, s)
    contacts = list(_contact(state, xy, scores, valid, tests))
    if len(contacts) != 1:
        return
    i, wrist, ankle = contacts[0]
    j = 1 - i
    angle = state.trace[i]['angle']
    roi = rf.roi_for(boxes, state.size, s['rf_roi_padding'])
    if roi == [0, 0, *state.size] or not budget(state.image, s).admit('rf_wrist_crop'):
        return
    pool = rf_contact_roi.extract_view(state.workflow, state.image, roi, angle)
    matches, margins = rf.match(boxes, pool, s, faces_for(state.image))
    if len(rf.separate(matches)) != 2:
        return
    # Keep every usable joint on its side except for the one disputed ankle.
    # Require both proposals to improve and overlap their own original outline.
    for k, new in matches.items():
        old = state.matches[k]
        retained = np.count_nonzero(new.mask & old.mask) / max(1, old.area(), new.area())
        if not new.score > old.score or retained < 1 - rf.MAX_SHARED:
            return
        owned = inside(new.mask, xy[k]) & ~inside(matches[1-k].mask, xy[k])
        if np.flatnonzero(valid[k] & ~owned).tolist() != ([ankle] if k == j else []):
            return
    ends = np.stack((xy[i, wrist], xy[j, ankle]))
    if not inside(matches[i].mask, ends).all() or inside(matches[j].mask, ends).any():
        return

    # A disjoint change at the other end of the leg does not explain the wrist.
    import cv2
    moved = matches[i].mask & state.matches[j].mask & ~matches[j].mask
    _, components = cv2.connectedComponents(moved.astype(np.uint8))
    x, y = np.floor(ends).astype(int).T
    if not components[y[0], x[0]] or components[y[0], x[0]] != components[y[1], x[1]]:
        return

    # Try normal prompt, ownership and quality checks together, without
    # modifying the full-frame pool or mixing its IDs with the crop's IDs.
    trial = copy(state)
    trial.trace = [dict(t, query=int(matches[k].query), margin=float(margins[k]),
                        wrist_crop_angle=int(angle)) for k, t in enumerate(state.trace)]
    trial.trace[j]['withheld_ankle'] = ankle
    trial.matches, trial.margins, trial.pool, trial.seg_angle = matches, margins, pool, angle
    changed = scores.copy()
    changed[j, ankle] = 0
    state.image._rf_state = trial
    try:
        row = apply(trial, owner, state.image, boxes, (xy, changed, meta))
    finally:
        state.image._rf_state = state
    if len(row[3]) != 2 or not all(
            r.get('mask_valid') and r.get('separated') and r.get('overlap_mask')
            and r.get('mask_instance') == matches[k].query and not r.get('rf_roi')
            and not r.get('foreign_prompt_hits') for k, r in enumerate(row[3])):
        return
    for r in row[3]:
        r['rf_contact_roi'] = roi
    pipeline_count('rf_wrist_crop_matched')
    return row
