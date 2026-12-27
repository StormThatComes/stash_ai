"""Re-estimate copied cores on two mutually exclusive views of one VTT tile."""
import numpy as np
from PIL import Image

from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import eligible
from .refinement_budget import budget


def _measure(state, index, proposals):
    s = state.settings
    target = proposals[index]
    own = target.mask.copy()
    for other in proposals.values():
        if target is not other:
            own[other.mask] = False
    if np.count_nonzero(own) < max(.5, s['rf_min_coverage']) * target.area():
        return None
    with state.image.convert('RGB') as view:
        with Image.fromarray(~own) as padding:
            view.paste('white', mask=padding)
        trial, = state.workflow.refined.pose.predict_many([(view, [list(target.extent())])])
    valid = eligible(*trial, [state.bounds[index]], s)[0][0]
    supported = valid & inside(own, trial[0][0])
    # A head alone, legs alone or a limb on the other silhouette cannot
    # reserve the query. Only independently supported joints leave the view.
    if (supported.sum() < s['rf_min_joints'] or not supported[:5].any()
            or not supported[5:7].all() or not supported[11:13].any()):
        return None
    scores = trial[1].copy()
    scores[0, ~supported] = 0
    return trial[0], scores, trial[2]


def resolve(state, raw, prediction):
    s = state.settings
    proposals = getattr(state, 'contested', {})
    if (len(proposals) != 2 or state.roi or state.local_rois or state.seg_angle
            or not proposals.keys() <= state.active or proposals.keys() & state.matches.keys()
            or not s.get('rf_local_retry') or not s.get('rf_soft_masks') or s['mode'] != 'all'
            or s.get('rf_rerank_candidates') or s.get('rf_negative_enabled')):
        return False
    i, j = sorted(proposals)
    a, b = proposals[i], proposals[j]
    if (a.query == b.query or min(a.score, b.score) < s['min_mask_score']
            or max(a.score, b.score) < max((1 + s['min_mask_score']) / 2, s.get('min_recovery_mask_score') or 0)):
        return False
    # Check this particular pair, not a copied pose elsewhere in a crowd.
    from .pose_refinement import CORE
    valid = eligible(*prediction, state.bounds, s)[0]
    xy = prediction[0]
    close = np.linalg.norm(xy[i] - xy[j], axis=1)
    def tolerance(box):
        return s['limb_peer_distance_fraction'] * np.hypot(box[2]-box[0], box[3]-box[1])
    radius = max(s['limb_peer_min_pixels'], min(tolerance(state.bounds[k]) for k in (i, j)))
    copied = valid[i] & valid[j] & (close < radius)
    if copied[list(CORE)].sum() < 3:
        return False
    from .rf_instances import shared
    if shared(a, b) > 1 - max(.5, s['rf_min_coverage']):
        return False
    if not budget(state.image, s).admit('rf_exclusive_pair', 2):
        return False
    all_masks = {**state.matches, **proposals}
    rows = [_measure(state, k, all_masks) for k in (i, j)]
    if any(row is None for row in rows):
        return False
    # No exemption from deduplication. Never treat these as independent
    # observations, and never reserve just one side of a failed trial.
    for k, row in zip((i, j), rows):
        raw[k] = row
        state.matches[k] = proposals[k]
        state.trace[k].update(contact_split='exclusive_pose', query=int(proposals[k].query),
                              margin=state.margins[k])
    pipeline_count('rf_exclusive_pairs')
    return True


def remeasure_shoulder(state, pose, prediction):
    """Retry a sole measured shoulder off foreground, without moving the hips."""
    s = state.settings
    if (not s.get('rf_local_retry') or not s.get('rf_soft_masks') or s['mode'] != 'all'
            or s.get('rf_rerank_candidates') or s.get('rf_negative_enabled')
            or state.local_rois or not state.matches):
        return prediction
    xy, scores, meta = prediction
    valid = eligible(*prediction, state.bounds, s)[0]
    floor = max((1 + s['min_mask_score']) / 2, s.get('min_recovery_mask_score') or 0)
    result = prediction
    for i, target in state.matches.items():
        if (target.score < floor or i not in state.active or state.trace[i].get('contact_split')
                or valid[i, 5:7].sum() != 1 or not valid[i, 11:13].all()):
            continue
        joint = 5 if valid[i, 5] else 6
        if not valid[i, joint+2] or inside(target.mask, xy[i, [joint]])[0]:
            continue
        peers = state.others(i)
        if any(inside(p.mask, xy[i, [joint]])[0] for p in peers):
            continue
        own = target.mask.copy()
        for other in peers:
            own[other.mask] = False
        keep = valid[i] & inside(own, xy[i])
        if (keep.sum() < s['rf_min_joints'] or not keep[[joint+2, 11, 12]].all()
                or not budget(state.image, s).admit('rf_shoulder_pose')):
            continue
        with state.image.convert('RGB') as view:
            with Image.fromarray(~own) as padding:
                view.paste('white', mask=padding)
            trial, = pose.predict_many([(view, [list(target.extent())])])
        box = state.bounds[i]
        observed = eligible(*trial, [box], s)[0][0] & inside(own, trial[0][0])
        radius = max(s['limb_peer_min_pixels'], s['limb_peer_distance_fraction'] *
                     np.hypot(box[2]-box[0], box[3]-box[1]))
        if (not observed[joint] or not observed[keep].all()
                or (np.linalg.norm(xy[i, keep] - trial[0][0, keep], axis=1) > radius).any()):
            continue
        if result is prediction:
            result = xy.copy(), scores.copy(), {k: v.copy() for k, v in meta.items()}
        result[0][i, joint] = trial[0][0, joint]
        result[1][i, joint] = trial[1][0, joint]
        for k, values in result[2].items():
            values[i, joint] = trial[2][k][0, joint]
        state.trace[i]['remeasured_shoulder'] = joint
        pipeline_count('rf_shoulder_remeasured')
    return result
