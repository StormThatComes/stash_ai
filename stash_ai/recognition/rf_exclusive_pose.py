"""Jointly resolve two poses without assigning a shared pixel to either person."""
from itertools import product

import numpy as np
from PIL import Image

from . import rf_pose_conflicts as conflicts
from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget


def _options(state, index, proposals, baseline):
    s = state.settings
    target = proposals[index]
    from .rf_instances import exclusive_mask
    others = [p for k, p in proposals.items() if k != index]
    own = exclusive_mask(target, others)
    if np.count_nonzero(own) < max(.5, s['rf_min_coverage']) * target.area():
        return []
    with state.image.convert('RGB') as view:
        with Image.fromarray(~own) as padding:
            view.paste('white', mask=padding)
        trial, = state.workflow.refined.pose.predict_many([(view, [list(target.extent())])])
    faces = faces_for(state.image)
    options = []
    for source, row in (('exclusive', trial), ('initial', baseline)):
        xy, scores, meta = row
        valid = eligible(*row, [state.bounds[index]], s)[0][0]
        supported = valid & inside(own, xy[0])
        if (supported.sum() < s['rf_min_joints'] or not supported[:5].any()
                or not supported[5:7].all() or not supported[11:13].any()):
            continue
        vote = conflicts.face_vote(faces, xy[0], supported, target, others)
        if vote < 0:
            continue
        # A first-pass pose can remain the anchor only if all of its
        # measured points were already exclusive. Never trim a copy to win.
        if source == 'initial' and (valid & ~supported).any():
            continue
        cleaned = scores.copy()
        cleaned[0, ~supported] = 0
        options.append(((xy, cleaned, meta), supported, vote, source))
    return options


def _best_pair(options, tolerance):
    best, result, tested = None, None, 0
    for left, right in product(*options):
        (a, va, fa, sa), (b, vb, fb, sb) = left, right
        if sa == sb == 'initial':
            continue
        tested += 1
        distance = np.linalg.norm(a[0][0] - b[0][0], axis=1)
        if conflicts.groups(va & vb & (distance <= tolerance)).any():
            continue
        # Check heads even when the two candidates see different COCO landmarks.
        heads = [np.median(row[0][0, :5][ok[:5]], axis=0) for row, ok in ((a, va), (b, vb))]
        if np.linalg.norm(heads[0] - heads[1]) <= tolerance:
            continue
        rank = (fa+fb, min(va.sum(), vb.sum()), va.sum()+vb.sum(),
                int(sa == 'initial') + int(sb == 'initial'))
        if best is None or rank > best:
            best, result = rank, (left, right)
    return result, tested


def resolve(state, raw, prediction):
    s = state.settings
    if state.roi or state.local_rois or state.seg_angle or not conflicts.enabled(s):
        return False
    from .rf_instances import shared
    if len(state.matches) < 2 and len(getattr(state, 'contested', {})) != 2:
        return False
    valid = eligible(*prediction, state.bounds, s)[0]
    policy = getattr(state, 'dedup_settings', {})
    minimum = policy.get('partial_min_shared_points', 3)
    handled = set()
    for pair, proposals in conflicts.candidate_pairs(state):
        if handled.intersection(pair):
            continue
        i, j = pair
        a, b = proposals[i], proposals[j]
        tolerance = conflicts.radius(state.bounds, i, j, s)
        events = conflicts.evidence(prediction[0], valid, pair, proposals, tolerance, minimum)
        if not events:
            continue
        for k, event in zip(pair, events):
            state.trace[k]['pose_ownership'] = event
        reason = None
        if (a.query == b.query or min(a.score, b.score) < s['min_mask_score']
                or max(a.score, b.score) < max((1 + s['min_mask_score']) / 2, s.get('min_recovery_mask_score') or 0)):
            reason = 'weak_pair'
        elif shared(a, b) > 1 - max(.5, s['rf_min_coverage']):
            reason = 'shared_foreground'
        elif not budget(state.image, s).admit('rf_exclusive_pair', 2):
            reason = 'shared_retry_budget'
        else:
            options = [_options(state, k, proposals, raw[k]) for k in pair]
            chosen, tested = _best_pair(options, tolerance)
            for event in events:
                event['pairs_tested'] = tested
            if chosen is None:
                reason = 'no_distinct_pair'
        if reason:
            for event in events:
                event['result'] = reason
            continue
        # Both views must pass before changing either pose or reservation.
        for k, (row, _, face, source), event in zip(pair, chosen, events):
            raw[k] = row
            state.matches[k] = proposals[k]
            # Reranking can release an unrelated bystander's query. Its pixels
            # were still excluded from this measurement and must stay excluded.
            if not hasattr(state, 'exclusive_peers'):
                state.exclusive_peers = {}
            state.exclusive_peers[k] = tuple(p for m, p in proposals.items() if m != k)
            event.update(result='separated', source=source, face_anchor=bool(face))
            state.trace[k].update(contact_split='exclusive_pose', query=int(proposals[k].query),
                                  margin=state.margins[k])
        handled.update(pair)
        pipeline_count('rf_exclusive_pairs')
    return bool(handled)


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
