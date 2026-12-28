"""Keep a copied limb out of mask prompts and SapiensID after bounded repairs."""
import numpy as np

from . import rf_pose_conflicts as conflicts
from .pose_collision_recovery import CORE, TORSO, overlapping_pairs, reliable


def _rtmo_owner(state, pair, xy, valid, shared, tolerance):
    """Use RTMO as an independent witness, never as synthetic PMPose confidence."""
    from .rf_contact_rtmo import views

    if not state.settings.get('rf_contact_rtmo'):
        return None, 'disabled'
    # Match the two people on *non-contested* head/torso landmarks only.
    anchors = [np.setdiff1d(CORE[valid[i, CORE]], shared) for i in pair]
    if any(len(joints) < 2 or not np.isin(joints, TORSO).any()
           or np.linalg.norm(np.ptp(xy[i, joints], axis=0)) <= 2*tolerance
           for i, joints in zip(pair, anchors)):
        return None, 'insufficient_anchors'
    # Rotations reserve jobs for contact checks. This is one of those checks,
    # and later mask/mesh checks can reuse the same unrotated RGB prediction.
    rgb = views(state, limit=1, reserve=0)
    if not rgb:
        return None, 'shared_retry_budget'
    _, points, confidence, scores = rgb[0]
    if len(points) < 2:
        return None, 'inconclusive'
    measured = (confidence >= .45) & (points >= 0).all(axis=2) & (np.asarray(scores)[:, None] >= .55)
    candidates = []
    for i, joints in zip(pair, anchors):
        distance = np.linalg.norm(points[:, joints] - xy[i, joints], axis=2)
        agrees = (distance <= 2*tolerance) & measured[:, joints]
        matches = np.flatnonzero((agrees.sum(axis=1) >= 2) & agrees[:, np.isin(joints, TORSO)].any(axis=1))
        if len(matches) != 1:
            return None, 'ambiguous_anchors'
        candidates.append(matches[0])
    if candidates[0] == candidates[1]:
        return None, 'same_person'
    agree = []
    for i, match in zip(pair, candidates):
        distances = np.linalg.norm(points[match, shared] - xy[i, shared], axis=1)
        if measured[match, shared].sum() < 2:
            return None, 'insufficient_joints'
        agree.append(int((measured[match, shared] & (distances <= tolerance)).sum()))
    if min(agree) == 0 and max(agree) >= 2:
        return pair[int(np.argmax(agree))], 'confirmed'
    return None, 'inconclusive'


def _decide(state, pair, xy, valid, events, tolerance, *, late):
    shared = events[0]['shared']
    common = set(shared)
    own = [common.intersection(e.get('own', ())) for e in events]
    foreign = [common.intersection(e.get('peer', ())) for e in events]
    if all(len(hits) >= 2 for hits in own) and not any(foreign):
        return {}, 'distinct_masks'
    for side in (0, 1):
        # The same joint must agree on both views of the owner's foreground.
        claimed = own[side] & foreign[1-side]
        if len(claimed) >= 2 and not foreign[side] and not own[1-side]:
            return {pair[1-side]: common}, 'peer_mask'
    owner, status = ((None, 'late_pass') if late else
                     _rtmo_owner(state, pair, xy, valid, shared, tolerance))
    for event in events:
        event['rtmo'] = status
    if owner is not None:
        return {i: common for i in pair if i != owner}, 'rtmo'
    # Without a clear owner, protect a fully independent head and torso
    # against an otherwise unsupported fragment. Never use score as a vote.
    anchors = [np.setdiff1d(CORE[valid[i, CORE]], shared) for i in pair]
    for side in (0, 1):
        core = anchors[side]
        if (len(anchors[1-side]) < 2 and (core < 5).sum() >= 2 and np.isin(core, TORSO).sum() >= 2
                and not foreign[side]):
            return {pair[1-side]: common}, 'independent_core'
    return {i: common - own[k] for k, i in enumerate(pair)}, 'ambiguous'


def _drop(prediction, index, joints):
    prediction[0][index, joints] = -1
    prediction[1][index, joints] = 0
    for value in prediction[2].values():
        value[index, joints] = 0


def guard(state, bounds, prediction, report, *, late=False):
    """Evaluate every surviving pair on one snapshot before changing any joint."""
    policy = state.dedup_settings
    if not (conflicts.enabled(state.settings) and policy.get('partial_pose_recovery') and len(bounds) > 1):
        return
    xy = prediction[0]
    valid = reliable(prediction, bounds, policy)
    records = [state.trace[i] for i in state.indices]
    proposals = {}
    if not state.local_rois and not state.roi and not state.seg_angle:
        matches = {**getattr(state, 'contested', {}), **state.matches}
        proposals = {i: matches[j] for i, j in enumerate(state.indices) if j in matches}
    removed = {}
    # Near-identical boxes are ordinarily excluded. Two independent RF
    # assignments are direct evidence to check these surviving poses as well.
    independent = {i for i, index in enumerate(state.indices) if index in getattr(state, 'independent', ())}
    for a, b, tolerance in overlapping_pairs(np.asarray(bounds, float), policy, independent=independent):
        events = conflicts.evidence(xy, valid, (a, b), proposals, tolerance, policy['partial_min_shared_points'])
        if not events:
            continue
        disputed, reason = _decide(state, (a, b), xy, valid, events, tolerance, late=late)
        for i, j, event in ((a, b, events[0]), (b, a, events[1])):
            event.update(peer_index=int(state.indices[j]), source=reason)
            joints = sorted(disputed.get(i, ()))
            event['result'] = 'withheld' if joints else 'retained'
            previous = records[i].get('pose_ownership', {})
            if late:
                event['late_pass'] = True
                if previous.get('withheld'):
                    # Keep diagnostics for earlier discarded coordinates too.
                    for k, point, radius in zip(previous['withheld'], previous['pixels'], previous['tolerance_px']):
                        removed.setdefault(i, {})[k] = (point, radius)
            if previous.get('result') not in (None, 'retained', 'withheld'):
                event['exclusive_trial'] = previous['result']
            if joints or previous.get('result') != 'withheld':
                records[i]['pose_ownership'] = event
            for joint in joints:
                removed.setdefault(i, {})[joint] = (xy[i, joint].tolist(), float(tolerance))
    for i, entries in removed.items():
        joints = sorted(entries)
        records[i]['pose_ownership'].update(withheld=joints,
            pixels=[entries[k][0] for k in joints], tolerance_px=[entries[k][1] for k in joints])
        _drop(prediction, i, joints)
    for source, trace in zip(state.indices, records):
        attempts = [a for a in report.get('collision_recovery', ()) if source == a['owner']]
        if attempts:
            event = trace.setdefault('pose_ownership', dict(peer_index=attempts[0]['peer'],
                shared=attempts[0]['shared_indices'], result='recovered' if any(
                    a.get('accepted') for a in attempts) else 'retried'))
            event['retry_count'] = len(attempts)
            event['retry_reason'] = attempts[-1]['reason'] or 'accepted'


def finalize(state, prediction, records):
    policy = state.dedup_settings
    if not (conflicts.enabled(state.settings) and policy.get('partial_pose_recovery')):
        return
    finish(prediction, records, policy)
    # A masked second pass can introduce a new copy. Check only the original
    # query space here. Local pair replacements own different detector indices.
    if (len(state.indices) == len(records)
            and any(r.get('status') == 'refined' or r.get('contact_pose_recovered')
                    or r.get('rf_pose', {}).get('head_retry', {}).get('result') == 'measured'
                    for r in records)
            and all(r.get('rf_pose') is state.trace[k] for r, k in zip(records, state.indices))):
        guard(state, [r['bounds'] for r in records], prediction, {}, late=True)
        finish(prediction, records, policy)


def finish(prediction, records, policy):
    """Withhold only the original contested locations if a later pass restores them."""
    if not any((r.get('rf_pose') or {}).get('pose_ownership', {}).get('withheld') for r in records):
        return
    valid = reliable(prediction, [r['bounds'] for r in records], policy)
    for i, record in enumerate(records):
        event = (record.get('rf_pose') or {}).get('pose_ownership', {})
        if not event.get('withheld'):
            continue
        joints = np.asarray(event['withheld'])
        distance = np.linalg.norm(prediction[0][i, joints] - event['pixels'], axis=1)
        stale = (~valid[i, joints]) | (distance <= event['tolerance_px'])
        for j in range(len(records)):
            if j != i:
                near = np.linalg.norm(prediction[0][i, joints] - prediction[0][j, joints], axis=1)
                stale |= valid[j, joints] & (near <= event['tolerance_px'])
        if record.get('mask_valid') and record.get('overlap_mask') and not stale.all():
            from .mask_cleanup import inside
            from .person_geometry import unpack_mask
            l, t, r, b = record['bounds']
            mask = unpack_mask(record['overlap_mask'], r-l, b-t)
            stale |= ~inside(mask, prediction[0][i, joints] - [l, t])
        removed = joints[stale].tolist()
        event['withheld'] = removed
        event['pixels'] = np.asarray(event['pixels'])[stale].tolist()
        event['tolerance_px'] = np.asarray(event['tolerance_px'])[stale].tolist()
        if not removed:
            event['result'] = 'remeasured'
            continue
        _drop(prediction, i, removed)
        record['joint_ownership_withheld'] = sorted(set(record.get('joint_ownership_withheld', ())).union(removed))
        keep = valid[i].copy()
        keep[removed] = False
        # A detached limb or a head alone cannot certify a body embedding.
        if (not keep[5:7].any() or keep[list(TORSO)].sum() < 2
                or not (keep[:5].any() or keep[11:13].any())):
            record['pose_ownership_blocked'] = True
