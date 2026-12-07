"""Resolve a copied distal limb on surviving poses before selecting mask prompts."""
from collections import defaultdict

import numpy as np

from .pose_collision_recovery import CHAINS, CORE, overlapping_pairs, reliable


def _supported_torso(points, valid, tolerance):
    head = points[:5][valid[:5]]
    shoulders = points[5:7][valid[5:7]]
    hips = points[11:13][valid[11:13]]
    return (len(head) >= 2 and np.ptp(head, axis=0).max() > tolerance
            and len(shoulders) > 0 and len(hips) > 0
            and np.linalg.norm(shoulders.mean(axis=0) - hips.mean(axis=0)) > tolerance)


def _disputed_hip(person, owner, copied, points, scores, valid, tolerance):
    core = CORE[valid[person, CORE]]
    if len(core) != 1 or core[0] not in (11, 12):
        return None
    hip = int(core[0])
    # A reliable same-side knee can corroborate an otherwise isolated hip.
    if valid[person, hip + 2] or not valid[owner, hip]:
        return None
    if (scores[person, hip] < min(scores[owner, hip], scores[person, copied].min())
            and np.linalg.norm(points[person, hip] - points[owner, hip]) <= tolerance):
        return hip
    return None


def copied_fragments(bounds, prediction, settings):
    """Compare unmodified measurements. Person indices refer to the kept poses."""
    if (len(bounds) < 2 or not settings.get('partial_pose_recovery')
            or settings['partial_min_shared_points'] != 3):
        return []
    boxes = np.asarray(bounds, dtype=float)
    points, scores, _ = prediction
    valid = reliable(prediction, boxes, settings)
    if not any((~valid[:, root] & valid[:, middle] & valid[:, tip]).any()
               for root, middle, tip in CHAINS):
        return []
    claims = defaultdict(list)
    for a, b, tolerance in overlapping_pairs(boxes, settings):
        near = valid[a] & valid[b] & (np.linalg.norm(points[a] - points[b], axis=1) <= tolerance)
        for chain in CHAINS:
            root, middle, tip = chain
            if not (near[middle] and near[tip]) or valid[a, root] == valid[b, root]:
                continue
            owner, person = (a, b) if valid[a, root] else (b, a)
            # Collapsed joints can look like a shared segment at a single pixel.
            if (np.linalg.norm(points[person, middle] - points[person, tip]) > tolerance
                    and np.linalg.norm(points[owner, middle] - points[owner, tip]) > tolerance
                    and np.linalg.norm(points[owner, root] - points[owner, middle]) > tolerance):
                claims[person].append((owner, chain, tolerance))

    fragments = []
    for person, matches in sorted(claims.items()):
        owner, _, tolerance = matches[0]
        if any(peer != owner for peer, _, _ in matches):
            continue
        if (_supported_torso(points[person], valid[person], tolerance)
                or not _supported_torso(points[owner], valid[owner], tolerance)):
            continue
        chains = [list(chain) for _, chain, _ in matches]
        joints = [joint for _, middle, tip in chains for joint in (middle, tip)]
        hip = _disputed_hip(person, owner, joints, points, scores, valid, tolerance)
        if hip is not None:
            joints.append(hip)
        fragments.append(dict(person_index=person, owner_index=owner, chains=chains,
                              indices=joints, disputed_hip=hip, tolerance_pixels=float(tolerance),
                              owner_core_indices=CORE[valid[owner, CORE]].tolist(),
                              source_points=points[person, joints].tolist(),
                              owner_points=points[owner, joints].tolist(),
                              source_scores=scores[person, joints].tolist(),
                              owner_scores=scores[owner, joints].tolist()))
    return fragments


def withhold_copied_points(prediction, fragments, bounds, settings):
    """Exclude the copied locations, allowing a later pass to measure a distinct joint."""
    points, scores, probabilities = prediction[:3]
    valid = reliable(prediction[:3], bounds, settings)
    for fragment in fragments:
        person, owner = fragment['person_index'], fragment['owner_index']
        indices = np.asarray(fragment['indices'])
        measured = points[person, indices]
        tolerance = fragment['tolerance_pixels']
        peer_near = (valid[owner]
                     & (np.linalg.norm(points[person] - points[owner], axis=1) <= tolerance))
        copied = ((scores[person, indices] <= 0)
                  | (np.linalg.norm(measured - fragment['source_points'], axis=1) <= tolerance)
                  | (np.linalg.norm(measured - fragment['owner_points'], axis=1) <= tolerance)
                  | peer_near[indices])
        # A remeasured, rooted arm can legitimately touch the other person's hand.
        independent = valid[person] & ~peer_near
        supported = set()
        for root, middle, tip in fragment['chains']:
            if (independent[root] and valid[person, middle] and valid[person, tip]
                    and (independent[middle] or independent[tip])):
                supported.update((middle, tip))
        hip = fragment['disputed_hip']
        if hip is not None and valid[person, hip]:
            witnesses = [k for k in CORE if k != hip] + [hip + 2]
            if independent[witnesses].any():
                supported.add(hip)
        if supported:
            copied &= ~np.isin(indices, list(supported))
        fragment['withheld_indices'] = indices[copied].tolist()
    for fragment in fragments:
        person, joints = fragment['person_index'], fragment['withheld_indices']
        points[person, joints] = -1
        scores[person, joints] = 0
        for values in probabilities.values():
            values[person, joints] = 0


def describe(fragment):
    from .pose_anchor_rules import POINTS
    names = ', '.join(POINTS[k] for chain in fragment['chains'] for k in chain[1:])
    note = f"P{fragment['person_index']} copied {names} from P{fragment['owner_index']}"
    if fragment['disputed_hip'] is not None:
        note += f" | disputed {POINTS[fragment['disputed_hip']]}"
    return note
