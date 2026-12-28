"""Shared skeletons in one VTT frame. All indices here refer to detector slots."""
from itertools import combinations

import numpy as np

from .mask_cleanup import inside
from .pose_collision_recovery import CHAINS, CORE, TORSO


def enabled(settings):
    return (settings.get('rf_local_retry') and settings.get('rf_soft_masks')
            and settings.get('mode') == 'all')


def radius(bounds, i, j, settings):
    def diagonal(box):
        return np.hypot(box[2] - box[0], box[3] - box[1])
    return max(settings['limb_peer_min_pixels'], settings['limb_peer_distance_fraction']
               * min(diagonal(bounds[i]), diagonal(bounds[j])))


def groups(near, minimum=3):
    """A single touching wrist, ankle or shoulder is never a collision."""
    shared = np.zeros(17, bool)
    for chain in (*CHAINS, TORSO):
        if near[list(chain)].sum() >= minimum:
            shared[list(chain)] = near[list(chain)]
    if near[CORE].sum() >= max(minimum, 3) and near[list(TORSO)].any():
        shared |= near
    return shared


def support(points, valid, own, peer):
    """Classify measured joints only. Absence of a mask is unknown evidence."""
    if own is None or peer is None or own.query == peer.query:
        return {}
    a, b = inside(own.mask, points), inside(peer.mask, points)
    return {name: np.flatnonzero(valid & bits).tolist() for name, bits in (
        ('own', a & ~b), ('peer', b & ~a), ('both', a & b), ('outside', ~a & ~b))}


def face_vote(faces, xy, valid, own, others):
    """A face votes only when its center is exclusive and its box contains the head."""
    if not faces or not valid[:5].any():
        return 0
    x, y = np.median(xy[:5][valid[:5]], axis=0)
    hits = [(l+w/2, t+h/2) for l, t, w, h in (f.box for f in faces)
            if l <= x < l+w and t <= y < t+h]
    if len(hits) != 1:
        return 0
    return int(inside(own.mask, hits)[0]) - int(any(inside(p.mask, hits)[0] for p in others))


def evidence(xy, valid, indices, proposals, tolerance, minimum=3):
    """Compare corresponding joints in original frame coordinates before any edits."""
    a, b = indices
    distances = np.linalg.norm(xy[a] - xy[b], axis=1)
    near = valid[a] & valid[b] & (distances <= tolerance)
    if near.sum() < (2 if minimum == 3 else minimum):
        return None
    memberships = [support(xy[i], valid[i], proposals.get(i), proposals.get(j))
                   for i, j in ((a, b), (b, a))]
    shared = groups(near, minimum)
    # Two endpoints suffice only with independent evidence from both masks.
    if minimum == 3:
        for own, peer in (memberships, memberships[::-1]):
            corroborated = set(own.get('peer', ())).intersection(peer.get('own', ()))
            for _, mid, tip in CHAINS:
                if (near[mid] and near[tip] and {mid, tip} <= corroborated
                        and np.linalg.norm(xy[a, mid] - xy[a, tip]) > tolerance
                        and np.linalg.norm(xy[b, mid] - xy[b, tip]) > tolerance):
                    shared[[mid, tip]] = True
    if not shared.any():
        return None
    joints = np.flatnonzero(shared).tolist()
    return [dict(peer_index=int(j), shared=joints,
                 distances_px=distances[shared].astype(float).round(2).tolist(), **membership)
            for j, membership in zip((b, a), memberships)]


def candidate_pairs(state):
    """Prefer a contested pair, then consider independently matched masks with a copied limb."""
    from .pose_refinement import overlaps
    disputed = getattr(state, 'contested', {})
    matches = state.matches.copy()
    if len(disputed) == 2 and disputed.keys() <= state.active and not disputed.keys() & matches.keys():
        yield tuple(sorted(disputed)), {**matches, **disputed}
    for i, j in combinations(sorted(matches.keys() & state.active), 2):
        if overlaps(state.bounds[i], state.bounds[j], state.settings['overlap_threshold']):
            yield (i, j), state.matches.copy()


def reserve(state, prediction):
    """Leave enough of the shared cue allowance for the next collision retry."""
    from .pose_collision_recovery import collisions
    s = getattr(state, 'dedup_settings', {})
    if not (enabled(state.settings) and s.get('max_contact_attempts')
            and (s.get('box_context_retry') or s.get('partial_pose_recovery'))):
        return 0
    for i, j, shared, own, _, valid, partial in collisions(state.bounds, prediction, s):
        if s['box_context_retry'] or (partial and len(own) >= 2 and valid[j, CORE].sum() >= 2):
            # Postpone rotations of this pair first, so an unrelated box does
            # not lose its only useful orientation to the new reservation.
            state.collision_pair = (i, j)
            unshared = valid[[i, j]][:, CORE]
            independent = np.count_nonzero(unshared, axis=1) - len(set(shared).intersection(CORE))
            witness = state.settings.get('rf_contact_rtmo') and independent.min() >= 2
            return min(2, s['max_contact_attempts']) + int(bool(witness))
    return 0
