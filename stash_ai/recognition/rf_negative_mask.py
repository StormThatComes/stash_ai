"""Subtract only independently supported rival pixels from an RF proposal."""
import hashlib

import numpy as np

from .mask_cleanup import inside
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget


def _distinct(points, own, distance):
    return np.linalg.norm(points[:, None] - own[None], axis=2).min(axis=1) > distance


def _head_in_face(head, box):
    if not len(head):
        return False
    x, y = np.median(head, axis=0)
    l, t, w, h = box
    return l <= x < l+w and t <= y < t+h


def _face_seed(faces, heads, i, mask):
    """Require a uniquely identified own head before treating another face as a rival."""
    owners = [f for f in faces if _head_in_face(heads[i], f.box)]
    if len(owners) != 1:
        return None
    l, t, w, h = owners[0].box
    seeds = []
    for face in faces:
        if face is owners[0] or any(_head_in_face(head, face.box) for head in heads):
            continue
        x, y, a, b = face.box
        center = (x+a/2, y+b/2)
        if (np.hypot(center[0]-l-w/2, center[1]-t-h/2) >= max(4, min(w,h), min(a,b))
                and inside(mask, [center])[0]):
            seeds.append(center)
    return np.asarray(seeds, dtype=np.float32).reshape(-1, 2)


def _instance_seed(state, index, query, mask, own):
    """Use a deep interior point of one substantial unclaimed instance."""
    import cv2

    if index in state.local_rois:
        return None  # Query numbers in a different crop have no common meaning.
    reserved = {p.query for k, p in state.matches.items() if k not in state.local_rois}
    minimum = max(1, state.settings['min_island_pixels'], .1 * mask.sum())
    candidate = None
    for p in state.pool:
        if (p.query == query or p.query in reserved or p.score < state.settings['min_mask_score']
                or inside(p.mask, own).any()):
            continue
        part = p.mask & mask
        if part.sum() < max(minimum, .8 * p.mask.sum()):
            continue
        if candidate is not None:
            return None
        candidate = part
    if candidate is None:
        return None
    depth = cv2.distanceTransform(np.pad(candidate.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    y, x = np.unravel_index(depth.argmax(), depth.shape)
    return np.asarray([[x, y]], dtype=np.float32)


def _decode(workflow, image, raw, report):
    own = np.asarray(report['own'], dtype=np.float32)
    rival = np.asarray(report['rival'], dtype=np.float32)
    keep, score_a = workflow.prompted(image, own, rival)
    remove, score_b = workflow.prompted(image, rival, own)
    report['scores'] = [float(score_a), float(score_b)]
    if not all(workflow.settings['rf_negative_min_mask_score'] <= s <= 1 for s in (score_a, score_b)):
        report['result'] = 'low_sam_score'
        return None
    if keep.shape != raw.shape or remove.shape != raw.shape or keep.dtype != bool or remove.dtype != bool:
        raise ValueError('Negative Mask requires full-frame boolean SAM masks.')
    exclusive = remove & ~keep
    if not inside(keep, own).all() or not inside(exclusive, rival).all():
        report['result'] = 'ambiguous_ownership'
        return None
    result = raw & ~exclusive
    total = int(raw.sum())
    report['removed_pixels'] = total - int(result.sum())
    report['removed_fraction'] = report['removed_pixels'] / max(1, total)
    if (not report['removed_pixels'] or not result.any() or
            report['removed_fraction'] > workflow.settings['rf_negative_max_removed_fraction']):
        report['result'] = 'unsafe_area'
        return None
    report['digest'] = hashlib.sha256(np.packbits(result)).hexdigest()
    return result


def replay(workflow, image, raw, saved):
    """A changed decoder result cannot silently replace the recorded foreground."""
    report = dict(own=saved['own'], rival=saved['rival'])
    result = _decode(workflow, image, raw, report)
    return result if result is not None and report['digest'] == saved['digest'] else None


class NegativeMask:
    def __init__(self, state, bounds, prediction, cores):
        self.state, self.settings = state, state.settings
        self.bounds, self.xy, self.cores = bounds, prediction[0], cores
        self.valid = eligible(*prediction, bounds, self.settings)[0]
        self.heads = [self.xy[i, [k for k in ks if k < 5]] for i, ks in enumerate(cores)]
        self.attempted = set()

    def prompts(self, i, query, mask):
        from .mask_candidates import spread_indices

        self.skip_reason = 'no independent rival core, face or instance'
        xy, core = self.xy[i], self.cores[i]
        ks = core[inside(mask, xy[core])]
        if len(ks) < 2 or not any(k >= 5 for k in ks):
            self.skip_reason = 'insufficient measured own torso support'
            return None
        own = xy[self.valid[i]]
        l,t,r,b = self.bounds[i]
        distance = max(3., .04 * np.hypot(r-l, b-t))
        positive = xy[spread_indices(xy, ks, min(4, self.settings['max_prompt_points']))]
        if self.settings['rf_negative_use_peer_keypoints']:
            peers = []
            for j, other in enumerate(self.cores):
                if i == j:
                    continue
                points = self.xy[j, other]
                usable = other[inside(mask, points) & _distinct(points, own, distance)]
                if len(usable) >= 2 and any(k >= 5 for k in usable):
                    seeds = self.xy[j, spread_indices(self.xy[j], usable, 4)]
                    if np.linalg.norm(seeds - seeds[0], axis=1).max() > distance:
                        peers.append(seeds)
            if peers:
                self.skip_reason = 'multiple rival poses'
                return ('peer_keypoints', positive, peers[0]) if len(peers) == 1 else None
        if self.settings['rf_negative_use_unassigned_faces']:
            rival = _face_seed(faces_for(self.state.image), self.heads, i, mask)
            if rival is not None and len(rival):
                if len(rival) != 1 or not _distinct(rival, own, distance).all():
                    self.skip_reason = 'ambiguous rival face'
                    return None
                return 'unassigned_face', positive, rival
        if self.settings['rf_negative_use_unassigned_instances']:
            rival = _instance_seed(self.state, self.state.indices[i], query, mask, own)
            if rival is not None and _distinct(rival, own, distance).all():
                return 'unassigned_instance', positive, rival
        return None

    def correct(self, i, variant, check, assess, positive, negative, record):
        """One paired decode per person, including on an already admitted merged query."""
        def skip(reason):
            from .detection_phases import rf_skip
            rf_skip(self.state.image, i, reason)

        if i in self.attempted or 'rf_seed' in record:
            return skip('already attempted' if i in self.attempted else 'geometric seed only')
        _, clean, _, reason, edits = check
        if reason is None and self.settings['rf_negative_mode'] == 'rejected':
            return skip('rejected masks only')
        if reason not in (None, 'foreign_core_in_mask', 'negative_prompt_in_mask',
                          'excessive_expansion', 'weak_recovery_mask'):
            return skip(f'ineligible RF rejection ({reason})')
        raw, score = variant
        query = edits['mask_instance']
        support = clean if clean is not None else raw
        prompts = self.prompts(i, query, support)
        if prompts is None:
            return skip(self.skip_reason)
        self.attempted.add(i)
        source, own, rival = prompts
        report = record['rf_negative_check'] = dict(source=source, result='shared_retry_budget',
                                                    query=query, rf_reason=reason, before_pixels=int(raw.sum()),
                                                    before_clean_pixels=int(support.sum()))
        if not budget(self.state.image, self.settings).admit('rf_negative_mask', 2, record=record):
            return None
        report.update(own=own.tolist(), rival=rival.tolist())
        result = _decode(self.state.workflow, self.state.image, raw, report)
        if result is None:
            return None
        report['after_pixels'] = int(result.sum())
        new = (result, score)
        rank, mask, box, failure, updated = assess(new)
        if mask is not None:
            joints = self.xy[i, self.valid[i]]
            prior = inside(support, joints)
            report.update(after_clean_pixels=int(mask.sum()), supported_joints=int(prior.sum()),
                          retained_joints=int((prior & inside(mask, joints)).sum()))
        if failure is None:
            hits = inside(mask, positive)
            if (not hits.any() or inside(mask, negative).any()
                    or (inside(support, positive) & ~hits).any() or not inside(mask, own).all()):
                failure = 'prompt_conflict'
        if failure is None:
            retained = np.count_nonzero(mask & support)
            total = int(support.sum())
            if (total - retained) / max(1, total) > self.settings['rf_negative_max_removed_fraction']:
                failure = 'unsafe_area'
            points = self.xy[i, self.valid[i]] if self.settings['rf_negative_protect_own_keypoints'] else own
            if (inside(support, points) & ~inside(mask, points)).any():
                failure = 'lost_own_keypoints'
        if failure is not None:
            report['result'] = failure
            return None
        report['result'] = 'applied'
        updated.update(mask_instance=query, rf_negative=dict(report))
        return new, (rank, mask, box, None, updated)
