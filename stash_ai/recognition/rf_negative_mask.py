"""Subtract only independently supported rival pixels from an RF proposal."""
import hashlib

import numpy as np

from .mask_cleanup import inside
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget


def _distinct(points, own, distance):
    return np.linalg.norm(points[:, None] - own[None], axis=2).min(axis=1) > distance


def _limb_indices(xy, measured, distinct, box, settings, mask):
    """Keep connected measurements on the same anatomical side, independent of roll."""
    l, t, r, b = box
    scale = np.hypot(r-l, b-t)
    clearance = max(3., .04 * scale)

    def linked(a, b):
        if not (measured[a] and measured[b]):
            return False
        length = np.linalg.norm(xy[a] - xy[b])
        if not clearance < length < .55 * scale:
            return False
        return (mask is None or inside(mask, np.linspace(xy[a], xy[b], 9)).mean()
                >= settings['min_limb_path_coverage'])

    result = []
    for root, joint, tip in ((11, 13, 15), (12, 14, 16), (5, 7, 9), (6, 8, 10)):
        if not distinct[joint] or not linked(root, joint):
            continue
        # A hip at the point of contact may corroborate a connected leg,
        # but only its two independent distal measurements can prompt SAM.
        distal = distinct[tip] and linked(joint, tip)
        if distinct[root]:
            result.extend((root, joint))
            if distal:
                result.append(tip)
        elif distal:
            result.extend((joint, tip))
    # A single detached knee/ankle or wrist never identifies a person.
    if (not result and distinct[13:17].all() and linked(13, 15) and linked(14, 16)
            and _distinct(xy[[13, 15]], xy[[14, 16]], clearance).all()):
        return [13, 15, 14, 16]
    return result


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
    if 'consensus_pose' in report:
        from .rf_contact_consensus import decode
        return decode(workflow,image,raw,report)
    if 'guard' in report:
        from .rf_contact_candidates import decode
        return decode(workflow, image, raw, report)
    if 'island_views' in report:
        from .rf_contact_islands import decode
        return decode(workflow, image, raw, report)
    own = np.asarray(report['own'], dtype=np.float32)
    rival = np.asarray(report['rival'], dtype=np.float32)
    keep, score_a = workflow.prompted(image, own, rival)
    remove, score_b = workflow.prompted(image, rival, own)
    report['decoder_calls'] = 2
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
    if 'guard' in saved:
        report['guard'] = saved['guard']
    if 'consensus_pose' in saved:
        report['consensus_pose'] = saved['consensus_pose']
    if 'island_views' in saved:
        report.update(island_views=saved['island_views'], protected=saved['protected'])
    result = _decode(workflow, image, raw, report)
    return result if result is not None and report['digest'] == saved['digest'] else None


class NegativeMask:
    def __init__(self, state, bounds, prediction, cores):
        self.state, self.settings = state, state.settings
        self.bounds, self.xy, self.cores = bounds, prediction[0], cores
        self.confidence = prediction[1]
        self.valid = eligible(*prediction, bounds, self.settings)[0]
        self.heads = [self.xy[i, [k for k in ks if k < 5]] for i, ks in enumerate(cores)]
        self.attempted = set()
        self.independent = {}

    def limbs(self, i, mask=None, *, measured=None, clear=None):
        xy = self.xy[i]
        if measured is None:
            measured = self.valid[i]
        if np.count_nonzero(measured) < 2:
            return []
        # Cache the comparison across opponents, candidate retries and roles.
        if i not in self.independent:
            independent = self.valid[i].copy()
            l, t, r, b = self.bounds[i]
            distance = max(3., .04 * np.hypot(r-l, b-t))
            for j, points in enumerate(self.xy):
                if j != i and self.valid[j].any():
                    independent &= _distinct(xy, points[self.valid[j]], distance)
            self.independent[i] = independent
        distinct = self.independent[i] & (measured if clear is None else clear)
        return _limb_indices(xy, measured, distinct, self.bounds[i], self.settings, mask)

    def _support(self, i, mask, *, avoid=None, distance=0.):
        xy = self.xy[i]
        measured = self.valid[i] & inside(mask, xy)
        if np.count_nonzero(measured) < 2:
            return (), False
        clear = measured if avoid is None else measured & _distinct(xy, avoid, distance)
        ks = self.cores[i][clear[self.cores[i]]]
        # Keep the original prompts whenever they establish ownership.
        # The peer also needs enough spread to distinguish two nearby hips.
        if len(ks) >= 2 and any(k >= 5 for k in ks):
            if avoid is None or np.linalg.norm(xy[ks] - xy[ks[0]], axis=1).max() > distance:
                return ks, False
        return self.limbs(i, mask, measured=measured, clear=clear), True

    def prompts(self, i, query, mask):
        from .mask_candidates import spread_indices

        self.island_views = []
        self.consensus = False
        self.skip_reason = 'no independent rival pose, face or instance'
        xy = self.xy[i]
        ks, own_limb = self._support(i, mask)
        if not len(ks):
            self.skip_reason = 'insufficient measured own torso or connected limb support'
            return None
        own = xy[self.valid[i]]
        l,t,r,b = self.bounds[i]
        distance = max(3., .04 * np.hypot(r-l, b-t))
        positive = xy[spread_indices(xy, ks, min(4, self.settings['max_prompt_points']))]
        if self.settings['rf_negative_use_peer_keypoints']:
            peers = []
            for j in range(len(self.cores)):
                if i == j:
                    continue
                usable, peer_limb = self._support(j, mask, avoid=own, distance=distance)
                if len(usable):
                    seeds = self.xy[j, spread_indices(self.xy[j], usable, 4)]
                    if np.linalg.norm(seeds - seeds[0], axis=1).max() > distance:
                        peers.append((seeds, peer_limb))
            if len(peers) > 1:
                self.skip_reason = 'multiple rival poses'
                return None
            if peers:
                seeds, peer_limb = peers[0]
                return 'peer_keypoints', positive, seeds, own_limb, peer_limb
        if self.settings['rf_negative_use_unassigned_faces']:
            rival = _face_seed(faces_for(self.state.image), self.heads, i, mask)
            if rival is not None and len(rival):
                if len(rival) != 1 or not _distinct(rival, own, distance).all():
                    self.skip_reason = 'ambiguous rival face'
                    return None
                return 'unassigned_face', positive, rival, own_limb, False
        if self.state.trace[self.state.indices[i]].get('contact_priority') in ('observe','local'):
            self.skip_reason = 'local evidence only'
            return
        if self.settings['rf_negative_use_unassigned_instances']:
            rival = _instance_seed(self.state, self.state.indices[i], query, mask, own)
            if rival is not None and _distinct(rival, own, distance).all():
                return 'unassigned_instance', positive, rival, own_limb, False
        trace = self.state.trace[self.state.indices[i]]
        if self.settings.get('rf_contact_rtmo'):
            from .rf_contact_rtmo import rivals
            if self.settings.get('rf_contact_islands'):
                from .rf_contact_islands import alternatives
                self.island_views = alternatives(self.state, mask, own, distance)
                if self.island_views:
                    seeds = np.asarray(self.island_views[0]['rival'], dtype=np.float32)
                    return 'rtmo_island', positive, seeds, own_limb, True
            poses = rivals(self.state, i, mask, own, distance)
            if (poses and self.settings.get('rf_contact_islands') and 'unsupported_area' in trace.get('contact_signals', ())
                    and budget(self.state.image,self.settings).remaining>=4):
                from .rf_contact_consensus import views
                pair = views(poses,distance,trial=trace)
                if pair:
                    self.consensus = True
                    self.island_views = pair
                    return 'rtmo_island', positive, np.asarray(pair[0]['rival'], np.float32), own_limb, True
            if poses:
                return 'rtmo_chain', positive, poses[0][2], own_limb, True
        return None

    def correct(self, i, variant, check, assess, positive, negative, record):
        """One paired decode per person, including on an already admitted merged query."""
        def skip(reason):
            from .detection_phases import rf_skip
            if self.settings.get('rf_contact_mesh'):
                from .rf_mesh_audit import skipped
                skipped(self.state, self.bounds[i], reason)
            if self.settings.get('rf_contact_recovery'):
                record['rf_negative_skip'] = reason
            rf_skip(self.state.image, i, reason)

        if i in self.attempted or 'rf_seed' in record:
            return skip('already attempted' if i in self.attempted else 'geometric seed only')
        _, clean, _, reason, edits = check
        if reason is None and self.settings['rf_negative_mode'] == 'rejected':
            return skip('rejected masks only')
        if reason not in (None, 'foreign_core_in_mask', 'negative_prompt_in_mask',
                          'excessive_expansion', 'weak_recovery_mask'):
            return skip(f'ineligible RF rejection ({reason})')
        raw, _ = variant
        query = edits['mask_instance']
        support = clean if clean is not None else raw
        generate_masks = self.settings.get('rf_contact_parts_candidates') or self.settings.get('rf_contact_mesh_candidates')
        priority = self.state.trace[self.state.indices[i]].get('contact_priority')
        from .rf_contact_priority import sensitive
        weak = priority in ('observe', 'local')
        try_mesh = self.settings.get('rf_contact_mesh_candidates') and sensitive(self.settings)
        if self.settings.get('rf_contact_mesh'):
            from .rf_mesh_audit import skipped
            if not self.settings.get('rf_contact_mesh_candidates'):
                skipped(self.state, self.bounds[i], 'mesh candidates disabled')
            elif weak and not try_mesh:
                skipped(self.state, self.bounds[i], f'strict trigger, contact priority={priority}')
        if generate_masks and (not weak or try_mesh) and 'rf_contact_candidates' not in record:
            from .rf_contact_candidates import generate
            revised = generate(self, i, variant, support, reason, query, assess, positive, negative, record)
            if revised is not None:
                self.attempted.add(i)
                return revised
        prompts = self.prompts(i, query, support)
        if prompts is None:
            return skip(self.skip_reason)
        self.attempted.add(i)
        source, own, rival, own_limb, peer_limb = prompts
        report = record['rf_negative_check'] = dict(source=source, result='shared_retry_budget',
                                                    query=query, rf_reason=reason, before_pixels=int(raw.sum()),
                                                    before_clean_pixels=int(support.sum()))
        if own_limb or peer_limb:
            report['limb_support'] = 'both' if own_limb and peer_limb else 'target' if own_limb else 'rival'
        if source == 'rtmo_island':
            report.update(island_views=self.island_views, protected=self.xy[i, self.valid[i]].tolist())
            if self.consensus:
                report['consensus_pose'] = [[int(k),self.xy[i,k].tolist()] for k in np.flatnonzero(self.valid[i])]
        jobs = 4 if source == 'rtmo_island' else 2
        if not budget(self.state.image, self.settings).admit('rf_negative_mask', jobs, record=record):
            return None
        report.update(own=own.tolist(), rival=rival.tolist())
        result = _decode(self.state.workflow, self.state.image, raw, report)
        if result is None:
            return None
        return self.validate(i, variant, support, result, report, assess, positive, negative, record)

    def validate(self, i, variant, support, result, report, assess, positive, negative, record):
        score = variant[1]
        query = report['query']
        own = np.asarray(report['own'], np.float32)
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
            protect_all = 'consensus_pose' in report or 'guard' in report or self.settings['rf_negative_protect_own_keypoints']
            points = self.xy[i, self.valid[i]] if protect_all else own
            if (inside(support, points) & ~inside(mask, points)).any():
                failure = 'lost_own_keypoints'
        if failure is None and ('consensus_pose' in report or 'guard' in report):
            from .rf_contact_consensus import preserved
            if not preserved(support,mask,self.xy[i],self.valid[i]):
                failure = 'lost_own_segment'
            elif 'consensus_pose' in report:
                if (total-retained)/max(total,1)>.30:
                    failure = 'unsafe_area'
                elif any(inside(mask,v['rival']).any() for v in report['island_views']):
                    failure = 'lost_rival_separation'
        if failure is None and self.settings.get('rf_contact_contour_edge_check'):
            from .rf_contour_edges import support as edge_support
            edge = edge_support(self.state.image, support, mask)
            if edge:
                report['seam'] = edge
                if edge['conflict']:
                    failure = 'misaligned_contour'
        if failure is None and self.settings.get('rf_contact_temporal'):
            from .rf_contact_temporal import lost
            if lost(record.get('rf_pose', {}), support, mask):
                failure = 'lost_temporal_segment'
        if failure is None and self.settings.get('rf_contact_mesh') and report['source'] != 'mesh':
            from .rf_contact_mesh import conflicts
            if conflicts(self, i, support, mask, report):
                failure = 'lost_mesh_support'
        if failure is not None:
            report['result'] = failure
            return None
        report['result'] = 'applied'
        updated.update(mask_instance=query, rf_negative=dict(report))
        return new, (rank, mask, box, None, updated)
