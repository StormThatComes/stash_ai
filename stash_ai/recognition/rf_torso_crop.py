"""One tight, independently validated RF view after the full frame missed a torso region."""
import numpy as np

from . import rf_instances
from .mask_cleanup import inside
from .profiling import pipeline_count
from .refinement_budget import budget
from .rf_face_retry import digest


def exclude(workflow, image, target, peers):
    """IDs here always refer to the full-frame namespace, never the crop."""
    if not peers:
        return target.mask
    clean = target.mask.copy()
    with workflow.refined.segmenter.frame(image) as source:
        for query in peers:
            prior = source.predict_instance(query)
            if prior is None:
                return
            clean[prior[0]] = False
    return clean


def replay(workflow, image, details):
    from .rf_workflow import extract
    prior = details['rf_torso_crop']
    pool = extract(workflow, image, prior['roi'])
    target = next((p for p in pool if p.query == details.get('mask_instance')), None)
    if target is not None:
        mask = exclude(workflow, image, target, prior.get('excluded', ()))
        if mask is not None and digest(mask) == prior['digest']:
            return mask, target.score


def _proposal(workflow, image, bounds, i, required, foreign):
    from .rf_workflow import extract
    from .prompt_recovery import faces_for
    s = workflow.settings
    roi = list(bounds[i])
    pool = extract(workflow, image, roi)
    matched, _ = rf_instances.match(bounds, pool, s, faces_for(image))
    target = matched.get(i)
    floor = max((1 + s['min_mask_score']) / 2, s.get('min_recovery_mask_score') or 0)
    if (target is None or target.score < floor or not inside(target.mask, required).all()
            or inside(target.mask, foreign).any()):
        return
    return target



def fixed_miss(image, i, record, bounds, cores, points, region):
    """Reuse a decoder retry only if the missed region cannot enter this RF query."""
    from .pose_refinement_config import additional_instance
    from .rf_workflow import isolated_mask_policy
    state = getattr(image, '_rf_state', None)
    if (not state or len(bounds) <= 2 or len(bounds) != len(state.indices)
            or not additional_instance(state.settings) or state.workflow.refined.requires_second_pass
            or state.settings.get('rf_sam_fallback') or state.roi or state.local_rois or state.seg_angle
            or not state.settings.get('recover_prompt_points') or record.get('temporal_prompts')
            or any(k in record for k in ('rf_seed','mask_conflict','rf_limb_prompts'))):
        return False
    owner = state.matches.get(state.indices[i])
    policy = isolated_mask_policy(getattr(state.workflow, 'config', None))
    if not policy or not owner or record.get('mask_instance') != owner.query:
        return False
    support = set(record.get('support_indices', ())) & set(cores[i])
    left, top, right, bottom = bounds[i]
    return (len(support) >= 4 and len(support & {5,6,11,12}) >= 3
            and min(right-left, bottom-top) >= policy[1]
            and bool(support.intersection(region))
            and not inside(owner.mask, points[i, sorted(support.intersection(region))]).any())

def contested(mask, points, valid, peers, box, recovered, settings):
    """A missing torso joint can reappear when a crop includes a rival limb."""
    if valid is None or not len(recovered):
        return False
    l, t, right, bottom = box
    radius = max(settings['limb_peer_min_pixels'],
                 settings['limb_peer_distance_fraction'] * np.hypot(right-l, bottom-t))
    for j in peers:
        for tip in (7, 8, 13, 14):
            root = tip - 2
            if not (valid[j, root] and valid[j, tip]):
                continue
            start, end = points[j, [root, tip]]
            if (np.linalg.norm(start-end) > radius
                    and np.linalg.norm(recovered-end, axis=1).min() <= radius
                    and inside(mask, [start, end]).tolist() == [False, True]):
                return True
    return False


def recover(image, bounds, points, cores, jobs, records, evidence, valid, failed, candidates, packed, reserved):
    from .mask_candidates import _assessment, _pack, shared_masks, TORSO_REGIONS
    from .pose_refinement_config import additional_instance
    from .rf_workflow import isolated_mask_policy
    state = getattr(image, '_rf_state', None)
    workflow = state.workflow if state else getattr(image, '_rf_overflow', None)
    if (workflow is None or not additional_instance(workflow.settings) or len(bounds) < 2
            or workflow.refined.requires_second_pass or not workflow.settings.get('recover_prompt_points')):
        return
    policy = isolated_mask_policy(getattr(workflow, 'config', None))
    if not policy or (state and (len(bounds) != len(state.indices) or state.seg_angle or state.local_rois)):
        return
    s = workflow.settings
    for i, _, foreign in jobs:
        r = records[i]
        if (i not in failed or i in candidates or r.get('reason') not in TORSO_REGIONS
                or any(r.get(k) for k in ('rf_seed', 'rf_sam', 'rf_fallback', 'temporal_prompts',
                                           'mask_conflict', 'rf_overflow_peers', 'rf_limb_prompts'))
                or i in getattr(image, '_rf_exclusions', {})):
            continue
        indices = np.asarray(r['prompt_indices'], dtype=np.intp)
        observed = set(r.get('support_indices', ())) & set(cores[i])
        if len(observed) < 4 or len(observed & {5,6,11,12}) < 3 or not set(indices) <= observed:
            continue
        roi = list(bounds[i])
        l,t,u,b = roi
        if (min(u-l,b-t) < policy[1] or roi == [0,0,*image.size]
                or (state and tuple(roi) in state.tried_rois)):
            continue
        required = points[i, sorted(observed)]
        if (not np.isfinite(required).all() or (required < [l,t]).any()
                or (required >= [u,b]).any()):
            continue
        if i not in reserved and not budget(image, s).admit('rf_torso_crop', record=r):
            continue
        target = _proposal(workflow, image, bounds, i, required, foreign)
        if target is None:
            continue
        excluded = []
        for j, candidate in candidates.items():
            x,y,rgt,btm = candidate.extent
            shared = np.count_nonzero(target.mask[y:btm,x:rgt] & candidate.crop())
            if not shared:
                continue
            peer = records[j]
            if (shared > .15 * min(candidate.pixels, target.area())
                    or any(peer.get(k) for k in ('rf_roi','rf_seg_angle','rf_torso_crop','rf_sam','rf_contact_roi'))
                    or type(candidate.edits.get('mask_instance')) is not int):
                excluded = None
                break
            excluded.append(candidate.edits['mask_instance'])
        if excluded is None or (excluded and not budget(image, s).admit('rf_torso_peers', record=r)):
            continue
        raw = exclude(workflow, image, target, excluded)
        if raw is None or np.count_nonzero(raw) < s['rf_min_coverage'] * target.area():
            continue
        # Run normal cleanup, prompt validation and ownership checks. Keep
        # accepted candidates frozen and refuse to introduce a new conflict.
        reliable = np.flatnonzero(valid[i]) if valid is not None else cores[i]
        limbs = [(points[i,p],points[i,k]) for p,k in ((7,9),(8,10),(13,15),(14,16))
                 if p in reliable and k in reliable]
        positive = np.asarray(r['prompt_points'])
        negative = np.asarray(r.get('negative_points', ())).reshape(-1, 2)
        peers = [j for j in range(len(bounds)) if j != i]
        _, clean, box, reason, edits = _assessment(
            raw, target.score, i, indices, positive, foreign, bounds, peers, points,
            reliable, evidence, r, s, image.size, limbs)
        if (reason or not inside(clean, required).all() or not inside(clean, positive).all()
                or inside(clean, negative).any() or inside(clean, foreign).any()
                or any(inside(clean, points[j, cores[j]]).any() for j in peers)):
            continue
        region = sorted(observed.intersection(TORSO_REGIONS[r['reason']]))
        if contested(clean, points, valid, peers, roi, points[i, region], s):
            r['rf_torso_crop_blocker'] = 'rival_limb'
            pipeline_count('rf_torso_crop_rival_limb')
            continue
        edits.update(mask_instance=int(target.query),
                     rf_torso_crop=dict(roi=roi, excluded=excluded, digest=digest(raw), prior=r['reason']))
        option = _pack(clean, box, indices, 0, target.score, edits)
        from .mask_candidates import _overlap
        if (packed + option.bits.nbytes > 16 * 1024**2 or any(_overlap(option,c) for c in candidates.values())
                or shared_masks({**candidates, i:option}, evidence)):
            continue
        packed += option.bits.nbytes
        candidates[i] = option
        for key in ('component_edits','bridge_cuts','recovery_check','torso_review','rf_face_digest',
                    'rf_core_hits','rf_spill','rf_roi','rf_peers'):
            r.pop(key, None)
        r.update(edits)
        r.update(reason=None, mask_attempts=r['mask_attempts']+1, mask_variant=0,
                 mask_score=float(target.score), mask_pixels=option.pixels, mask_candidates_evaluated=1)
        pipeline_count('rf_torso_crop_recovered')
