"""One bounded retry for two rejected people. Never replace a usable mask."""
from collections import defaultdict
from itertools import islice
import numpy as np

from . import rf_instances as rf, rf_seg_rotation as rotation
from .mask_cleanup import inside
from .profiling import pipeline_count
from .refinement_budget import budget


def targets(records):
    shared = defaultdict(list)
    rejected = []
    for i, r in enumerate(records):
        if (r.get('mask_valid') or r.get('rf_roi') or r.get('rf_sam') or 'rf_seed' in r
                or r.get('temporal_prompts') or 'first_pass_pixels' not in r):
            continue
        rejected.append(i)
        if r.get('mask_instance') is not None:
            shared[r['mask_instance']].append(i)
    for indices in shared.values():
        if len(indices)==2:
            return indices, True
    if len(rejected)==2 and any(records[i].get('reason')=='foreign_core_in_mask' for i in rejected):
        return rejected, False
    return (), False


def align(pair, records, settings):
    """Check both possible assignments against independent, original torso points."""
    if min(p.score for p in pair.proposals)<max(.5,settings['min_mask_score']):
        return False
    cores = []
    for r in records:
        ks = sorted(set(r.get('support_indices',())) & {5,6,11,12})
        if not ks or min(ks)>6 or max(ks)<11:
            return False
        cores.append(np.asarray(r['first_pass_pixels'])[ks])
    candidates = []
    for left,right in (pair.proposals,pair.proposals[::-1]):
        if all(inside(p.mask,own).all() and not inside(p.mask,rival).any()
               for p,own,rival in ((left,*cores),(right,*cores[::-1]))):
            candidates.append((left,right))
    if len(candidates)!=1:
        return False
    matched,_ = rf.match([r['detector_bounds'] for r in records], pair.proposals, settings)
    good = rf.separate(matched)
    if not all(good.get(i) is p for i,p in enumerate(candidates[0])):
        return False
    pair.proposals = candidates[0]
    return True


def recover(state, original, limit):
    from .rf_contact import _merge, _safe, _verify
    from .rf_contact_roi import extract_view
    from .rf_pair_recovery import _attempt
    rows, settings = original[3], state.settings
    indices, shared = targets(rows)
    if not indices or len(rows)>limit or not state.pool or getattr(state,'local_rois',{}):
        return
    selected = [rows[i] for i in indices]
    if any(not (set(r.get('support_indices',())) & {5,6} and set(r.get('support_indices',())) & {11,12})
           for r in selected):
        return
    retained = [i for i in range(len(rows)) if i not in indices]
    # The largest mask can belong to an unrelated person. Scope the union and
    # its minimum-area test to the exact failed query, even for cached splits.
    source = state.pool
    if shared:
        query = selected[0]['mask_instance']
        source = [p for p in state.pool if p.query == query]
        if len(source) != 1 or any(rows[i].get('mask_instance') == query for i in retained):
            return
    ref = rotation.reference(source, settings)
    if not ref:
        return
    allowance = budget(state.image,settings)
    if allowance.remaining<2:
        return
    report = dict(result='no_pair', replaced=indices, views=[], shared_rejection=shared)
    for record in selected:
        record['rf_rejected_pair'] = report

    def choose(pool, angle, roi=None):
        options = islice(rotation.pairs(pool,ref,angle),settings['max_mask_combinations'])
        best = max((p for p in options if align(p,selected,settings) and _safe(p,original,retained)),
                   key=lambda p:p.rank,default=None)
        if best:
            best.roi = roi
        return best

    # Try saved proposals before spending a job. Query IDs are local to their view.
    best = choose(state.pool, 0)
    if best is None and shared:
        roi = rf.roi_for([source[0].extent()], state.size, .08)
        for angle in (0,90):
            if not angle and (roi==[0,0,*state.size] or tuple(roi) in getattr(state,'tried_rois',())):
                continue
            if allowance.remaining<=2 or not allowance.admit('rf_contact_roi'):
                break
            pool = extract_view(state.workflow,state.image,roi,angle)
            report['views'].append(dict(roi=roi,angle=angle,count=len(pool)))
            other = choose(pool,angle,roi)
            if other and (not best or other.rank>best.rank):
                best = other
    if not best:
        return
    report.update(angle=best.angle,support_iou=best.iou,selected_roi=best.roi)
    boxes = [list(p.extent()) for p in best.proposals]
    revised = _attempt(state.workflow,state.image,best,boxes,allowance)
    report['result'] = _verify(state.workflow,original,revised,indices,report)
    if report['result']=='recovered':
        merged = _merge(state.workflow, original, revised, retained, best, report)
        if merged is not original:
            pipeline_count('rf_rejected_pair_recovered')
        return merged


def reassign(state):
    """Correct a reversed pair only if both reservations fail a hard foreign-core check."""
    support = getattr(state,'weak_support',{})
    if set(support)!={0,1} or set(state.matches)!={0,1} or getattr(state,'local_rois',{}):
        return
    cores = [support[i][0] for i in range(2)]
    if any(len(xy)<2 or np.ptp(xy,axis=0).max()<4 for xy in cores):
        return
    old = state.matches
    if not all(inside(old[i].mask,cores[1-i]).all() and not inside(old[i].mask,cores[i]).any()
               for i in range(2)):
        return
    pool = list(old.values())
    if any(p.score<state.settings['min_mask_score'] for p in pool) or rf.shared(*pool)>.15:
        return
    matched,margins = rf.match(state.bounds,pool,state.settings,evidence=dict(enumerate(cores)))
    if all(matched.get(i) is old[1-i] for i in range(2)):
        state.matches,state.margins = matched,margins
        for i in range(2):
            state.trace[i].update(swapped_foreign_core=True,query=int(matched[i].query),margin=margins[i])
        pipeline_count('rf_foreign_core_swapped')
