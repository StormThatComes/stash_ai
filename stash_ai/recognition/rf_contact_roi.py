"""Local RF views preserve both detector coordinates and replayable proposal IDs."""
import numpy as np

from . import rf_instances as rf
from . import rf_seg_rotation as rotation
from .refinement_budget import budget


def extract_view(workflow, image, roi, angle):
    from .rf_workflow import extract
    if not angle:
        return extract(workflow, image, roi)
    l, t, r, b = roi
    with image.crop(roi) as view:
        pool = rotation.oriented(workflow, view, angle)

    def restore(plane):
        if plane is None:
            return None
        result = np.zeros(image.size[::-1], dtype=plane.dtype)
        result[t:b, l:r] = plane
        return result

    return [rf.Proposal(p.query, restore(p.mask), p.score, restore(p.probability)) for p in pool]


def nearby(state, target):
    """Expand one extra view to include a partial detection or a nearby face."""
    from .prompt_recovery import faces_for
    box = target.extent()
    l, t, r, b = rf.roi_for([box], state.size, .20)
    if len(state.bounds) > 1:
        for hint, score in getattr(state.image, '_rf_detector_candidates', None) or ():
            if .03 <= rf.iou(box, hint) < .8:
                return rf.roi_for([box, hint], state.size, .08), dict(box=hint, score=float(score))
    outside = []
    for face in faces_for(state.image):
        x, y, w, h = face.box
        u, v = x + w/2, y + h/2
        if l <= u < r and t <= v < b and not (box[0] <= u < box[2] and box[1] <= v < box[3]):
            outside.append([int(x), int(y), int(x+w), int(y+h)])
    if len(outside) == 1:
        return rf.roi_for([box, outside[0]], state.size, .08), dict(face=outside[0])
    return None, None


def _view(state, roi, angle, allowance):
    """Reuse only unconditioned CPU arrays within this frame and workflow."""
    from .profiling import pipeline_count
    frame = getattr(state, 'contact_source', state)
    key = (id(state.image), id(state.workflow), tuple(roi), angle)
    cache = getattr(frame,'contact_view_cache',None)
    if cache is None:
        cache = frame.contact_view_cache = {}
    if key in cache:
        pipeline_count('rf_contact_roi_reused')
        return cache[key]
    if allowance.remaining <= 2 or not allowance.admit('rf_contact_roi'):
        return None
    pool = tuple(extract_view(state.workflow, state.image, roi, angle))
    # Limit both sparse negative entries and dense CPU predictions. Do not
    # retain model sessions, tensors, or writable aliases of the source pool.
    size = sum(array.nbytes for p in pool for array in (p.mask,p.probability) if array is not None)
    used = getattr(frame,'contact_view_bytes',0)
    if len(cache)<8 and used + size <= 8 << 20:
        for p in pool:
            p.mask.flags.writeable = False
            if p.probability is not None:
                p.probability.flags.writeable = False
        cache[key] = pool
        frame.contact_view_bytes = used + size
    return pool


def search(state, owner, pool, report):
    from . import detection_phases as phases
    if owner.get('rf_rejected_pair'):
        return  # The same merged instance already had its bounded view search.
    pose = owner.get('rf_pose', {})
    if not (pose.get('contact_signals') or pose.get('merged_signal') or pose.get('copied_core')):
        return
    target = max(pool, key=lambda p: p.mask.sum())
    roi = rf.roi_for([target.extent()], state.size, .08)
    ref = rotation.reference([target], state.settings)
    allowance = budget(state.image, state.settings)
    report.update(roi=roi, views=[])
    local = pose.get('contact_priority')=='local'
    alternate, hint = (None,None) if local else nearby(state, target)
    views = [(roi, angle) for angle in (0, *rotation.ANGLES)]
    if alternate and alternate != roi and alternate != [0, 0, *state.size]:
        views.append((alternate, 0))
        report['expanded_crop'] = hint
    if local:
        # One distinct view of a corroborated protrusion. No extra RTMO search.
        if getattr(state,'local_overhang_attempted',False):
            return
        state.local_overhang_attempted = True
        repeated = roi==[0,0,*state.size] or tuple(roi) in getattr(state,'tried_rois',())
        views = [(roi,90 if repeated else 0)]
    for roi, angle in views:
        if not angle and roi == [0, 0, *state.size]:
            continue  # The initial pool already covers this view.
        candidates = _view(state, roi, angle, allowance)
        if candidates is None:
            report['limited'] = True
            return
        if phases.active(state.image) is not None:
            phases.rf_pool(state.image, angle, candidates, set(), description='local contact trial')
        report['views'].append(dict(angle=angle, count=len(candidates), roi=roi))
        for pair in rotation.pairs(candidates, ref, angle):
            if min(p.score for p in pair.proposals) >= state.settings['min_mask_score']:
                pair.roi = roi
                yield pair
