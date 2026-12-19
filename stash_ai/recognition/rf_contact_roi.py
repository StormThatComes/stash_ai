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


def search(state, owner, pool, report):
    from . import detection_phases as phases
    pose = owner.get('rf_pose', {})
    if not (pose.get('contact_signals') or pose.get('merged_signal') or pose.get('copied_core')):
        return
    target = max(pool, key=lambda p: p.mask.sum())
    roi = rf.roi_for([target.extent()], state.size, .08)
    ref = rotation.reference([target], state.settings)
    allowance = budget(state.image, state.settings)
    report.update(roi=roi, views=[])
    for angle in (0, *rotation.ANGLES):
        if not angle and roi == [0, 0, *state.size]:
            continue  # The initial pool already covers this view.
        if allowance.remaining <= 2 or not allowance.admit('rf_contact_roi'):
            report['limited'] = True
            return
        candidates = extract_view(state.workflow, state.image, roi, angle)
        if phases.active(state.image) is not None:
            phases.rf_pool(state.image, angle, candidates, set(), description='local contact trial')
        report['views'].append(dict(angle=angle, count=len(candidates)))
        for pair in rotation.pairs(candidates, ref, angle):
            if min(p.score for p in pair.proposals) >= state.settings['min_mask_score']:
                pair.roi = roi
                yield pair
