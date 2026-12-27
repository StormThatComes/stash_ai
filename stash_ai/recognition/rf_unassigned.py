"""One spare RF silhouette after all original detector boxes are accounted for."""
import numpy as np
from PIL import Image

from . import rf_instances
from .mask_cleanup import inside
from .profiling import pipeline_count
from .prompt_recovery import eligible, faces_for
from .refinement_budget import budget

class _Exclusive:
    def __init__(self, target, mask):
        self.target, self.mask = target, mask
        self.size = mask.shape[::-1]

    def iter_instances(self):
        yield self.target.query, (self.mask, self.target.score)


def _candidate(state, records):
    boxes, s = state.bounds, state.settings
    if (len(state.matches) != len(boxes) or len(state.pool) != len(boxes)+1
            or any(r.get('rf_sam') or r.get('rf_roi') or r.get('rf_contact_roi')
                   or r.get('mask_instance') not in (None, state.matches[i].query)
                   for i,r in enumerate(records))):
        return
    used = {p.query for p in state.matches.values()}
    spare = [p for p in state.pool if p.query not in used]
    if len(spare) != 1 or spare[0].score < s['min_mask_score']:
        return
    target = spare[0]
    box = list(target.extent())
    minimum = state.workflow.config.data['sapiensid']['collection']['min_person_pixels']
    if min(box[2]-box[0], box[3]-box[1]) < minimum:
        return
    # The new rectangle must not dislodge a bystander or change an existing
    # assignment. Keep the original boxes in this global competition.
    more = [*boxes, box]
    matches, margins = rf_instances.match(more, state.pool, s, faces_for(state.image))
    if (matches.get(len(boxes)) is not target
            or any(matches.get(i) is not p for i,p in state.matches.items())):
        return
    mask = target.mask.copy()
    for other in state.matches.values():
        mask[other.mask] = False
    if np.count_nonzero(mask) <= target.area()/2:
        return
    return target, mask, more, margins[len(boxes)]


def _measure(state, mask, boxes):
    s = state.settings
    if not budget(state.image, s).admit('rf_unassigned_pose'):
        return
    with state.image.convert('RGB') as view:
        with Image.fromarray(~mask) as padding:
            view.paste('white', mask=padding)
        trial, = state.workflow.refined.pose.predict_many([(view, [boxes[-1]])])
    valid = eligible(*trial, boxes[-1:], s)[0][0]
    supported = valid & inside(mask, trial[0][0])
    # Require an independent head and a measured torso or complete upper
    # body. A bent arm, belt, face alone or distance-transform seed cannot win.
    torso = supported[[5, 6, 11, 12]].sum() >= 3
    upper = supported[:5].sum() >= 2 and supported[5:9].all()
    if (not supported[:5].any() or not (torso or upper)
            or supported.sum() < s['rf_min_joints'] or (valid & ~supported).any()):
        return
    scores = trial[1].copy()
    scores[0, ~supported] = 0
    return trial[0], scores, trial[2]


def recover(workflow, image, original):
    from .rf_workflow import combine
    state = getattr(image, '_rf_state', None)
    if (not state or not workflow.config or workflow.refined.requires_second_pass
            or state.roi or state.local_rois or state.seg_angle or len(state.bounds) < 2
            or len(original) < 4 or not original[3] or len(original[3]) != len(state.bounds)
            or len(state.bounds) >= workflow.settings['rf_max_instances']
            or len(state.bounds) >= workflow.config.data['sapiensid']['pose']['max_people_per_frame']
            or getattr(image, '_rf_detection_skipped', False)):
        return original
    candidate = _candidate(state, original[3])
    if not candidate:
        return original
    target, mask, boxes, margin = candidate
    trial = _measure(state, mask, boxes)
    if trial is None:
        return original

    # Existing people supply negatives and duplicate checks, never become
    # refinement jobs again. The new detection gets no dedup exemption.
    combined = combine([original, trial])
    n = len(state.bounds)
    if len(original) > 4:
        from .pose_deduplication import select
        report = select(boxes, combined, workflow.pipeline.settings, audit='audit' in original[4])
        if len(report['kept_indices']) != len(boxes) or report.get('copied_fragments'):
            return original
    owner = workflow.refined
    previous = owner.previous_cue
    try:
        plan = owner._plan(boxes, combined, image)
    finally:
        owner.previous_cue = previous
    plan[3][:] = [job for job in plan[3] if job[0] == n]
    if not plan[3]:
        return original
    record = plan[1][n]
    record.update(rf_pose=dict(query=int(target.query), margin=float(margin),
                              unassigned_query=int(target.query)),
                  rf_peers=sorted(int(p.query) for p in state.matches.values()))
    selected = owner.candidates(image, boxes, combined, plan, None, decoder=_Exclusive(target, mask))
    revised = owner.refine(image, boxes, combined, plan=plan, selected=selected)
    if (not record.get('mask_valid') or not record.get('overlap_mask')
            or record.get('foreign_prompt_hits') or record.get('mask_conflict')):
        return original
    record['rf_additional_score'] = float(target.score)
    updated = (*revised[:3], [*original[3],record])
    pipeline_count('rf_unassigned_recovered')
    return (*updated,report) if len(original) > 4 else updated
