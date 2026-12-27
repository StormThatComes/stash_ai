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
    trial, head_angle = remeasure_head(state, mask, boxes[-1], trial)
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
    if head_angle is not None:
        record['rf_pose']['remeasured_head_roll'] = head_angle
    selected = owner.candidates(image, boxes, combined, plan, None, decoder=_Exclusive(target, mask))
    revised = owner.refine(image, boxes, combined, plan=plan, selected=selected)
    if (not record.get('mask_valid') or not record.get('overlap_mask')
            or record.get('foreign_prompt_hits') or record.get('mask_conflict')):
        return original
    record['rf_additional_score'] = float(target.score)
    updated = (*revised[:3], [*original[3],record])
    pipeline_count('rf_unassigned_recovered')
    return (*updated,report) if len(original) > 4 else updated


def remeasure_head(state, mask, box, original):
    """Retry a rolled, uniquely enclosed head. Keep the original measured torso."""
    import math
    from .face_pose_points import head_match
    from .person_association import head_error_limit
    from .rf_rotation import rotated

    s = state.settings
    unchanged = original, None
    if s.get('rf_rotation') not in ('adaptive', 'targeted'):
        return unchanged
    faces = faces_for(state.image)
    if not faces or not eligible(*original, [box], s)[0][0,:3].all():
        return unchanged
    head = original[0][0,:3]
    if not inside(mask, head).all():
        return unchanged
    choices = []
    for face in faces:
        x,y,w,h = face.box
        if w > 0 and h > 0 and ((head >= [x,y]) & (head < [x+w,y+h])).all():
            choices.append(face)
    if len(choices) != 1:
        return unchanged
    face, = choices
    landmarks = np.asarray(face.landmarks, dtype=float)
    if (landmarks.shape != (5,2) or not np.isfinite(landmarks).all()
            or not inside(mask, landmarks).all()):
        return unchanged
    dx,dy = landmarks[1]-landmarks[0]
    if abs(dy) <= abs(dx) or abs(dy) < 1:
        return unchanged
    limit = head_error_limit(state.workflow.config)
    before, error, _ = head_match(face, dict(enumerate(head)), limit)
    if error is None or before:
        return unchanged
    if not budget(state.image, s).admit('rf_unassigned_head'):
        return unchanged
    angle = round(math.degrees(math.atan2(dy,dx)))
    with state.image.convert('RGB') as view:
        with Image.fromarray(~mask) as padding:
            view.paste('white', mask=padding)
        measured = rotated(state.workflow.refined.pose, view, box, angle)
    new = measured[0][0,:3]
    if not eligible(*measured, [box], s)[0][0,:3].all() or not inside(mask, new).all():
        return unchanged
    after, _, independent = head_match(face, dict(enumerate(new)), limit)
    if len(after) != 3 or not independent:
        return unchanged
    xy, scores, meta = original
    result = xy.copy(), scores.copy(), {k:v.copy() for k,v in meta.items()}
    for previous, trial in zip(result[:2], measured[:2]):
        previous[0,:3] = trial[0,:3]
    for k, array in result[2].items():
        array[0,:3] = measured[2][k][0,:3]
    pipeline_count('rf_unassigned_head_remeasured')
    return result, angle
