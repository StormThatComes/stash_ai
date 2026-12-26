"""One bounded retry from the RF-XL person logits of the original frame."""
import math

from .rf_instances import iou
from .rf_frame_limits import capacity


def threshold(pose):
    settings = pose.get('refinement', {})
    value = settings.get('rf_detector_retry_score', 0)
    if (pose.get('detector') == 'rfdetr_xl' and settings.get('enabled')
            and settings.get('rf_mask_first') and settings.get('mode') == 'all'
            and pose['max_people_per_frame'] >= 2 and 0 < value < pose['score_threshold']):
        return value


def candidates(pose, size, boxes, scores, selected, bounds):
    floor = threshold(pose)
    local = len(selected) > 1 and pose.get('refinement', {}).get('rf_contact_recovery')
    if not floor or (len(selected) > 1 and not local):
        return None
    options = [(bounds[0], float(scores[selected[0]]))] if selected else []
    for i in sorted(range(len(scores)), key=lambda i: -float(scores[i])):
        if not floor < scores[i] <= pose['score_threshold']:
            continue
        l, t, r, b = boxes[i]
        box = [max(0, math.floor(l)), max(0, math.floor(t)),
               min(size[0], math.ceil(r)), min(size[1], math.ceil(b))]
        if box[0] < box[2] and box[1] < box[3]:
            options.append((box, float(scores[i])))
    if local:
        # Keep a bounded list of crop hints. They never become detector outputs.
        from .rf_retry_review import shortlist
        weak = options[1:]
        return [weak[i] for i in shortlist(size, bounds, weak)] or None
    # Keep an existing high-confidence box. With no primary, try the
    # strongest overlapping pair. Never promote isolated weak detections.
    for i, first in enumerate(options):
        if selected and i:
            break
        for other in options[i+1:]:
            if .03 <= iou(first[0], other[0]) < .8:
                return first, other


def confirmed(row, settings):
    from .mask_cleanup import inside
    from .person_geometry import unpack_mask
    from .prompt_recovery import eligible
    import numpy as np
    records = row[3]
    if len(records) != 2 or not all(r.get('separated') and r.get('mask_valid')
                                    and r.get('overlap_mask') and 'rf_seed' not in r for r in records):
        return False
    valid = eligible(*row[:3], [r['bounds'] for r in records], settings)[0]
    masks = []
    for r in records:
        x, y, b, d = r['bounds']
        masks.append((unpack_mask(r['overlap_mask'], b-x, d-y), [x, y]))
    for i, xy in enumerate(row[0]):
        own, other = (inside(m, xy-offset) for m, offset in (masks[i], masks[1-i]))
        ids = [k for k in (5, 6, 11, 12) if valid[i, k] and own[k] and not other[k]]
        if len(ids) < 2 or np.linalg.norm(np.ptp(xy[ids], axis=0)) < 3:
            return False
    return True


def retry(workflow, image, bounds, original):
    from .refinement_budget import budget
    from .rf_pair_recovery import trial
    pair = getattr(image, '_rf_detector_candidates', None)
    if (not pair or len(bounds) > 1 or len(original[3]) >= 2
            or workflow.settings['rf_max_instances'] > capacity(image.size)):
        return original
    from . import detection_phases as phases
    phases.rf_trial(image, pair)
    boxes, scores = zip(*pair)
    allowance = budget(image, workflow.settings)
    state = getattr(image, '_rf_state', None)
    jobs = 2 if state is not None and not state.roi else 3
    if not allowance.admit('rf_detector_trial', jobs):
        return original
    row = trial(workflow, image, list(boxes), allowance)
    report = dict(boxes=list(boxes), scores=list(scores), result='unconfirmed')
    accepted = confirmed(row, workflow.settings)
    if accepted and original[3]:
        from .rf_contact_rank import preserves
        from .prompt_recovery import eligible
        for key, candidate in (('before', original), ('after', row)):
            valid = eligible(*candidate[:3], [r['bounds'] for r in candidate[3]], workflow.settings)[0]
            report[key] = [int(points.sum()) for points in valid]
        if not preserves(original, row, [0], workflow.settings):
            accepted = False
            report['result'] = 'owner_support_lost'
        elif report['before'][0] - report['after'][0] >= 3:
            accepted = False
            report['result'] = 'primary_joints_lost'
    if not accepted:
        if original[3]:
            original[3][0]['rf_detector_retry'] = report
            original[3][0]['retry_budget'] = dict(remaining=allowance.remaining,
                                                   used=dict(allowance.used), skipped=dict(allowance.skipped))
        return original
    if (workflow.settings.get('rf_single_box_risk') or workflow.settings.get('rf_partial_pair_torso')):
        from .rf_pose_risk import check_recovered
        check_recovered(row[3])
    report['result'] = 'recovered'
    for record, score in zip(row[3], scores, strict=True):
        record.update(rf_detector_retry=report, rf_recovered_score=score)
    return row
