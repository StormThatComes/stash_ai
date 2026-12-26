"""Re-estimate two independent people, retaining the detector result on failure."""
from contextlib import nullcontext

import numpy as np

from . import rf_seg_rotation as rotation
from .mask_cleanup import inside
from .profiling import pipeline_count
from .refinement_budget import budget
from .rf_frame_limits import capacity


def supported(prediction, proposals, settings):
    """Both skeletons need exclusive measured torso support, even after dedup."""
    from .prompt_recovery import eligible
    from .pose_refinement import CORE, overlaps
    records = prediction[3]
    if len(records) != 2 or not all(r.get('mask_valid') and
                                    'rf_seed' not in r and 'rf_roi' not in r for r in records):
        return False
    if overlaps(*[r['bounds'] for r in records], 0) and not all(r.get('separated') for r in records):
        return False
    valid = eligible(*prediction[:3], [r['bounds'] for r in records], settings)[0]
    for i, proposal in enumerate(proposals):
        if records[i].get('mask_instance') != proposal.query:
            return False
        xy = prediction[0][i]
        trusted = valid[i] & inside(proposal.mask, xy) & ~inside(proposals[1-i].mask, xy)
        ks = [j for j in CORE if trusted[j]]
        if (sum(j >= 5 for j in ks) < 2
                or np.linalg.norm(np.ptp(xy[ks], axis=0)) < 3):
            return False
    return True


def _attempt(workflow, image, pair, boxes, allowance):
    from .rf_instances import match
    from .prompt_recovery import faces_for
    matches, _ = match(boxes, pair.proposals, workflow.settings, faces_for(image))
    if any(matches.get(i) is not p for i, p in enumerate(pair.proposals)):
        return None
    if not allowance.admit('rf_pair_pose', 2):
        return None
    row = trial(workflow, image, boxes, allowance, pair)
    if supported(row, pair.proposals, workflow.settings):
        return row


def trial(workflow, image, boxes, allowance, pair=None):
    from .rf_workflow import Frame
    original = getattr(image, '_rf_state', None)
    previous = workflow.refined.previous_cue
    retry = Frame(workflow, image, boxes)
    if pair:
        retry.initial_pool = list(pair.proposals)
        retry.seg_angle = pair.angle
    elif original is not None and not original.roi:
        retry.initial_pool = original.pool
    retry.retry_budget = allowance
    if original is not None:
        # The source pixels are identical across trials. Share expensive
        # auxiliary predictions but never share masks, traces or assignments.
        retry.contact_source = getattr(original, 'contact_source', original)
    image._rf_state = retry
    try:
        # Keep the second estimate isolated from temporal prompts of the original.
        workflow.refined.previous_cue = None
        from .pose_deduplication_audit import active, capture
        # The outer audit describes the detector batch and has already been published.
        with capture(image) if active(image) else nullcontext():
            return workflow.pipeline.predict_many([(image, boxes)])[0]
    finally:
        workflow.refined.previous_cue = previous
        if original is None:
            del image._rf_state
        else:
            image._rf_state = original


def recover(workflow, image, bounds, original):
    from .rf_workflow import extract
    settings = workflow.settings
    if (len(bounds) > 1 or settings['mode'] != 'all' or getattr(image, '_rf_detection_skipped', False)
            or settings['rf_max_instances'] > capacity(image.size)):
        return original
    if workflow.config and workflow.config.data['sapiensid']['pose']['max_people_per_frame'] < 2:
        return original
    allowance = budget(image, settings)
    state = getattr(image, '_rf_state', None)
    if state is not None and not state.roi:
        pool = state.pool
    elif allowance.remaining >= 3 and allowance.admit('rf_pair_search'):
        pool = extract(workflow, image, None)
        from . import detection_phases as phases
        phases.rf_pool(image, 0, pool, {p.query for p in pool}, description='pair search')
    else:
        return original
    ref = rotation.reference(pool, settings)
    if ref is None:
        return original
    support, minimum = ref
    # Ignore bystanders outside the detector box. A single ordinary silhouette
    # alone is never a reason to run three additional segmentation passes.
    if bounds:
        l, t, r, b = bounds[0]
        if support[t:b, l:r].sum() < settings['rf_min_coverage'] * support.sum():
            return original
    signal = state and state.trace[0].get('merged_signal')
    if not signal and sum(p.mask.sum() >= minimum for p in pool) < 2:
        return original
    report = dict(source_boxes=len(bounds), result='no_pair')
    def retain():
        if original[3]:
            original[3][0].update(rf_pair_retry=report, retry_budget=dict(
                remaining=allowance.remaining, used=dict(allowance.used), skipped=dict(allowance.skipped)))
        return original

    pair = max(rotation.pairs(pool, ref, 0), key=lambda p: p.rank, default=None)
    if not pair and settings['rf_seg_rotation_retry']:
        pair = rotation.search(workflow, image, ref, report, reserve=2)
    if not pair:
        return retain()
    boxes = [list(p.extent()) for p in pair.proposals]
    report.update(angle=pair.angle, support_iou=pair.iou, boxes=boxes)
    row = _attempt(workflow, image, pair, boxes, allowance)
    if row is None:
        report['result'] = 'unconfirmed'
        return retain()
    pipeline_count('rf_pair_recovered')
    if (settings.get('rf_single_box_risk') or settings.get('rf_partial_pair_torso')):
        from .rf_pose_risk import check_recovered
        check_recovered(row[3])
    report['result'] = 'recovered'
    for record, proposal in zip(row[3], pair.proposals, strict=True):
        record['rf_pair_retry'] = report
        record['rf_recovered_score'] = float(proposal.score)
    return row
