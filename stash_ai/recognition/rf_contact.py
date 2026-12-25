"""One bounded, cue-local split without changing unrelated people."""
import numpy as np

from . import rf_seg_rotation as rotation
from .refinement_budget import budget
from .rf_instances import iou


def sources(settings, bounds, scores, records):
    """Keep segmentation confidence for the new pair and original detector scores elsewhere."""
    if (not settings['refinement'].get('rf_contact_recovery')
            or not 2 <= len(records) <= settings['max_people_per_frame']):
        raise ValueError('Unexpected RF local pair.')
    mapped, values, used = [], [], set()
    for i, record in enumerate(records):
        if i < 2:
            score = record.get('rf_local_score', -1)
            if not 0 <= score <= 1:
                raise ValueError('Invalid local pair confidence.')
            mapped.append(record['detector_bounds'])
            values.append(score)
        else:
            index = record.get('rf_original_index')
            if type(index) is not int or index in used or not 0 <= index < len(bounds):
                raise ValueError('Invalid RF bystander reference.')
            used.add(index)
            mapped.append(bounds[index])
            values.append(scores[index])
    return mapped, values


def _merge(workflow, original, revised, retained, pair, report):
    records = revised[3]
    for record, proposal in zip(records, pair.proposals, strict=True):
        if pair.roi:
            record['rf_contact_roi'] = pair.roi
        record.update(rf_local_score=float(proposal.score), rf_contact_check=report)
    src = original[4]['kept_indices'] if len(original) > 4 else range(len(original[3]))
    all_records = records + [dict(original[3][i], rf_original_index=int(src[i])) for i in retained]

    def join(a, b):
        return np.concatenate((b, a[retained]), axis=0)

    quality = None if revised[2] is None else {
        k: join(original[2][k], value) for k, value in revised[2].items()}
    output = (join(original[0], revised[0]), join(original[1], revised[1]), quality, all_records)
    if len(original) == 4:
        return output
    # Rebuild audit indices in the accepted order. Never suppress a bystander in a local trial.
    from .pose_deduplication import select
    boxes = [r['detector_bounds'] for r in all_records]
    checked = select(boxes, output[:3], workflow.pipeline.settings, audit='audit' in original[4],
                     independent={0, 1})
    if len(checked['kept_indices']) != len(boxes):
        report['result'] = 'duplicate'
        return original
    return (*output, checked)


def local_pool(state, box):
    left, top, right, bottom = box
    return [p for p in state.pool if p.score >= state.settings['min_mask_score']
            and p.mask[top:bottom, left:right].sum() >= state.settings['rf_min_coverage'] * p.mask.sum()]


def _group(row, index, mask):
    """At most one unresolved co-detection can be subsumed in the same split."""
    retained = []
    replaced = [index]
    for j, r in enumerate(row[3]):
        if index == j:
            continue
        x, y, b, d = r['detector_bounds']
        overlap = mask[y:d, x:b].sum() / max(1, (b-x)*(d-y))
        if not r.get('mask_valid') and overlap > .35:
            replaced.append(j)
        else:
            retained.append(j)
    return replaced, retained


def _safe(pair, row, retained):
    from .person_geometry import unpack_mask
    for j in retained:
        r = row[3][j]
        for p in pair.proposals:
            if iou(r['detector_bounds'], p.extent()) > .55:
                return False
            if r.get('mask_valid') and r.get('overlap_mask'):
                x, y, b, d = r['bounds']
                other = unpack_mask(r['overlap_mask'], b-x, d-y)
                if (other & p.mask[y:d, x:b]).sum() > .1 * min(other.sum(), p.mask.sum()):
                    return False
    return True


def candidates(state, row, index, pool, ref, report):
    emitted = 0
    for option in rotation.pairs(pool, ref, 0):
        emitted += 1
        yield option
    # Extra static candidates must never open a new rotation search.
    if emitted < state.settings.get('max_mask_combinations', 256) and state.settings.get('rf_contact_roi_retry'):
        from .rf_contact_roi import search
        yield from search(state, row[3][index], pool, report)


def _shortlist(state, options, original, replaced, retained, report):
    from heapq import nlargest
    from itertools import islice
    from .rf_contact_rank import rank

    settings = state.settings
    limit = settings['max_mask_combinations']
    limited = islice(options, min(4096, 2 * limit))
    safe = islice((p for p in limited if _safe(p, original, retained)), limit)
    if not settings.get('rf_contact_rank'):
        return nlargest(1, safe, key=lambda p: p.rank)

    def evaluate(pair):
        score = rank(pair, original, replaced, settings, report, getattr(state, 'part_labels', None))
        return score, pair

    # Store only two full-resolution pairs across all angles.
    ranked = nlargest(2, map(evaluate, safe), key=lambda item: item[0])
    if len(ranked) == 2 and settings.get('rf_contact_mesh'):
        from .rf_contact_mesh import choose
        from .rf_mesh_review import enabled
        context = dict(original=original, replaced=replaced) if enabled(settings) else {}
        if choose(state, ranked, report, **context) is ranked[1][1]:
            ranked.reverse()
    return [p for _, p in ranked]


def _verify(workflow, original, revised, replaced, report):
    from .rf_contact_rank import preserves, improves
    if revised is None:
        return 'unconfirmed'
    if workflow.settings.get('rf_contact_temporal'):
        from .rf_contact_temporal import loses_owner
        if loses_owner(original[3], revised[3], replaced):
            return 'lost_temporal_segment'
    if workflow.settings.get('rf_contact_rank'):
        if not preserves(original, revised, replaced, workflow.settings, report):
            return 'lost_original_support'
        if not improves(original, revised, replaced, workflow.settings, report):
            return 'no_joint_gain'
    return 'recovered'


def recover_local(workflow, image, bounds, original):
    from .rf_pair_recovery import _attempt
    state = getattr(image, '_rf_state', None)
    rerank = workflow.settings.get('rf_contact_rank')
    if len(original) < 4 or not original[3]:
        return original
    recovered = 'rf_recovered_score' in original[3][0]
    if (state is None or state.roi or state.seg_angle or not bounds
            or workflow.settings['mode'] != 'all' or (recovered and not rerank)
            or getattr(image, '_rf_detection_skipped', False)):
        return original
    limit = (workflow.config.data['sapiensid']['pose']['max_people_per_frame']
             if workflow.config else workflow.settings['rf_max_instances'])
    allowance = budget(image, workflow.settings)
    if workflow.settings.get('rf_contact_roi_retry') and workflow.settings.get('rf_local_retry'):
        from .rf_rejected_pair import recover
        rescued = recover(state,original,limit)
        if rescued is not None:
            return rescued
    # A peripheral spectator must not spend all the crop retries before
    # a large merged foreground. Keep the original order in the result.
    owners = enumerate(original[3])
    if workflow.settings.get('rf_contact_roi_retry'):
        from .rf_contact_priority import priority
        owners = sorted(owners, key=lambda item: (-priority(item[1].get('rf_pose',{})),
                                                    -(item[1].get('mask_pixels') or 0)))
    for index, owner in owners:
        if owner.get('rf_roi'):
            continue
        if owner.get('rf_pose',{}).get('contact_priority')=='observe':
            continue
        suspect = owner.get('rf_pose', {}).get('contact_signals')
        if recovered and (not suspect or len(original[3]) != 2):
            continue
        box = bounds[0] if recovered and len(bounds) == 1 else owner['detector_bounds']
        pool = local_pool(state, box)
        ref = rotation.reference(pool, workflow.settings)
        if ref is None or (len(pool) < 2 and not workflow.settings.get('rf_contact_roi_retry')):
            continue
        replaced, retained = _group(original, index, ref[0])
        if rerank and suspect and len(original[3]) == 2:
            other = original[3][1-index]
            if recovered or iou(box, other['detector_bounds']) >= .15:
                replaced, retained = [index, 1-index], []
        report = dict(result='no_pair', owner=index, local_candidates=len(pool),
                      people=len(original[3]), signals=suspect or [], remaining=allowance.remaining)
        if 'contact_reserved_jobs' in owner.get('rf_pose', {}):
            report['reserved'] = owner['rf_pose']['contact_reserved_jobs']
        if suspect:
            owner['rf_contact_check'] = report
        if len(replaced) > 2 or len(retained)+2 > limit:
            report['result'] = 'ambiguous_group' if len(replaced) > 2 else 'person_limit'
            continue
        options = candidates(state, original, index, pool, ref, report)
        shortlist = _shortlist(state, options, original, replaced, retained, report)
        report['remaining'] = allowance.remaining
        if not shortlist:
            if report.get('limited'):
                report['result'] = 'budget'
            if 'views' in report:
                owner['rf_contact_check'] = report
            continue
        owner['rf_contact_check'] = report
        from . import detection_phases as phases
        from .contact_measurements import fingerprint, timed_trial
        from .profiling import pipeline_timing, pipeline_count
        attempted = set()
        for slot, pair in enumerate(shortlist):
            if len(shortlist) > 1:
                key = fingerprint(pair)
                if key in attempted:
                    report['duplicate_inputs'] = report.get('duplicate_inputs',0)+1
                    pipeline_count('rf_contact_duplicate_trial')
                    continue
                attempted.add(key)
            if allowance.remaining < 2:
                report['result'] = 'budget'
                return original
            report.update(angle=pair.angle, support_iou=pair.iou, replaced=replaced, selected_roi=pair.roi)
            boxes = [list(p.extent()) for p in pair.proposals]
            if phases.active(image) is not None:
                phases.rf_pool(image, pair.angle, pair.proposals, {p.query for p in pair.proposals},
                               description='contact pair for pose verification')
            # A trial shares the cue budget with pose rotations, SAM and other
            # refinements. Keep the runner-up's two initial poses affordable.
            held = 2 if slot == 0 and len(shortlist) > 1 and allowance.remaining >= 4 else 0
            allowance.remaining -= held
            try:
                with timed_trial(replaced,pair.angle), pipeline_timing('rf_contact_pose_trial'):
                    revised = _attempt(workflow, image, pair, boxes, allowance)
            finally:
                allowance.remaining += held
            report['remaining'] = allowance.remaining
            report['result'] = _verify(workflow, original, revised, replaced, report)
            report.setdefault('attempts', []).append(dict(angle=pair.angle, result=report['result'],
                owners=list(replaced), previous=[bool(original[3][i].get('mask_valid')) for i in replaced],
                proposed=[bool(r.get('mask_valid')) for r in revised[3]] if revised is not None else None))
            if report['result'] == 'recovered':
                return _merge(workflow, original, revised, retained, pair, report)
        return original
    return original
