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
    yield from rotation.pairs(pool, ref, 0)
    if state.settings.get('rf_contact_roi_retry'):
        from .rf_contact_roi import search
        yield from search(state, row[3][index], pool, report)


def recover_local(workflow, image, bounds, original):
    from .rf_pair_recovery import _attempt
    state = getattr(image, '_rf_state', None)
    rerank = workflow.settings.get('rf_contact_rank')
    recovered = bool(original[3] and 'rf_recovered_score' in original[3][0])
    if (state is None or state.roi or state.seg_angle or not bounds or not original[3]
            or workflow.settings['mode'] != 'all' or (recovered and not rerank)
            or getattr(image, '_rf_detection_skipped', False)):
        return original
    limit = (workflow.config.data['sapiensid']['pose']['max_people_per_frame']
             if workflow.config else workflow.settings['rf_max_instances'])
    allowance = budget(image, workflow.settings)
    for index, owner in enumerate(original[3]):
        if owner.get('rf_roi'):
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
        if len(replaced) > 2 or len(retained)+2 > limit:
            continue
        report = dict(result='no_pair', owner=index, local_candidates=len(pool))
        options = candidates(state, original, index, pool, ref, report)
        from .rf_contact_rank import rank, preserves
        def quality(p):
            if not rerank:
                return p.rank
            return rank(p, original, replaced, workflow.settings, report, getattr(state, 'part_labels', None))
        from itertools import islice
        limited = islice(options, workflow.settings['max_mask_combinations'])
        safe = (p for p in limited if _safe(p, original, retained))
        if rerank and workflow.settings.get('rf_contact_mesh'):
            from heapq import nlargest
            from .rf_contact_mesh import choose
            ranked = nlargest(2, ((quality(p), p) for p in safe), key=lambda item: item[0])
            pair = choose(state, ranked, report) if ranked else None
        else:
            pair = max(safe, key=quality, default=None)
        if not pair:
            if 'views' in report:
                owner['rf_contact_check'] = report
            continue
        owner['rf_contact_check'] = report
        report.update(angle=pair.angle, support_iou=pair.iou, replaced=replaced)
        if allowance.remaining < 2:
            report['result'] = 'budget'
            return original
        boxes = [list(p.extent()) for p in pair.proposals]
        revised = _attempt(workflow, image, pair, boxes, allowance)
        if revised is None:
            report['result'] = 'unconfirmed'
            return original
        if workflow.settings.get('rf_contact_temporal'):
            from .rf_contact_temporal import loses_owner
            if loses_owner(original[3], revised[3], replaced):
                report['result'] = 'lost_temporal_segment'
                return original
        if rerank and not preserves(original, revised, replaced, workflow.settings):
            report['result'] = 'lost_original_support'
            return original
        report['result'] = 'recovered'
        return _merge(workflow, original, revised, retained, pair, report)
    return original
