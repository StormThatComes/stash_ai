"""Generate RF alternatives using independent anatomical prompts and a target SAM decode."""
import hashlib

import numpy as np

from .mask_cleanup import inside
from .refinement_budget import budget
from .rf_pose_risk import BONES


def target_points(xy, valid, limit):
    from .mask_candidates import spread_indices
    # Prefer distant, visible end points over the hips at a point of contact.
    indices = [k for k in (0, 5, 6, 15, 16, 9, 10) if valid[k]]
    if len(indices) < 3 or not any(k in indices for k in (5, 6)):
        indices.extend(k for k in (11, 12, 13, 14, 7, 8) if valid[k])
    return xy[spread_indices(xy, indices, limit)]


def protection(xy, valid, distance):
    """Preserve existing foreground only, never paint joints into empty space."""
    segments = [[xy[a].tolist(), xy[b].tolist()] for a, b in BONES
                if valid[a] and valid[b] and np.linalg.norm(xy[a]-xy[b]) < 14*distance]
    return dict(joints=xy[valid].tolist(), segments=segments, radius=max(2, round(.65*distance)))


def decode(workflow, image, raw, report):
    """Restrict the SAM difference to components containing a verified rival prompt."""
    import cv2
    own, rival = [np.asarray(report[k], np.float32) for k in ('own', 'rival')]
    keep, score = workflow.prompted(image, own, rival)
    report['decoder_calls'] = 1
    report['scores'] = [float(score)]
    if not workflow.settings['rf_negative_min_mask_score'] <= score <= 1:
        report['result'] = 'low_sam_score'
        return None
    if keep.shape != raw.shape or keep.dtype != bool:
        raise ValueError('Contact candidate requires a full-frame boolean SAM mask.')
    guard = report['guard']
    if (not inside(keep, own).all() or inside(keep, rival).any()
            or inside(keep, guard['joints']).mean() < .75):
        report['result'] = 'ambiguous_ownership'
        return None
    difference = (raw & ~keep).astype(np.uint8)
    radius = guard['radius']
    for point in guard['joints']:
        cv2.circle(difference, tuple(np.floor(point).astype(int)), radius, 0, -1)
    for a, b in guard['segments']:
        cv2.line(difference, tuple(np.floor(a).astype(int)), tuple(np.floor(b).astype(int)), 0, 2*radius)
    if not inside(difference, rival).all():
        report['result'] = 'protected_rival'
        return None
    _, components = cv2.connectedComponents(difference)
    x, y = np.floor(rival).astype(int).T
    remove = np.isin(components, components[y, x])
    report['removed_pixels'] = int(remove.sum())
    fraction = report['removed_fraction'] = report['removed_pixels'] / max(1, int(raw.sum()))
    # A large removal must be supported by SAM itself, without leaning on the skeleton guard.
    if not .005 <= fraction <= workflow.settings['rf_negative_max_removed_fraction'] or (
            fraction > .25 and not inside(keep, guard['joints']).all()):
        report['result'] = 'unsafe_area'
        return None
    result = raw & ~remove
    report['digest'] = hashlib.sha256(np.packbits(result)).hexdigest()
    return result


def generate(check, i, variant, support, reason, query, assess, positive, negative, record):
    state = check.state
    settings = state.settings
    trace = state.trace[state.indices[i]]
    xy = check.xy[i]
    valid = check.valid[i] & inside(support, xy)
    from .rf_mesh_audit import skipped
    if not len(check._support(i, support)[0]):
        skipped(state, check.bounds[i], 'insufficient torso or connected limb support')
        return None
    l, t, r, b = check.bounds[i]
    distance = max(3., .04*np.hypot(r-l, b-t))
    raw = variant[0]
    own = target_points(xy, valid, settings['max_prompt_points'])
    if len(own) < max(2, settings['min_prompt_points']):
        skipped(state, check.bounds[i], 'too few measured prompt points')
        return None
    reports = []
    options = []
    if (trace.get('contact_priority') not in ('observe', 'local')
            and settings.get('rf_contact_parts_candidates') and settings.get('rf_contact_parts')):
        from .rf_contact_parts import prompts
        parts = getattr(getattr(state, 'contact_source', state), 'part_labels', None)
        if parts is not None and trace.get('part_regions'):
            rival = prompts(support, parts, xy, valid, distance)
            if settings.get('rf_contact_parts_limb_check') and trace.get('extra_limb_regions'):
                from .rf_parts_limbs import extras
                # A rerank can change support between the signal and the decode.
                more = extras(support, parts, xy, valid)
                if more:
                    # Prefer the deepest component disjoint from all measured limbs.
                    # Never fuse unrelated component prompts across two people.
                    rival = np.asarray([more[0]['point']],np.float32)
            if len(rival):
                options.append(('parts', own, rival))
                # Conflicting distal prompts can bind SAM to both people. Retry once
                # with the central pose, keeping the same protection on every limb.
                core = [k for k in (0, 5, 6, 11, 12) if valid[k]][:settings['max_prompt_points']]
                if (len(rival) >= 2 and len(core) >= max(3, settings['min_prompt_points'])
                        and not np.array_equal(xy[core], own)):
                    options.append(('parts', xy[core], rival))
    options = [(source, pos, neg, None, None) for source, pos, neg in options]
    if settings.get('rf_contact_mesh_candidates') and settings.get('rf_contact_mesh'):
        from .rf_mesh_prompts import propose
        extra, surfaces = [], {}
        proposal = propose(check, i, support, distance, record, alternatives=len(options), extra=extra,
                           surfaces=surfaces)
        if proposal is not None:
            pos, neg, projected = proposal
            generation = record['rf_mesh_generation']
            options.insert(0, ('mesh', pos, neg, projected, generation.get('variant')))
            # Reserve the original Parts and mesh decodes, the ordinary paired
            # retry and any rotation search promised to the rest of the cue.
            spare = budget(state.image, settings).remaining - len(options) - max(2, generation['reserved_jobs'] - 1)
            for pos, neg, plane, names in extra[:max(0, spare)]:
                options.append(('mesh', pos, neg, plane, names))
    from .detection_phases import rf_generated
    accepted = []
    for source, own, rival, projected, variant_names in options:
        if source == 'parts' and accepted and accepted[-1][1]['source'] == source:
            continue
        report = dict(source=source, result='shared_retry_budget', query=query, rf_reason=reason,
                      before_pixels=int(raw.sum()), before_clean_pixels=int(support.sum()),
                      guard=protection(xy, valid, distance), own=own.tolist(), rival=rival.tolist())
        if variant_names:
            report['mesh_variant'] = variant_names
        reports.append(report)
        record['rf_contact_candidates'] = reports
        if not budget(state.image, settings).admit('rf_contact_' + source + '_candidate'):
            rf_generated(state.image, i, check.bounds[i], report, None)
            continue
        result = decode(state.workflow, state.image, raw, report)
        if result is None:
            rf_generated(state.image, i, check.bounds[i], report, None)
            continue
        revised = check.validate(i, variant, support, result, report, assess, positive, negative, record)
        if revised is None:
            rf_generated(state.image, i, check.bounds[i], report, result)
            continue
        if source == 'mesh':
            covered = projected & support
            retained = int((covered & revised[1][1]).sum()) / max(1, int(covered.sum()))
            report['mesh_retained'] = round(retained, 4)
            if retained < .9:
                report['result'] = 'lost_mesh_support'
                rf_generated(state.image, i, check.bounds[i], report, revised[1][1])
                continue
            if generation.get('expanded'):
                # Use the same native-resolution owner and exclusive peer for both comparisons.
                from .rf_mesh_anatomy import improves, measure
                planes = surfaces[tuple(variant_names or ())]
                peer = planes[1] if len(planes) == 2 else None
                before = (measure(support, planes[0], (xy, valid), peer) if variant_names
                          else generation['anatomy'])
                after = measure(revised[1][1], planes[0], (xy, valid), peer)
                report['anatomy_before'], report['anatomy_after'] = before, after
                if not improves(before, after):
                    report['result'] = 'no_anatomy_gain'
                    rf_generated(state.image, i, check.bounds[i], report, revised[1][1])
                    continue
        accepted.append((revised, report))
    if not accepted:
        return None
    # Prefer the result that excludes more of the independent rival prompts.
    # On a tie keep the stronger target decode, then the smaller change.
    prompts = np.unique(np.concatenate([option[2] for option in options]), axis=0)

    def rank(item):
        (_, assessment), report = item
        alignment = report.get('seam', {}).get('alignment', .5)
        quality = report['scores'][0] + .05 * (alignment - .5)
        return (-int(inside(assessment[1], prompts).sum()), quality, -report['removed_fraction'])

    revised, selected = max(accepted, key=rank)
    for candidate, report in accepted:
        if report is not selected:
            report['result'] = 'runner_up'
        rf_generated(state.image, i, check.bounds[i], report, candidate[1][1])
    record['rf_negative_check'] = selected
    revised[1][4]['rf_negative'] = dict(selected)
    return revised
