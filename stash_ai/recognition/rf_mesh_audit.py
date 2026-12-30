"""Reconcile contact fits with final masks and explain missing fits in Tune Detection."""
from types import SimpleNamespace

import numpy as np

from . import detection_phases as phases
from .refinement_budget import Budget, budget
from .rf_contact_priority import priority, sensitive
from .rf_mesh_anatomy import measure, describe
from .rf_mesh_quality import SEGMENTS


def skipped(state, box, reason, *, budget_blocked=False):
    """Keep the first specific reason even if a later ordinary SAM fallback also failed."""
    state = getattr(state, 'contact_source', state)
    if not state.settings.get('rf_contact_mesh') or phases.active(state.image) is None or hasattr(state, 'mesh_allowance'):
        return
    if not hasattr(state, 'mesh_skips'):
        state.mesh_skips = {}
    key = tuple(box)
    if budget_blocked or key not in state.mesh_skips:
        state.mesh_skips[key] = reason, budget(state.image, state.settings).remaining


def _mask(image, record):
    from .person_geometry import unpack_mask
    if not record.get('mask_valid') or not record.get('overlap_mask') or record.get('mask_conflict'):
        return None
    x, y, r, b = record['bounds']
    plane = np.zeros(image.size[::-1], bool)
    plane[y:b, x:r] = unpack_mask(record['overlap_mask'], r-x, b-y)
    return plane


def _reason(state, record, box):
    settings = state.settings
    trace = record.get('rf_pose', {})
    pair = record.get('rf_contact_check', {})
    reasons = []
    remaining = budget(state.image, settings).remaining
    issue = getattr(state, 'mesh_skips', {}).get(box)
    if issue:
        reason, remaining = issue
        reasons.append(reason)
    elif record.get('reason') == 'no_overlap':
        reasons.append('outside overlap mode')
    elif 'rf_seed' in record:
        reasons.append('geometric seed only')
    elif trace.get('contact_priority') in ('observe', 'local') and not sensitive(settings):
        reasons.append('strict trigger, contact priority=' + trace['contact_priority'])
    elif not settings.get('rf_negative_enabled'):
        reasons.append('Negative Mask disabled')
    elif not settings.get('rf_contact_mesh_candidates'):
        reasons.append('mesh candidates disabled')
    elif not trace.get('contact_signals'):
        reasons.append('no contact signals')
    else:
        reasons.append(record.get('rf_negative_skip') or record.get('reason') or 'no eligible RF proposal')
    if trace.get('contact_signals'):
        reasons.append(', '.join(trace['contact_signals']))
    if box in getattr(state, 'mesh_boxes', ()):
        reasons.append('ambiguous box match')
    elif hasattr(state, 'mesh_fit'):
        reasons.append('another group already fitted')
    if pair.get('mesh_rank_skip'):
        reasons.append('RF ranking has a clear winner')
    elif pair.get('mesh') == 'budget' and not issue:
        remaining = pair['remaining_jobs']
        reasons.append(f"pair needs {pair['required_jobs']} jobs, {pair['reserved_jobs']} reserved")
    elif not pair.get('mesh') and settings.get('rf_contact_recovery') and settings.get('rf_contact_rank'):
        reasons.append('no competing close RF pairs')
    return ' | '.join(reasons) + f' | jobs left={remaining}'


def _show(image, index, box, mask, plane, xy, summary):
    gaps = [xy[list(SEGMENTS[j])] for j in summary.get('gaps', ())]
    phases.mesh_note(image, index, box, describe(summary), mask=mask, plane=plane, gaps=gaps)


def _target(state, row, valid):
    """Audit the highest priority suspect after production jobs, without reordering them."""
    from .rf_pose_risk import unsupported
    from .rf_single_box import signals
    options = []
    for i, record in enumerate(row[3]):
        if (not record.get('mask_valid') or not record.get('overlap_mask') or record.get('mask_conflict')
                or record.get('rf_mesh_generation') or 'rf_seed' in record):
            continue
        trace = record.get('rf_pose', {})
        if trace.get('contact_signals'):
            options.append((priority(trace), i))
        elif not hasattr(state, 'contact_points') and hasattr(state, 'pool'):
            # With all signal generators off, inspect only the finished mask.
            # Do not expose new triggers to the ordinary RF and SAM retries.
            mask = _mask(state.image, record)
            fraction = unsupported(mask, np.rint(row[0][i]), valid[i])
            if (fraction or 0.) >= .2 or signals(state, record['detector_bounds'])[0] == 'extra_head':
                options.append((1, i))
    if options:
        return max(options, key=lambda item: item[0])[1]


def _probe(state, row, i, valid, mask, *, preview):
    from .rf_contact_mesh import evidence
    record = row[3][i]
    box = record['detector_bounds']
    probe = state
    if preview:
        # Never evict the cue's one real group. One isolated person can cost at most
        # a fit, FOV, an RGB check, a comparison and a joint correction.
        probe = SimpleNamespace(image=state.image, size=state.image.size, workflow=state.workflow, settings=state.settings,
                                mesh_allowance=Budget(None, dict(max_retry_jobs_per_cue=5), preview=True))
        for key in ('part_labels', 'rtmo_rgb', 'rtmo_views', 'contact_window'):
            if hasattr(state, key):
                setattr(probe, key, getattr(state, key))
    report = {}
    poses = [(row[0][i], valid[i])]
    fit = evidence(probe, [box], report, poses=poses, confidence=[row[1][i]],
                   masks=[mask] if mask is not None else None,
                   suspect=not preview or bool(record.get('rf_pose', {}).get('contact_signals')))
    if preview:
        if report['mesh'] == 'insufficient_pose':
            phases.mesh_note(state.image, i, box, 'ANNY requires a measured torso', skipped=True)
            return
        plane = fit[0] if fit else None
        _show(state.image, i, box, mask, plane, poses[0][0], measure(mask, plane, poses[0]))
    else:
        record['rf_mesh_check'] = report


def finish(workflow, image, state, row, bypass):
    """Run after all production corrections. Keep extra visual fits out of the result."""
    settings = workflow.settings
    history = phases.active(image)
    live = history is not None and not history.samples_only and not history.omitted
    always = live and settings.get('rf_contact_mesh_preview') == 'always'
    if not settings.get('rf_contact_mesh'):
        if always:
            phases.mesh_note(image, None, None, 'rf_contact_mesh disabled', skipped=True)
        return
    if not live and not sensitive(settings) and not hasattr(state, 'mesh_fit'):
        return
    if bypass or len(row) < 4 or not row[3]:
        if live:
            cause = bypass['reason'] if bypass else 'no people'
            phases.mesh_note(image, None, None, cause, skipped=True)
        return
    if state is None:
        # A non-overlapping detection in overlap-only mode still has a box
        # and a pose for visual inspection. Never bypass RF frame limits.
        if not live:
            return
        state = SimpleNamespace(image=image, workflow=workflow, settings=settings)
        for record in row[3]:
            skipped(state, record['detector_bounds'], 'outside overlap mode')
    from .prompt_recovery import eligible
    records = row[3]
    valid = eligible(*row[:3], [r['bounds'] for r in records], settings)[0]
    if sensitive(settings) and not hasattr(state, 'mesh_fit'):
        i = _target(state, row, valid)
        if i is not None:
            _probe(state, row, i, valid, _mask(image, records[i]), preview=False)
    if not live and not hasattr(state, 'mesh_fit'):
        return
    fitted = getattr(state, 'mesh_boxes', ())
    boxes = [tuple(r['detector_bounds']) for r in records]
    unavailable = None
    for i, (box, record) in enumerate(zip(boxes, records, strict=True)):
        if fitted.count(box) == boxes.count(box) == 1:
            slot = fitted.index(box)
            planes = state.mesh_fit[1]
            mask = _mask(image, record)
            plane = planes[slot] if planes else None
            rival = planes[1-slot] if planes and len(planes) == 2 else None
            summary = measure(mask, plane, (row[0][i], valid[i]), rival)
            record['rf_mesh_anatomy'] = summary
            if live:
                _show(image, i, box, mask, plane, row[0][i], summary)
        elif live:
            phases.mesh_note(image, i, box, _reason(state, record, box), skipped=True)
            if always and not history.omitted:
                history.mesh_preview = i
                try:
                    if unavailable is None:
                        try:
                            _probe(state, row, i, valid, _mask(image, record), preview=True)
                        except (ImportError, OSError, ValueError, RuntimeError) as error:
                            # A preview-only backend failure must leave the completed detection usable.
                            unavailable = f'{type(error).__name__} {str(error)[:200]}'
                    if unavailable:
                        phases.mesh_note(image, i, box, unavailable, skipped=True)
                finally:
                    history.mesh_preview = None
