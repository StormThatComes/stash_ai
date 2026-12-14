"""Audit RF proposal ownership through validation and masked quality measurement."""
from .profiling import pipeline_count


def alternative(state, index, target, positive, record):
    """Retry one distinct existing proposal for an isolated, strongly supported box."""
    from .rf_workflow import isolated_mask_policy
    from .rf_instances import match
    from .mask_cleanup import inside
    if (len(state.bounds) != 1 or len(positive) < 2 or 'rf_seed' in record
            or not isolated_mask_policy(getattr(state.workflow, 'config', None))):
        return None
    pool = [p for p in state.pool if p.query != target.query and p.score >= state.settings['min_mask_score']
            and inside(p.mask,positive).all()]
    if not pool:
        return None
    matches, _ = match(state.bounds, pool, state.settings)
    return matches.get(index)


def trace(details, foreground, kim):
    pose = details['rf_pose']
    retry = pose.get('local_retry') or {}
    target = pose.get('query')
    chosen = details.get('mask_instance')
    if details.get('mask_conflict'):
        stage = 'owner_conflict'
    elif not details.get('mask_valid'):
        stage = 'validation' if target is not None or retry.get('result')=='matched' else 'no_valid_proposal'
    elif foreground is None:
        stage = 'foreground_unavailable'
    elif kim is None:
        stage = 'kim_disabled'
    elif kim.get('status')!='measured':
        stage = 'kim_unavailable'
    else:
        stage = 'measured'
    pipeline_count('rf_quality_'+stage)
    return dict(stage=stage, reason=details.get('reason'), matched=target is not None,
                fallback=bool(details.get('rf_sam')), replacement=target is not None and
                chosen is not None and chosen!=target, mask_valid=bool(details.get('mask_valid')),
                foreground=foreground is not None, attempts=details.get('mask_attempts',0),
                first_rejection=pose.get('first_rejection'))
