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
    elif details.get('reason') in ('foreign_core_in_mask','shared_mask_pixels','negative_prompt_in_mask'):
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
    ranking = pose.get('ranking') or {}
    sam = details.get('rf_fallback') or {}
    retained = bool(details.get('mask_valid') and chosen is not None
                    and chosen == ranking.get('selected') and not details.get('rf_sam')
                    and not details.get('rf_roi')) if ranking else None
    return dict(stage=stage, reason=details.get('reason'), matched=target is not None,
                ranking=ranking, ranked_retained=retained, rerank_skip=pose.get('rerank_skip'),
                sam_reason=sam.get('reason'), sam_score=sam.get('score'), sam_checked=bool(sam),
                fallback=bool(details.get('rf_sam')), replacement=target is not None and
                chosen is not None and chosen!=target, mask_valid=bool(details.get('mask_valid')),
                foreground=foreground is not None, attempts=details.get('mask_attempts',0),
                recovery_check=pose.get('recovery_check') or details.get('recovery_check'),
                kim_retry_skip=pose.get('kim_retry_skip'), mask_score=details.get('mask_score'), first_rejection=pose.get('first_rejection'))


def retry_weak(state, index, positive, record, check):
    """Try a fresh local mask once. The caller must run the full validator again."""
    from . import rf_instances
    from .refinement_budget import budget
    from .rf_workflow import isolated_mask_policy, extract
    from .mask_cleanup import inside
    from .profiling import pipeline_timing
    policy = isolated_mask_policy(getattr(state.workflow, 'config', None))
    trace = state.trace[index]
    if (not policy or len(state.bounds) not in (1, 2) or 'local_retry' in trace or 'rf_seed' in record
            or 'face_prompt' in record or record.get('temporal_prompts') or not check['foreign_clear']
            or check['own'] < 2 or check['regions'] < 2 or not len(positive)):
        return None
    peer = None
    if len(state.bounds) == 2:
        import numpy as np
        other = 1 - index
        peer = state.matches.get(other)
        support = getattr(state, 'weak_support', {})
        if (peer is None or peer.score < state.settings['min_mask_score']
                or set(support) != {0,1} or not check.get('independent')
                or state.trace[other].get('local_retry', {}).get('kind') == 'weak_mask'
                or record.get('mask_conflict') or trace.get('merged_signal')):
            return None
        own, _ = support[index]
        rival, protected = support[other]
        if (any(len(pts) < 2 or np.ptp(pts, axis=0).max() < 4 for pts in (own, rival))
                or not inside(peer.mask, rival).all() or inside(peer.mask, own).any()
                or inside(peer.mask, positive).any()):
            return None
    l, t, r, b = state.bounds[index]
    if min(r-l, b-t) < policy[1]:
        return None
    roi = rf_instances.roi_for([state.bounds[index]], state.size, state.settings['rf_roi_padding'])
    if roi == [0, 0, *state.size] or (peer is not None and roi == getattr(state, "roi", None)):
        return None
    retry = trace['local_retry'] = dict(kind='weak_mask', result='budget')
    pipeline_count('rf_retry_weak_mask_eligible')
    if not budget(state.image, state.settings).admit('rf_local', record=record):
        return None
    pipeline_count('rf_retry_weak_mask_jobs')
    with pipeline_timing('rf_retry_weak_mask'):
        pool = extract(state.workflow, state.image, roi)
        matches, _ = rf_instances.match([state.bounds[index]], pool, state.settings, evidence={0: positive})
    proposal = matches.get(0)
    if proposal is None or not inside(proposal.mask, positive).all():
        retry['result'] = 'no_match'
        return None
    if peer is not None and ((proposal.mask & peer.mask).any() or inside(proposal.mask, protected).any()
                             or not inside(proposal.mask, own).all()):
        retry.update(result='rejected', reason='peer_protection')
        return None
    return proposal, roi, retry


def retry_supported(state, index, positive, negative, record, reason):
    """Retry a recoverable KIM mask loss once, preserving every physical veto."""
    from .rf_workflow import isolated_mask_policy, extract
    from .refinement_budget import budget
    from . import rf_instances
    from .mask_cleanup import inside
    from .profiling import pipeline_timing
    import numpy as np
    policy = isolated_mask_policy(getattr(state.workflow,'config',None))
    if not policy:
        return
    trace = state.trace[index]

    def skip(cause):
        if 'kim_retry_skip' not in trace:
            trace['kim_retry_skip'] = cause
            pipeline_count('rf_kim_skip_' + cause)

    if reason not in ('missing_prompt_support','missing_independent_support','empty_mask',
                      'low_mask_score','no_person_instances','foreign_core_in_mask'):
        return skip('unsupported_rejection')
    if 'rf_seed' in record or record.get('temporal_prompts') or record.get('mask_conflict'):
        return skip('unsafe_prompts')
    last = trace.get('local_retry', {})
    foreign = reason == 'foreign_core_in_mask'
    missing = reason == 'no_person_instances'
    if trace.get('merged_signal'):
        return skip('merged_signal')
    if last and last.get('kind') != 'contact' and not (
            missing and last.get('kind') in ('isolated', 'targeted_contact')
            and last.get('result') not in ('budget', 'matched')):
        if last.get('kind') not in ('kim_supported', 'kim_peer_excluded', 'kim_foreign_core', 'kim_face_crop'):
            skip('prior_retry')
        return
    l,t,r,b = state.bounds[index]
    if min(r-l,b-t)<policy[1]:
        return skip('below_size')
    own = set(record.get('support_indices',()))
    face = record.get('face_prompt')
    shoulders, hips = own & {5,6}, own & {11,12}
    if not (shoulders and (hips or face or own & {0,1,2})) or len(positive)<2:
        return skip('insufficient_own_support')
    if 'first_pass_pixels' in record:
        failed = 0
        for bits in record.get('point_exclusions',{}).values():
            failed |= bits
        if 17-failed.bit_count()<policy[2]:
            pipeline_count('rf_kim_retry_other_gate')
            return skip('other_gate')
    roi = rf_instances.roi_for([state.bounds[index]],state.size,state.settings['rf_roi_padding'])
    if missing and (roi == [0,0,*state.size] or roi == getattr(state,'roi',None)
                    or last.get('kind') in ('isolated','targeted_contact')):
        # The previous pass may already have tried the entire padded region.
        tight = rf_instances.roi_for([state.bounds[index]],state.size,0.)
        if tight == roi and last.get('kind') in ('isolated', 'targeted_contact'):
            return skip('repeated_roi')
        roi = tight
    if roi == [0,0,*state.size] or (not foreign and roi == getattr(state,'roi',None)):
        return skip('repeated_roi')
    if any(i!=index and i not in state.matches for i in range(len(state.bounds))):
        return skip('unresolved_peer')
    peers = [p for i,p in state.matches.items() if i != index]
    neighbours = [p.mask for p in peers]
    if foreign and (not peers or not len(negative) or any(
            p.score < state.settings['min_mask_score'] or not inside(p.mask,negative).any() for p in peers)):
        return skip('unverified_peer')
    trace.pop('kim_retry_skip', None)
    trace.setdefault('first_rejection',reason)
    trial = trace['local_retry'] = dict(kind='kim_supported',result='budget')
    if last:
        trial.update(prior_kind=last.get('kind'), prior_result=last.get('result'))
    if foreign:
        # Never pass the rejected proposal through to KIM or edit it in place.
        # Produce a new instance and require every positive and zero peer overlap.
        trial.update(kind='kim_foreign_core', result='rejected')
        candidate = exclude_peers(state, index, roi, neighbours, positive, negative, record, trial=trial)
        if candidate is not None:
            return candidate, roi, trial
        return
    if not budget(state.image,state.settings).admit('rf_local',record=record):
        return
    pipeline_count('rf_kim_supported_jobs')
    with pipeline_timing('rf_kim_supported_retry'):
        pool = extract(state.workflow,state.image,roi)
        matches,_ = rf_instances.match([state.bounds[index]],pool,state.settings,evidence={0:positive})
    candidate = matches.get(0)
    if candidate is None or not inside(candidate.mask,positive).all():
        trial['result']='no_match'
        if missing:
            from .rf_face_retry import retry
            return retry(state, index, positive, negative, record, roi, trial)
        return
    if len(negative) and inside(candidate.mask,negative).any():
        trial.update(result='shared_foreground',peer_result='negative_prompt_veto')
        pipeline_count('rf_kim_peer_result_negative_prompt_veto')
        return
    if any(np.any(candidate.mask & mask) for mask in neighbours):
        trial['result']='shared_foreground'
        candidate = exclude_peers(state, index, roi, neighbours, positive, negative, record, trial=trial)
        if candidate is None:
            if missing:
                from .rf_face_retry import retry
                return retry(state, index, positive, negative, record, roi, trial)
            return
        trial['kind']='kim_peer_excluded'
    return candidate,roi,trial


def exclude_peers(state, index, roi, neighbours, positive, negative, record, *, trial=None):
    """Ask for a new instance, never subtract pixels from a disqualified prediction."""
    import numpy as np
    from PIL import Image
    from .rf_workflow import extract
    from . import rf_instances
    from .mask_cleanup import inside
    from .refinement_budget import budget
    from .profiling import pipeline_timing

    def finish(outcome, value=None):
        if trial is not None:
            trial['peer_result'] = outcome
        pipeline_count('rf_kim_peer_result_'+outcome)
        return value

    if not neighbours or any(inside(mask,positive).any() for mask in neighbours):
        return finish('contested')
    if not budget(state.image,state.settings).admit('rf_local',record=record):
        return finish('budget')
    pipeline_count('rf_kim_peer_exclusion_jobs')
    with pipeline_timing('rf_kim_peer_exclusion'), state.image.copy() as image:
        for mask in neighbours:
            with Image.fromarray(mask.astype(bool,copy=False)) as matte:
                image.paste('white', (0,0,*image.size), matte)
        pool = extract(state.workflow,image,roi)
        matches,_ = rf_instances.match([state.bounds[index]],pool,state.settings,evidence={0:positive})
    candidate = matches.get(0)
    if candidate is None:
        return finish('no_match')
    if not inside(candidate.mask,positive).all():
        return finish('lost_prompt')
    if inside(candidate.mask,negative).any():
        return finish('negative')
    if any(np.any(candidate.mask & mask) for mask in neighbours):
        return finish('overlap')
    pipeline_count('rf_kim_peer_exclusion_candidates')
    return finish('candidate',candidate)
