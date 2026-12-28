"""Audit RF proposal ownership through validation and masked quality measurement."""
from .profiling import pipeline_count


def alternative(state, index, target, positive, record):
    """Try a distinct assigned proposal before using any additional inference."""
    from .rf_workflow import isolated_mask_policy
    from .rf_instances import match
    from .mask_cleanup import inside
    if (len(state.bounds) not in (1, 2) or len(positive) < 2 or 'rf_seed' in record
            or not isolated_mask_policy(getattr(state.workflow, 'config', None))):
        return None
    pool = [p for p in state.pool if p.query != target.query and p.score >= state.settings['min_mask_score']
            and inside(p.mask,positive).all()]
    if len(state.bounds) == 2:
        import numpy as np
        peer = state.matches.get(1-index)
        if (peer is None or peer.score < state.settings['min_mask_score']
                or getattr(state, 'local_rois', {}) or record.get('mask_conflict')
                or record.get('temporal_prompts') or inside(peer.mask, positive).any()):
            return None
        pool = [p for p in pool if p.query != peer.query and not np.any(p.mask & peer.mask)]
    if not pool:
        return None
    matches, margins = match(state.bounds, pool, state.settings)
    other = matches.get(index)
    if other is not None:
        state.trace[index]['second_instance'] = dict(query=int(other.query),
            score=float(other.score), margin=float(margins[index]))
    return other


def torso_review(points, reliable, mask, region):
    from .mask_cleanup import inside
    h, w = mask.shape
    visible, outside = [], 0
    for k in region:
        x,y = points[k]
        if (x,y)==(-1,-1):
            continue
        if not (0<=x<w and 0<=y<h):
            outside += 1
        elif k in reliable:
            visible.append(k)
    missed = sum(not hit for hit in inside(mask, points[visible]))
    support = [k for k in (0,1,2,5,6,11,12) if k in reliable]
    return dict(reason='visible_missed' if missed else 'outside_tile' if outside else 'unmeasured',
                outside=outside, missed=int(missed), retained=int(inside(mask,points[support]).sum()),
                available=len(support))


def repairable(record, policy):
    if 'first_pass_pixels' not in record:
        return True
    failed = 0
    for bits in record.get('point_exclusions',{}).values():
        failed |= bits
    return 17-failed.bit_count() >= policy[2]


def trace(details, foreground, kim):
    pose = details['rf_pose']
    retry = pose.get('local_retry') or {}
    target = pose.get('query')
    chosen = details.get('mask_instance')
    if details.get('mask_conflict') or details.get('pose_ownership_blocked'):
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
    rejection = pose.get('first_rejection') or (details.get('rf_torso_crop') or {}).get('prior') or details.get('reason')
    route = ('independent_pose_required' if rejection == 'no_reliable_prompts' else
             'verify_alternative' if rejection == 'weak_recovery_mask' else
             'local_instance' if stage == 'no_valid_proposal' else None)
    return dict(proposal=target, selected_instance=chosen, assignment_margin=pose.get('margin'),
                wrist_crop_angle=pose.get('wrist_crop_angle'), withheld_ankle=pose.get('withheld_ankle'),
                composite_query=pose.get('composite_query'),
                unassigned_query=pose.get('unassigned_query'), remeasured_head_roll=pose.get('remeasured_head_roll'),
                pose_ownership={k: v for k, v in pose.get('pose_ownership', {}).items()
                                if k not in ('pixels', 'tolerance_px')},
                exclusive_mask_peers=len(details.get('rf_exclusive_peers') or ()),
                contact_split=pose.get('contact_split'), remeasured_shoulder=pose.get('remeasured_shoulder'),
                disputed_torso=pose.get('disputed_torso'), opposing_prompts_removed=pose.get('opposing_prompts_removed'),
                initial_assignment=pose.get('initial_assignment'), retry_route=route,
                second_instance=pose.get('second_instance'), local_retry=dict(retry),
                torso_review=details.get('torso_review'),stage=stage, reason=details.get('reason'), matched=target is not None,
                ranking=ranking, ranked_retained=retained, rerank_skip=pose.get('rerank_skip'),
                sam_reason=sam.get('reason'), sam_score=sam.get('score'), sam_checked=bool(sam),
                fallback=bool(details.get('rf_sam')), replacement=target is not None and
                chosen is not None and chosen!=target, mask_valid=bool(details.get('mask_valid')),
                foreground=foreground is not None, attempts=details.get('mask_attempts',0),
                recovery_check=pose.get('recovery_check') or details.get('recovery_check'),
                kim_retry_skip=pose.get('kim_retry_skip'), mask_score=details.get('mask_score'), first_rejection=pose.get('first_rejection') or (details.get('rf_torso_crop') or {}).get('prior'))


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
    if not repairable(record,policy):
        trace['kim_retry_skip'] = 'pose_required'
        pipeline_count('rf_kim_retry_other_gate')
        return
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
        # Exclude only hard failures before computing the margin. Keep all eligible rivals.
        def allowed(p):
            return (p.score>=state.settings['min_mask_score'] and inside(p.mask,positive).all()
                    and (peer is None or (not (p.mask & peer.mask).any()
                         and not inside(p.mask,protected).any() and inside(p.mask,own).all())))
        pool = [p for p in pool if allowed(p)]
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
    if not repairable(record,policy):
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
    if missing and tuple(roi) in getattr(state, 'tried_rois', ()):
        trial.update(result='no_match', repeated_roi=True)
        from .rf_face_retry import retry
        return retry(state,index,positive,negative,record,roi,trial)
    if not budget(state.image,state.settings).admit('rf_local',record=record):
        return
    if hasattr(state,'tried_rois'):
        state.tried_rois.add(tuple(roi))
    pipeline_count('rf_kim_supported_jobs')
    with pipeline_timing('rf_kim_supported_retry'):
        pool = extract(state.workflow,state.image,roi)
        eligible = [p for p in pool if p.score >= state.settings['min_mask_score']
                    and inside(p.mask,positive).all()]
        clear = [p for p in eligible if not inside(p.mask,negative).any()]
        if eligible and not clear:
            trial.update(result='shared_foreground',peer_result='negative_prompt_veto')
            pipeline_count('rf_kim_peer_result_negative_prompt_veto')
            return
        matches,_ = rf_instances.match([state.bounds[index]],clear,state.settings,evidence={0:positive})
        if len(pool) > 1 and len(positive) == 2:
            trial['torso_trial'] = rf_instances.torso_trial(state.bounds[index], pool, state.settings,
                record, positive, negative)
    candidate = matches.get(0)
    if candidate is None:
        trial['result']='no_match'
        if missing:
            from .rf_face_retry import retry
            return retry(state, index, positive, negative, record, roi, trial)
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


def retained_cores(previous, revised, evidence):
    """Report only a loss of previously exclusive measured head or torso support."""
    from .mask_cleanup import inside
    import numpy as np
    lost = []
    for i, own in previous.items():
        xy = (evidence or {}).get(i)
        if xy is None:
            continue
        indices = [k for k in (0,1,2,5,6,11,12) if k<len(xy) and np.all(xy[k]>=0)]
        if not indices:
            continue
        points = xy[indices]
        old = inside(own.mask, points)
        new = inside(revised[i].mask, points) if i in revised else np.zeros_like(old)
        for j, candidate in previous.items():
            if j != i:
                old &= ~inside(candidate.mask, points)
        for j, candidate in revised.items():
            if j != i:
                new &= ~inside(candidate.mask, points)
        missing = [k for k, flag in zip(indices,old & ~new) if flag]
        if missing:
            lost.append(dict(owner=i, joints=missing))
    return lost
