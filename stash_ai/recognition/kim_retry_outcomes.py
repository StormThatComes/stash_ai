"""Count distinct RF retry outcomes without crediting unrelated fallback masks."""


def stages(record):
    if record.get('kind')!='body' or record.get('contract_matches_current') is False:
        return
    q = record.get('quality') or {}
    retry = q.get('rf_local_retry') or {}
    skip = (q.get('rf_quality') or {}).get('kim_retry_skip')
    if skip:
        yield 'skip.' + skip
    face = retry.get('kind') == 'kim_face_crop'
    if outcome := retry.get('face_crop'):
        yield 'face_crop.' + outcome
        if outcome in ('candidate','no_match','overlap'):
            yield 'face_crop.attempt'
    foreign = retry.get('kind') == 'kim_foreign_core'
    if not foreign and not face and retry.get('kind') not in ('kim_supported','kim_peer_excluded'):
        return
    result = retry.get('result')
    if not foreign:
        if result=='budget':
            yield 'supported.budget'
            return
        yield 'supported.attempt'
        # A peer retry can succeed only after the supported candidate shared foreground.
        initial = 'shared_foreground' if retry['kind']=='kim_peer_excluded' else result
        if face:
            initial = retry.get('prior_result')
        yield 'supported.'+(initial if initial in ('matched','no_match','rejected','shared_foreground') else 'unknown')
    peer = retry.get('peer_result')
    if peer:
        attempted = ('no_match','lost_prompt','negative','overlap','candidate')
        if peer in attempted:
            yield 'peer.attempt'
        known = (*attempted,'budget','contested','negative_prompt_veto')
        yield 'peer.'+(peer if peer in known else 'unknown')
    elif retry['kind']=='kim_peer_excluded':
        yield 'peer.attempt'
        yield 'peer.candidate'
    elif result=='shared_foreground':
        yield 'peer.history_unknown'
    route = 'peer' if foreign or retry['kind']=='kim_peer_excluded' else 'direct'
    if face:
        route = 'face_crop'
        yield 'face_crop.' + (result if result in ('matched','rejected') else 'unverified')
        if not retry.get('face_linked'):
            yield 'face_crop.unlinked'
            return
    if foreign:
        yield 'foreign_core.' + (peer or 'history_unknown')
        if peer != 'candidate':
            return
    if route=='peer':
        yield 'peer.'+('matched' if result=='matched' else 'rejected' if result=='rejected' else 'unverified')
    if result!='matched' or (q.get('rf_quality') or {}).get('fallback'):
        return
    yield route+'.selected'
    if not retry.get('mask_valid') or not (q.get('rf_quality') or {}).get('foreground'):
        return
    yield route+'.valid_mask'
    if not retry.get('kim_available'):
        return
    yield route+'.kim_measured'
    if record.get('rejection') or q.get('collection_failures'):
        return
    yield route+'.collected'
    d = record.get('decision') or {}
    if d.get('status')=='accepted' and record.get('member') and d.get('policy_matches_current') is not False:
        yield route+'.accepted'
