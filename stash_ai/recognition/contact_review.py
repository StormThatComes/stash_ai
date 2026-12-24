"""Summarize independent signals, including conflicts hidden by the primary reason."""


def signals(check):
    local = check.get('same_frame') or {}
    upper = local.get('upper_body') or {}
    peers = [p for stage in (local, upper) for p in stage.get('peers', ())]
    def peak(field):
        return max((p[field] for p in peers if p.get(field) is not None), default=None)
    errors = [p['head_error'] for p in peers if p.get('head_error') is not None]
    temporal = check.get('temporal') or {}
    geo = local.get('contact_geometry') or {}
    edge = [p for p in peers if p.get('reason') == 'peer_mask_contact']
    return dict(edge_only=bool(edge) and all(p.get('face_edge_only') and not p.get('pose_pixels')
                and not p.get('landmark_contact') for p in edge),
                exclusive_path=upper.get('local_path')=='exclusive',
                missing_shoulders=geo.get('shoulders', 2)<2 if geo else None,
                missing_head=geo.get('pairs', 2)<2 if geo else None,
                original_error=geo.get('original'), grid112_error=geo.get('grid112'),
                face_fraction=peak('face_fraction'), pose_fraction=peak('pose_fraction'),
                nearest_head_error=min(errors, default=None),
                competing_head=any(p.get('competing_head') for p in peers)
                if any('competing_head' in p for p in peers) else None,
                competing_face=bool(local.get('competing_face') or upper.get('competing_face')),
                temporal_conflict=temporal.get('reason') == 'temporal_identity_conflict',
                temporal_confirmed=temporal.get('reason') == 'confirmed',
                aligned_points=len(local['head_points']) if 'head_points' in local else None)


def describe_signals(check):
    info = signals(check)
    def ratio(key):
        value = info[key]
        return 'unmeasured' if value is None else f'{value:.3%}'
    lines = [f"Peak peer coverage in face box {ratio('face_fraction')} · shoulder band {ratio('pose_fraction')}"]
    trial = check.get('attachment_review', {}).get('calibration', {})
    if trial.get('blockers'):
        lines.append('Corroborated attachment checks: ' + ', '.join(trial['blockers']))
    if info['temporal_conflict']:
        lines.append('A neighbouring cue also votes for another owner.')
    if info['temporal_confirmed'] and check.get('status') == 'withheld':
        lines.append('Neighbouring evidence supports this link despite the local veto.')
    if info['nearest_head_error'] is None:
        lines.append('No measured rival head distance is available.')
    return lines
