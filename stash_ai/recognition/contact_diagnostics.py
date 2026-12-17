"""Readable recorded contact checks for assigned and withheld scene details."""


def _peer_detail(peer):
    lines = []
    if peer['reason'] == 'peer_mask_unavailable':
        lines.append('    No usable competing mask was available.')
    elif 'face_pixels' in peer:
        lines.append(f"    Competing foreground covers {peer['face_pixels']} px in the face box and "
                     f"{peer['pose_pixels']} px in the head/shoulder bands (radius {peer['pose_radius_pixels']} px).")
    if 'competing_head' in peer:
        error = peer['head_error']
        if error is None:
            lines.append('    This pose has no comparable original nose or eye measurements.')
        else:
            outcome = 'competing pose' if peer['competing_head'] else 'clear'
            lines.append(f"    Other pose head error {error:.4f} · {outcome}.")
    return lines


def describe(check):
    if not check:
        return ['Detailed contact evidence was not retained. Run recognition again to collect it.']
    def number(value):
        return 'unavailable' if value is None else f'{value:.4f}'
    lines = [f"Contact face check: {check['status'].upper()} · {check['reason']}",
             'Recorded before subsequent track recovery; final membership is shown above.']
    from .contact_review import describe_signals
    lines.extend(describe_signals(check))
    crowd = check['crowding']
    lines.append(f"Crowding: {crowd['detected_people']} people; overlap {number(crowd['overlap'])}; "
                 f"box overlap {number(crowd['box_overlap'])}; trigger {number(crowd['threshold'])}")
    if check.get('attachment')=='geometry_and_mask':
        lines.append('Recovered for display as an auxiliary body. Excluded from training and merge evidence.')
    if check.get('competing_body'):
        lines.append('Competing body in this cue: '+str(check['competing_body']))
    if crowd.get('mask_contact'):
        lines.append('Competing mask pixels triggered contact verification.')
    local = check['same_frame']
    limits = local.get('thresholds', {})
    lines.append('Same-cue face/body evidence: '+local['reason'])
    if local.get('evidence_gap'):
        lines.append('Local measurement unavailable (' + local['evidence_gap'] + ').')
    if local.get('measurement_stage') == 'retained_cue':
        lines.append('Rechecked after face recovery with retained cue geometry.')
    if local.get('disabled_mask_settings'):
        lines.append('Own contact mask disabled by: '+', '.join(local['disabled_mask_settings']))
    if 'full_body_reason' in local:
        lines.append('Full head/torso path: '+local['full_body_reason'])
    if 'head_points' in local:
        names = ('nose','left_eye','right_eye')
        lines.append('Independent pose head points: '+(', '.join(names[i] for i in local['head_points']) or 'none'))
        lines.append('Maximum head/landmark distance / face side: '+number(local.get('head_error'))+
                     ' (limit '+number(limits.get('head_error'))+' · body.collection.max_head_landmark_error)')
    if 'torso_points' in local:
        lines.append(f"Full-torso path uses {len(local['torso_points'])} torso points and requires both shoulders and a hip")
    if 'head_projection' in local:
        lines.append(f"Head/torso projection: {number(local['head_projection'])} "
                     f"(range {number(limits.get('head_projection_min'))}..{number(limits.get('head_projection_max'))}); "
                     f"lateral offset: {number(local['head_lateral'])} (limit {number(local['head_lateral_limit'])})")
    if 'own_mask_support' in local:
        lines.append('Own torso mask support is '+number(local['own_mask_support'])+
                     ' (minimum '+number(limits.get('mask_support'))+').')
    for peer in local.get('peers', ()):
        lines.append(f"Peer {peer.get('observation', peer['person_index'])}: {peer['reason']}")
        lines.extend(_peer_detail(peer))
        if peer.get('disabled_mask_settings'):
            lines.append('  Peer contact mask disabled by: '+', '.join(peer['disabled_mask_settings']))
        if 'competing_head' not in peer and peer.get('head_error') is not None:
            lines.append('  Rival head/landmark error: '+number(peer['head_error'])+
                         ' (required error advantage '+number(limits.get('rival_margin'))+')')
        if 'own_mask_support' in peer:
            lines.append(f"  Own/peer mask support: {number(peer['own_mask_support'])} / {number(peer['peer_mask_support'])} "
                         f"(minimum {number(limits.get('mask_support'))}); foreign support: {number(peer['foreign_mask_support'])} "
                         f"(maximum {number(limits.get('foreign_mask_support'))}); mask overlap: {number(peer['mask_overlap'])} "
                         f"(maximum {number(limits.get('mask_overlap'))})")
    upper = local.get('upper_body')
    rival_face = local.get('competing_face') or (upper or {}).get('competing_face')
    if rival_face:
        lines.append(f"Face detection {rival_face['face_index']} also fits this pose "
                     f"with head error {number(rival_face['head_error'])}.")
    if any('competing_head' in peer for peer in (upper or local).get('peers', ())):
        lines.append('Required head error advantage over another eligible head: '+number(limits.get('rival_margin'))+'.')
    if upper:
        names = ('nose','left_eye','right_eye','left_ear','right_ear','left_shoulder','right_shoulder')
        def points(indices):
            return ', '.join(names[i] for i in indices) or 'none'
        exclusive = upper.get('exclusive_head')
        if exclusive:
            lines.append(f"  Head ownership without own mask: {exclusive['reason']} · "
                         f"head error {number(upper['head_error'])} (limit {number(exclusive['head_error_limit'])}).")
            if 'face_index' in exclusive:
                lines.append(f"  Overlapping face box: detection {exclusive['face_index']}.")
            if 'person_index' in exclusive:
                lines.append(f"  Competing pose: {exclusive['person_index']}.")
            if 'rival_head_error' in exclusive:
                lines.append(f"  Competing head error: {number(exclusive['rival_head_error'])} "
                             f"(limit {number(exclusive['rival_head_error_limit'])}).")
        else:
            lines.append('Masked upper-body path: '+upper['reason'])
        lines.append(f"  Original aligned head points: {points(upper['head_points'])}; "
                     f"supporting ears: {points(upper['ear_points'])}; shoulders: {points(upper['shoulder_points'])}")
        lines.append('  Checks: '+', '.join(f'{k}={v}' for k,v in upper['checks'].items()))
        if upper.get('excluded_points'):
            lines.append('  Excluded original points: '+', '.join(
                f"{names[p['point']]}={p['reason']}" for p in upper['excluded_points']))
        for ear in upper.get('ears', ()):
            lines.append(f"  {names[ear['point']]} distance / face side: {number(ear['distance'])}; "
                         f"anatomically eligible: {ear['eligible']}")
        if upper['checks']['head'] == 'insufficient_head_points':
            lines.append('  Need two original nose/eye points, or one original eye with its same-side original ear. '
                         'Missing, borrowed, occluded and out-of-box points cannot support this path.')
        if upper.get('shoulder_mode') == 'single':
            if exclusive:
                lines.append('  A measured shoulder supports the face direction. Hips and masks are optional for this check.')
            else:
                lines.append('  Single-shoulder path: strict check uses original head support, all five face landmarks in the mask, '
                             'and a masked head-to-shoulder connection; no shoulder is synthesized.')
            if 'neck_distance' in upper:
                single_limits = upper['thresholds']
                lines.append(f"  Head/shoulder distance / face side: {number(upper['neck_distance'])}; "
                             f"projection along face axis: {number(upper['head_projection'])}; "
                             f"lateral: {number(upper['head_lateral'])}")
                lines.append(f"  Single-shoulder limits: distance "
                             f"{number(single_limits['single_shoulder_distance_min'])}..{number(single_limits['single_shoulder_distance_max'])}; "
                             f"projection {number(single_limits['single_shoulder_projection_min'])}..{number(single_limits['single_shoulder_projection_max'])}; "
                             f"lateral <= {number(single_limits['single_shoulder_lateral_max'])}")
            if 'face_landmark_mask_support' in upper:
                lines.append('  Face landmarks inside own mask: '+number(upper['face_landmark_mask_support'])+' (strict check requires 1.0000)')
        elif 'neck_distance' in upper:
            lines.append(f"  Head/shoulder distance: {number(upper['neck_distance'])}; "
                         f"lateral: {number(upper['head_lateral'])}; normal: {number(upper['neck_normal'])}; hips optional")
        if 'face_base_torso' in upper:
            base = upper['face_base_torso']
            if 'hip_points' in base:
                hips = ', '.join('left hip' if i == 11 else 'right hip' for i in base['hip_points'])
                lines.append('  Torso axis from measured hip points: '+hips+'.')
            lines.append(f"  Mouth midpoint on torso axis: projection {number(base['head_projection'])}, "
                         f"lateral {number(base['head_lateral'])} (limit {number(base['head_lateral_limit'])}).")
        if upper.get('mask'):
            mask = upper['mask']
            lines.append(f"  Own mask anatomy/corridor support: {number(mask['anatomy_support'])} / "
                         f"{number(mask['corridor_support'])}; longest gap / face side: {number(mask['max_gap'])} "
                         f"(support >= {number(upper['thresholds']['mask_support'])}; "
                         f"gap <= {number(upper['thresholds']['mask_gap'])})")
        path = upper.get('connected_path')
        if path:
            landmark_rule = ('all five landmarks required on connected foreground'
                             if path.get('all_landmarks_required') else
                             f"one outside landmark allowed within {number(path['landmark_edge_pixels'])} px")
            lines.append(f"  Local head-to-shoulder mask path: {path['reason']} · {landmark_rule}.")
            if path.get('scope') == 'own_mask_only':
                lines.append('  Own-mask continuity only; a nearby peer could not be excluded.')
            if 'landmark_distance_pixels' in path:
                lines.append(f"  Outside landmark #{path['outside_landmark_index']+1}: "
                             f"{number(path['landmark_distance_pixels'])} px to connected foreground.")
            if 'pose_distance_pixels' in path:
                lines.append(f"  Corresponding original pose point: {number(path['pose_distance_pixels'])} px "
                             f"(direct entry limit {number(path['direct_entry_limit_pixels'])} px; {path['reason']}).")
        recovery = upper.get('shoulder_hip_path')
        if recovery:
            lines.append(f"  Face to shoulder and same-side hip: {recovery['reason']} · "
                         f"head error {number(upper['head_error'])} (limit {number(recovery['head_error_limit'])}).")
            if 'shoulder_point' in recovery:
                side = 'left' if recovery['shoulder_point'] == 5 else 'right'
                lines.append(f"  Tested {side} shoulder and {side} hip "
                             f"(pose points {recovery['shoulder_point']}, {recovery['hip_point']}).")
            if 'rival_head_error' in recovery:
                lines.append(f"  Competing pose {recovery['person_index']} head error: "
                             f"{number(recovery['rival_head_error'])} (limit {number(recovery['rival_head_error_limit'])}).")
        probes = upper.get('mask_probes')
        if probes:
            if 'worst_segment' in probes:
                lines.append(f"  Lowest coverage: {probes['worst_segment']} ({probes['hits']}/{probes['samples']} samples).")
            if 'gap_segment' in probes:
                lines.append('  Longest gap: '+probes['gap_segment'])
            lines.append('  Inspect Scene → Geometry layers → Contact mask probes shows the recorded samples.')
        for peer in upper['peers']:
            lines.append(f"  Upper-body peer {peer.get('observation', peer['person_index'])}: {peer['reason']}")
            lines.extend(_peer_detail(peer))
            exclusion = peer.get('local_exclusion')
            if exclusion:
                lines.append('    Local peer mask exclusion: '+exclusion['reason'])
                if 'foreign_probe_support' in exclusion:
                    lines.append(f"    Foreign endpoint/probe support: {number(exclusion['foreign_endpoint_support'])} / "
                                 f"{number(exclusion['foreign_probe_support'])}")
            if peer.get('disabled_mask_settings'):
                lines.append('    Peer contact mask disabled by: '+', '.join(peer['disabled_mask_settings']))
            if 'local_box_separated' in peer:
                lines.append(f"    Head/shoulder region outside peer box: {peer['local_box_separated']}")
            if 'foreign_mask_support' in peer:
                lines.append(f"    Foreign upper-body/head support: {number(peer['foreign_mask_support'])} / "
                             f"{number(peer['foreign_head_support'])}")
    temporal = check['temporal']
    lines.append(f"Temporal evidence: {temporal['reason']}; similarity >= {number(temporal['threshold'])}; "
                 f"lead >= {number(temporal['margin'])}")
    for neighbour in temporal['neighbours']:
        lines.append(f"Cue {neighbour['cue']}: {neighbour['reason']}; own {number(neighbour.get('own_score'))}; "
                     f"rival {number(neighbour.get('rival_score'))}")
        if neighbour['rejected']:
            lines.append('  Excluded witnesses: '+', '.join(f'{k}={v}' for k,v in neighbour['rejected'].items()))
    return lines
