"""Independent contact diagnostics and narrow, corroborated non-training exceptions."""
import math

from .contact_anatomy import corroborated


def _within(value, limit):
    return type(value) in (float, int) and 0 <= value <= limit


def checks(check, assessment):
    local = check.get('same_frame', {})
    upper = local.get('upper_body', {})
    if not upper:
        return dict(blockers=['local_measurement_missing' if local.get('reason') ==
                    'same_frame_evidence_unavailable' else 'upper_body_unavailable'], trial='unmeasured')
    tests, mask = upper.get('checks', {}), upper.get('mask', {})
    temporal = check.get('temporal', {})
    failures = []
    def require(ok, reason):
        if not ok and reason not in failures:
            failures.append(reason)

    require(check.get('competing_body') is None, 'disputed_body_claim')
    require(temporal.get('reason')!='temporal_identity_conflict','temporal_identity_conflict')
    require(not any(item.get('competing_face') for item in (local,upper)) and tests.get('faces')=='confirmed',
            'face_competition')
    require(tests.get('head')=='confirmed' and upper.get('head_mode')=='nose_eyes'
            and set(upper.get('head_points', ()))=={0,1,2},'head_geometry')
    require(upper.get('mask_available') and tests.get('mask')=='confirmed','mask_geometry')
    require(assessment.get('inside_count')==assessment.get('probe_count')==5,'own_landmarks')
    require(mask.get('anatomy_support')==1 and mask.get('corridor_support')==1 and mask.get('max_gap')==0,
            'mask_continuity')
    require(local.get('reason')=='peer_mask_contact' and local.get('full_body_reason') in
            ('peer_mask_contact','insufficient_torso_points'), 'local_geometry')
    axis = tests.get('shoulders')
    require(axis in ('confirmed','head_shoulder_mismatch'), 'shoulder_geometry')
    error = upper.get('head_error')
    limit = min(local.get('thresholds',{}).get('head_error',.15), .15 if axis=='head_shoulder_mismatch' else .08)
    require(_within(error, limit), 'head_limit')
    require(bool(upper.get('peers')), 'unknown_peers')
    contact = False
    for stage in (local, upper):
        for peer in stage.get('peers', ()):
            if peer.get('reason')=='separated_peer_box':
                continue
            distance = peer.get('head_error')
            require(peer.get('competing_head') is False and distance is not None
                    and math.isfinite(distance) and distance>.25, 'rival_head')
            if peer.get('reason')=='peer_mask_clear':
                continue
            contact = True
            require(peer.get('reason')=='peer_mask_contact' and peer.get('landmark_contact') is False,
                    'peer_landmarks')
            cap = .03 if axis=='head_shoulder_mismatch' else .10
            require(_within(peer.get('face_fraction'), cap), 'face_contact')
            require(_within(peer.get('pose_fraction'), .01), 'pose_contact')
            if axis=='head_shoulder_mismatch':
                require(peer.get('face_edge_only') is True, 'non_edge_contact')
    require(contact,'no_contact_measurement')
    require(corroborated(temporal),'independent_neighbour')
    return dict(blockers=failures,trial='shoulder_axis' if axis=='head_shoulder_mismatch' else 'face_contact',
                trial_head_limit=limit)


def evaluate(check, result):
    trial = checks(check, result)
    result['calibration'] = trial
    if not result['eligible'] and not trial['blockers']:
        if ((trial['trial']=='face_contact' and result['reason']=='excessive_contact')
                or (trial['trial']=='shoulder_axis' and result['reason']=='head_error_limit')):
            result.update(eligible=True,reason='corroborated_'+trial['trial'],
                          head_limit=trial['trial_head_limit'], anatomy_min=1.,corridor_min=1.,
                          gap_limit=0.,pose_limit=.01,contact_limit=.10 if trial['trial']=='face_contact' else .03)
    return result
