"""Last-pass exceptions to the axis and continuity checks, without anchor rights."""
import math


def corroborated(temporal):
    """Reuse an eligible same-shot witness, never a raw proximity score."""
    neighbours = temporal.get('neighbours', ())
    if (temporal.get('reason') not in ('missing_opposite_endpoint', 'confirmed')
            or any(n.get('credible_rival') is not False for n in neighbours)):
        return False
    for n in neighbours:
        score, threshold = n.get('own_score'), n.get('threshold')
        if (n.get('reason') == 'confirmed' and n.get('own_observation')
                and score is not None and threshold is not None and threshold <= score <= 1
                and 0 < n.get('gap_seconds', 0) <= 2):
            return True
    return False


def supported(check, upper, peers, info):
    """Called after head, face competition and temporal vetoes have passed."""
    local = check['same_frame']
    tests = upper['checks']
    axis = tests.get('shoulders')
    full = local.get('full_body_reason')
    if (check.get('competing_body') is not None or not upper.get('mask_available')
            or info['inside_count'] != 5 or info['probe_count'] != 5
            or upper.get('head_mode') != 'nose_eyes' or set(upper.get('head_points', ())) != {0, 1, 2}
            or info['head_error'] > .10 or not upper.get('peers')
            or full not in ('insufficient_torso_points', 'disconnected_head_shoulder',
                            'head_torso_mismatch', 'peer_mask_contact')
            or local.get('reason') not in ('head_shoulder_mismatch', 'head_torso_mismatch',
                                           'peer_mask_contact', 'mask_upper_body_gap', 'disconnected_head_shoulder')):
        return
    mask = upper.get('mask', {})
    if not (mask.get('anatomy_support', 0) >= .95 and mask.get('corridor_support', 0) >= .90):
        return
    contact = False
    for peer in peers:
        if peer.get('reason') == 'separated_peer_box':
            continue
        error = peer.get('head_error')
        if (peer.get('competing_head') is not False or error is None
                or not math.isfinite(error) or error <= .25):
            return
        if peer.get('reason') == 'peer_mask_clear':
            continue
        if (peer.get('reason') != 'peer_mask_contact' or peer.get('landmark_contact') is not False
                or not 0 <= peer.get('face_fraction', 1) <= .03 or not 0 <= peer.get('pose_fraction', 1) <= .01):
            return
        contact = True
    if axis == 'head_torso_mismatch' or full == 'head_torso_mismatch':
        # A measured contradiction requires separate support from a clean frame.
        if (axis not in ('confirmed', 'head_torso_mismatch') or info['head_error'] > .08
                or not corroborated(check.get('temporal', {}))):
            return
        reason = 'corroborated_torso_axis'
    elif axis == 'head_shoulder_mismatch':
        reason = 'head_over_shoulder_axis'
    elif (axis == 'confirmed' and tests.get('mask') == 'mask_upper_body_gap' and not contact
          and info['head_error'] <= .08 and mask.get('max_gap', 1) <= .12
          and corroborated(check.get('temporal', {}))):
        return dict(info, eligible=True, reason='corroborated_short_gap', contact_limit=0.,
                    head_limit=.08, anatomy_min=.95, corridor_min=.90, strong_gap_geometry=True)
    else:
        return
    if tests.get('mask') == 'confirmed' and mask.get('max_gap', 1) <= .08:
        return dict(info, eligible=True, reason=reason, gap_limit=.08, anatomy_min=.95,
                    corridor_min=.90, head_limit=.10 if axis == 'head_shoulder_mismatch' else .08)
