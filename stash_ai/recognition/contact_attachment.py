"""Last-pass, non-training associations. Never use an attachment as a witness."""
import math
from collections import defaultdict

from .body_attempts import transition
from .body_claim_review import alignment_failure


def edge_contact(upper, peers):
    """The wider allowance applies to face borders only, never the pose band."""
    if (upper.get('head_mode') != 'nose_eyes' or set(upper.get('head_points', ())) != {0, 1, 2}
            or upper.get('checks', {}).get('mask') != 'confirmed'):
        return False
    for p in peers:
        if p.get('reason') == 'separated_peer_box':
            continue
        error = p.get('head_error')
        if (error is None or not math.isfinite(error) or error <= .25
                or p.get('competing_head') is not False):
            return False
        if p.get('reason') == 'peer_mask_clear':
            continue
        if (p.get('reason') != 'peer_mask_contact' or p.get('face_edge_only') is not True
                or p.get('landmark_contact') is not False or not 0 < p.get('face_fraction', 0) <= .10
                or not 0 <= p.get('pose_fraction', 1) <= .01):
            return False
    return True


def assessment(check):
    from .contact_calibration import evaluate
    return evaluate(check, _standard(check))


def _standard(check):
    """Explain local eligibility without promoting uncertain samples to references."""
    local = check.get('same_frame', {})
    upper = local.get('upper_body', {})
    tests = upper.get('checks', {})
    temporal = check.get('temporal', {}).get('reason')
    mask = upper.get('mask', {})
    inside = upper.get('mask_probes', {}).get('inside', ())
    peers = [p for proof in (local, upper) for p in proof.get('peers', ())]
    gap = tests.get('mask') == 'mask_upper_body_gap'
    cap = .01 if gap else .03
    info = dict(eligible=False, contact_limit=cap, head_limit=.10, inside_count=sum(inside),
                probe_count=len(inside), head_error=upper.get('head_error'),
                head_points=len(set(upper.get('head_points', ()))),
                anatomy_support=mask.get('anatomy_support'), corridor_support=mask.get('corridor_support'),
                max_gap=mask.get('max_gap'), anatomy_min=.90, corridor_min=.80, gap_limit=.12)

    def rejected(reason):
        return dict(info, reason=reason)

    if any(p.get('reason')=='peer_mask_contact' and
           any(type(p.get(field)) not in (float,int) or not 0 <= p[field] <= 1
               for field in ('face_fraction','pose_fraction')) for p in peers):
        return rejected('missing_contact_fraction')
    from .head_ownership import auxiliary_limit
    info['head_limit'] = auxiliary_limit(local, upper, peers)
    if local.get('reason')=='same_frame_evidence_unavailable':
        return dict(info, reason='local_measurement_missing', head_points=None)
    if failure := alignment_failure(check, head_limit=info['head_limit']):
        return rejected(failure)
    if tests.get('shoulders') == 'insufficient_shoulder_points':
        info['head_mask_connected'] = upper.get('head_mask_connected') is True
        if not (info['head_mask_connected'] and info['head_points'] == 3 and info['head_error'] <= .08
                and upper.get('mask_available') and tests.get('mask') == 'geometry_unavailable'
                and local.get('reason') == 'insufficient_shoulder_points'
                and local.get('full_body_reason') == 'insufficient_torso_points'
                and upper.get('peers') and all(p.get('reason') in ('separated_peer_box','peer_mask_clear')
                                               for p in peers)):
            return rejected('missing_shoulder_support')
        return dict(info, eligible=True, reason='exclusive_head_connected_mask')
    from .contact_anatomy import supported
    if fallback := supported(check, upper, peers, info):
        return fallback
    if tests.get('shoulders') != 'confirmed':
        return rejected('shoulders_not_confirmed')
    if local.get('reason') not in ('peer_mask_contact', 'mask_upper_body_gap', 'disconnected_head_shoulder'):
        return rejected('ineligible_local_reason')
    if local.get('full_body_reason') in ('head_torso_mismatch', 'mask_conflict', 'competing_face_claim',
                                         'competing_pose_head', 'head_landmark_mismatch'):
        return rejected('contradictory_geometry')
    if not upper.get('mask_available') or len(inside) != 5 or not all(inside):
        return rejected('own_landmarks_not_confirmed')
    if tests.get('mask') != 'confirmed':
        if (not gap or mask.get('anatomy_support',0) < .9 or mask.get('corridor_support',0) < .8
                or mask.get('max_gap',1) > .12):
            return rejected('insufficient_mask_support')
        # Evaluate strong same-frame gaps separately for manual calibration.
        info['strong_gap_geometry'] = (info['head_points'] >= 3 and info['head_error'] <= .08
            and mask['anatomy_support'] >= .95 and mask['corridor_support'] >= .90
            and not any(p.get('reason') not in ('separated_peer_box','peer_mask_clear') for p in peers)
            and bool(upper.get('peers')))
        if temporal != 'confirmed':
            return rejected('gap_needs_temporal_support')
    if not upper.get('peers'):
        return rejected('unknown_peers')
    for peer in peers:
        if peer.get('reason') in ('separated_peer_box','peer_mask_clear'):
            continue
        if peer.get('reason') != 'peer_mask_contact' or peer.get('landmark_contact') is not False:
            return rejected('peer_landmarks_or_unknown')
        peak = max(peer.get('face_fraction',1),peer.get('pose_fraction',1))
        if peak > cap:
            if gap or not edge_contact(upper, peers):
                return rejected('excessive_contact')
            return dict(info, eligible=True, reason='peripheral_face_contact', contact_limit=.10,
                        pose_limit=.01)
        if peak > .01 and peer.get('competing_head') is not False:
            return rejected('unmeasured_rival_head')
    return dict(info, eligible=True, reason='geometry_and_mask')


def eligible(check):
    return assessment(check)['eligible']


def attach(rows, decisions, checks, roots):
    occupied = set()
    proposed = defaultdict(list)
    for row in rows:
        key = row['id']
        d = decisions[key]
        frame = row['scan'], row['cue']
        if d['person'] is not None:
            occupied.add((*frame, d['person']))
        elif d['reason'] == 'unconfirmed_contact_face' and key in checks:
            evaluation = checks[key]['attachment_review'] = assessment(checks[key])
            upper = checks[key].get('same_frame',{}).get('upper_body',{})
            if upper.get('local_path')=='competing_path':
                evaluation.update(eligible=False,reason='competing_head_shoulder_path')
            if evaluation['eligible'] and checks[key].get('competing_body') is not None:
                evaluation.update(eligible=False, reason='disputed_body_claim')
            if evaluation['eligible']:
                proposed[*frame, roots[row['face_person']]].append(key)
    for address, keys in proposed.items():
        if address in occupied or len(keys) != 1:
            for key in keys:
                checks[key]['attachment_review'].update(eligible=False,
                    reason='occupied_owner' if address in occupied else 'multiple_proposals')
            continue
        key = keys[0]
        d = decisions[key]
        transition(d, person=address[-1], status='accepted', role='auxiliary',
                   reason='contact_face_attachment', reference_scope='none')
        d.pop('track_blocker', None)
        checks[key]['attachment'] = checks[key]['attachment_review']['reason']
