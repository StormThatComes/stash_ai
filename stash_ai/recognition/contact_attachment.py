"""Last-pass, non-training associations. Never use an attachment as a witness."""
from collections import defaultdict

from .body_attempts import transition
from .body_claim_review import aligned


def eligible(check):
    local = check.get('same_frame', {})
    upper = local.get('upper_body', {})
    tests = upper.get('checks', {})
    if not aligned(check) or tests.get('shoulders') != 'confirmed':
        return False
    if local.get('reason') not in ('peer_mask_contact', 'mask_upper_body_gap', 'disconnected_head_shoulder'):
        return False
    if local.get('full_body_reason') in ('head_torso_mismatch', 'mask_conflict', 'competing_face_claim',
                                         'competing_pose_head', 'head_landmark_mismatch'):
        return False
    inside = upper.get('mask_probes', {}).get('inside', ())
    if not upper.get('mask_available') or len(inside) != 5 or not all(inside):
        return False
    if tests.get('mask') != 'confirmed':
        mask = upper.get('mask', {})
        if (tests.get('mask') != 'mask_upper_body_gap' or mask.get('anatomy_support',0) < .9
                or mask.get('corridor_support',0) < .8 or mask.get('max_gap',1) > .12
                or check.get('temporal', {}).get('reason') != 'confirmed'):
            return False
    if not upper.get('peers'):
        return False
    for proof in (local, upper):
        for peer in proof.get('peers', ()):
            if peer.get('reason') in ('separated_peer_box','peer_mask_clear'):
                continue
            if (peer.get('reason') != 'peer_mask_contact' or peer.get('landmark_contact') is not False
                    or peer.get('face_fraction',1) > .01 or peer.get('pose_fraction',1) > .01):
                return False
    return True


def attach(rows, decisions, checks, roots):
    occupied = set()
    proposed = defaultdict(list)
    for row in rows:
        key = row['id']
        d = decisions[key]
        frame = row['scan'], row['cue']
        if d['person'] is not None:
            occupied.add((*frame, d['person']))
        elif d['reason'] == 'unconfirmed_contact_face' and eligible(checks.get(key, {})):
            proposed[*frame, roots[row['face_person']]].append(key)
    for address, keys in proposed.items():
        if address in occupied or len(keys) != 1:
            continue
        key = keys[0]
        d = decisions[key]
        transition(d, person=address[-1], status='accepted', role='auxiliary',
                   reason='contact_face_attachment', reference_scope='none')
        d.pop('track_blocker', None)
        checks[key]['attachment'] = 'geometry_and_mask'
