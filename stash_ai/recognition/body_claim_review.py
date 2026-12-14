"""Arbitrate inferred claims after freezing measured assignments."""
from .body_attempts import transition


def aligned(check):
    local = check.get('same_frame', {})
    upper = local.get('upper_body', {})
    tests = upper.get('checks', {})
    error = upper.get('head_error')
    return (check.get('temporal', {}).get('reason') != 'temporal_identity_conflict'
            and tests.get('head') == tests.get('faces') == 'confirmed'
            and tests.get('mask') != 'mask_conflict'
            and len(set(upper.get('head_points', ()))) >= 2
            and error is not None and error <= .10
            and not any(p.get('competing_head') for v in (local, upper) for p in v.get('peers', ())))


def review(rows, decisions, checks, roots, graph):
    disputed = {}
    claims = {}
    lanes = {}
    for chain, _ in graph or ():
        for left, middle, right in zip(chain, chain[1:], chain[2:]):
            ends = [decisions[r['id']] for r in (left, right)]
            if (right['cue'] - left['cue'] == 2 and
                    all(d.get('role') == 'anchor' and d['reason'] == 'measured_face_association' for d in ends)
                    and ends[0]['person'] == ends[1]['person']):
                lanes[middle['id']] = ends[0]['person']
    for row in rows:
        key = row['id']
        if decisions[key]['reason'] != 'unconfirmed_contact_face':
            continue
        check = checks.get(key, {})
        if (check.get('temporal', {}).get('reason') == 'temporal_identity_conflict'
                and check.get('same_frame', {}).get('confirmed')):
            disputed[row['scan'], row['cue'], roots[row['face_person']]] = key
        if aligned(check):
            claims[row['scan'], row['cue'], roots[row['face_person']]] = key
    for row in rows:
        key = row['id']
        d = decisions[key]
        owner = d['person']
        if (owner is None or d.get('role') != 'auxiliary' or d.get('status') != 'accepted'
                or row.get('face_person')):
            continue
        lane = lanes.get(key)
        address = row['scan'], row['cue'], owner
        if (address in disputed and lane != owner
                and d['reason'] in ('frozen_face_body_bank', 'fragment_body_attachment')):
            # One locally confirmed face, two bodies and opposing temporal
            # evidence. Do not let an inferred identity settle this tie.
            d['contested_by'] = disputed[address]
            d['claim_review'] = 'temporal_face_dispute'
            transition(d, person=None, status='withheld', reason='body_copresence_conflict',
                       track_blocker=dict(reason='competing_transition', cue=row['cue']))
            d.pop('rooted_view', None)
            d.pop('rooted_track', None)
            continue
        peer = claims.get(address)
        if peer is not None:
            checks[peer]['competing_body'] = key
            d['contested_by'] = peer
            if lane == owner:
                d['claim_review'] = 'supported_by_both_endpoints'
                continue
        elif lane is None or lane == owner or d['reason'] != 'frozen_face_body_bank':
            continue
        d['claim_review'] = 'competing_head' if peer is not None else 'opposing_endpoints'
        transition(d, person=None, status='withheld', reason='body_copresence_conflict')
        for field in ('rooted_view', 'rooted_track'):
            d.pop(field, None)
