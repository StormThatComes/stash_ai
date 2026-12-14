"""Preserve strong same-frame counterevidence even when a mask prevented embedding."""
from .body_attempts import transition


def reliable(quality, face):
    from .contact_face_evidence import VERSION
    local = quality.get('contact_face_evidence') or {}
    if (quality.get('collection_failures') != ['person_kim_blur_unavailable']
            or (quality.get('kim_blur') or {}).get('status') != 'mask_unavailable'
            or local.get('version') != VERSION or local.get('face') != face
            or local.get('competing_face') or local.get('reason') in
            ('competing_pose_head', 'competing_face_claim', 'head_landmark_mismatch', 'mask_conflict')):
        return False
    upper = local.get('upper_body') or {}
    checks = upper.get('checks', {})
    if not local.get('confirmed') and not (
            checks.get('head') == checks.get('faces') == checks.get('shoulders') == 'confirmed'):
        return False
    if upper.get('competing_face') or checks.get('mask') == 'mask_conflict':
        return False
    error = local.get('head_error')
    peers = [p for stage in (local, upper) for p in stage.get('peers', ())]
    return (len(set(local.get('head_points', ()))) >= 2 and error is not None and 0 <= error <= .10
            and bool(peers) and not any(p.get('competing_head') or p.get('landmark_contact') for p in peers))


def reservations(db, scan, contract):
    import json
    from .identity_merges import canonical
    # Rejected rows are read here only. Never load their embeddings into a seed or track.
    owners = {}
    for cue, person, oid, face, quality in db.execute(
            "SELECT b.cue,m.person,b.id,b.face,b.quality FROM body_observations b "
            "JOIN observations o ON o.id=b.face AND o.scan=b.scan AND o.cue=b.cue "
            "JOIN members m ON m.observation=o.id WHERE b.scan=? AND b.contract=? "
            "AND b.rejected='person_kim_blur_unavailable' AND o.rejected IS NULL ORDER BY b.cue,b.id",
            (scan, contract)):
        if reliable(json.loads(quality).get('quality', {}), face):
            owners.setdefault((cue, canonical(db, person)), oid)
    return [(cue, owner, oid) for (cue, owner), oid in owners.items()]


def protect(rows, decisions, reservations):
    if not reservations:
        return
    occupied = {(cue, owner): oid for cue, owner, oid in reservations}
    for row in rows:
        decision = decisions[row['id']]
        if (row.get('face_person') or decision.get('role') != 'auxiliary'
                or decision.get('status') != 'accepted'):
            continue
        peer = occupied.get((row['cue'], decision['person']))
        if peer is not None:
            transition(decision, status='withheld', person=None, reason='body_copresence_conflict',
                       contested_by=peer, claim_review='mask_unavailable_face')
            decision.pop('rooted_view', None)
            decision.pop('rooted_track', None)
