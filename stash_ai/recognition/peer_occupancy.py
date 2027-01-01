"""Negative evidence for full-crop claims. No rejected row may identify anyone."""
from collections import defaultdict
import json

from .foreground_occupancy import _measured_crop, _read_mask
from .mask_usage import uses


def coverage(db, row, face, room):
    pose = json.loads(row['geometry'])
    ref = pose.get('pose_refinement') or {}
    if (not uses(pose, 'contact_confirmation') or not ref.get('mask_valid')
            or ref.get('mask_conflict') or not _measured_crop(pose, ref)):
        return
    x, y, right, bottom = ref['bounds']
    if 2 * (right-x) * (bottom-y) > room:
        return
    mask = _read_mask(db, (row, ref, None))
    if mask is None:
        return
    _, bits = mask
    l, t, w, h = map(round, face.box)
    if min(w, h) < 16:
        return
    # Retain the entire face as denominator, even outside this crop.
    tile = bits[max(0,t-y):max(0,t+h-y), max(0,l-x):max(0,l+w-x)]
    return int(tile.sum()) / (w*h)


def reservations(db, scan, contract, rows, faces, room):
    """Reserve a face position only when two measured masks clearly disagree."""
    from .body_identity import quality
    if not faces or room <= 0 or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='body_quality_masks'").fetchone():
        return {}
    by_cue = defaultdict(list)
    for cue, person, face in faces:
        by_cue[cue].append((person, face))
    result = {}
    for row in rows:
        cue = row['cue']
        if row.get('face') or len(by_cue.get(cue, ())) != 1:
            continue
        q = quality(row)
        if (q.get('embedding_foreground') != 'full' or q.get('detected_people') != 2
                or not (q.get('contact_review') or {}).get('review_before_promotion')):
            continue
        peers = db.execute("SELECT id,geometry FROM body_observations WHERE scan=? AND contract=? "
                           "AND cue=? AND rejected='person_face_association_ambiguous' LIMIT 2",
                           (scan, contract, cue)).fetchall()
        if len(peers) != 1:
            continue
        person, face = by_cue[cue][0]
        own = coverage(db, row, face, room)
        if own is None or own > .2:
            continue
        other = coverage(db, peers[0], face, room)
        if other is not None and other >= .8:
            result[row['id']] = dict(owner=person, peer=peers[0]['id'],
                                     own_fraction=own, peer_fraction=other)
    return result


def contested_joint(row, claim, peers, decisions):
    """Do not resolve two admissible claims by mean alone when their minima disagree."""
    if (claim.get('reason') != 'joint_body_claim' or len(peers) != 2 or row.get('face')
            or not row.get('geometry')):
        return
    from .face_pose_points import pose_points
    from .body_identity import quality
    peer = next(p for p in peers if p['id'] != row['id'])
    lost = decisions[peer['id']]
    if (lost.get('reason') != 'body_copresence_conflict' or lost.get('status') != 'withheld'
            or peer.get('face_rejected') != 'face_too_small' or not peer.get('face')
            or not peer.get('geometry')):
        return
    prior = (lost.get('previous_attempts') or [{}])[-1]
    if (prior.get('reason') != 'frozen_face_body_bank' or prior.get('status') != 'accepted'
            or prior.get('person') != claim['person'] or prior.get('minimum', -1.) <= claim.get('minimum', 1.)
            or prior.get('score', -1.) <= prior.get('threshold', 1.)):
        return
    q = quality(row)
    if not (q.get('contact_review') or {}).get('review_before_promotion'):
        return
    pose, rival = json.loads(row['geometry']), json.loads(peer['geometry'])
    if (pose.get('bounds') and rival.get('bounds') and not pose_points(pose, count=5)
            and len(pose_points(rival, count=5)) >= 2):
        return peer['id']
