"""Final per-observation abstentions for ambiguous full-frame body queries."""
from collections import defaultdict

from .body_attempts import transition

WEAK_MEAN = .15


def weak(proof):
    score, low = proof.get('score'), proof.get('minimum')
    return score is not None and low is not None and score < WEAK_MEAN and low < .075


def risk(proof, *, face_region, foreign_face, rejected_link, overlap, joints, switched):
    """Use only the original score, scene geometry and persistent input pairs."""
    stability = proof.get('shot_stability') or {}
    if (not rejected_link and stability.get('evaluated') and not stability.get('local') and face_region
            and stability['collisions'] >= 2 and stability['attachments'] >= 3 * stability['anchors']):
        # Off-shot stability tests the same bank again. It cannot resolve which
        # of two people produced a crop when there is no local endpoint.
        return 'unverified_core_contact'
    if proof['reason'] not in ('frozen_face_body_bank', 'joint_body_claim'):
        return
    # Twice the existing weak-contact floor still requires a second warning.
    if not weak(proof):
        return
    if switched:
        return 'disputed_body_input'
    if foreign_face and joints is not None and joints <= 5 and not rejected_link:
        return 'unlinked_face_competition'
    unresolved = (proof.get('track_blocker') or {}).get('reason') == 'unresolved_partner'
    if proof['minimum'] < .05 and (unresolved or overlap >= .5):
        rival = proof.get('rival_evidence') or {}
        if (rejected_link and unresolved) or (rival.get('independent_support') is not None
                                             and rival['independent_support'] < 2):
            return 'unsupported_contact_rival'


def distinct_positions(boxes):
    """Two disjoint projections prove occupancy even when neither face can train."""
    return len(boxes) >= 2 and any(
        max(box[axis] for box in boxes) >= min(box[axis+2] for box in boxes)
        for axis in (0, 1))


def unresolved_partner(proof, quality, eligible):
    # A rejected partner has no body row in the local plan. Track construction
    # can also be unavailable when replaying without thumbnail signatures.
    return ((quality.get('detected_people') or 0) > eligible
            or (proof.get('track_blocker') or {}).get('reason') == 'unresolved_partner')


def contact_risk(proof, quality, boxes, pending, eligible):
    if proof['reason'] != 'frozen_face_body_bank':
        return
    joints = quality.get('keypoints')
    sparse = joints is not None and joints <= 5
    unresolved = unresolved_partner(proof, quality, eligible)
    if ((sparse or unresolved) and unopposed_closeup(proof, quality)):
        return 'unverified_body_closeup'
    if not distinct_positions(boxes):
        return
    if (quality.get('query_only_reason') == 'rf_limb_conflict'
            and proof['person'] in pending):
        return 'contested_face_position'
    if (unresolved and sparse and proof.get('score', 1.) < WEAK_MEAN
            and (proof.get('rival_evidence') or {}).get('owner_admissible')):
        return 'unresolved_face_positions'


def frame_wide(quality):
    frame = quality.get('frame_size')
    width = quality.get('width')
    return ((quality.get('border_edges') or 0) >= 3
            and isinstance(frame, (list, tuple)) and len(frame) == 2
            and isinstance(frame[0], (float, int)) and frame[0] > 0
            and isinstance(width, (float, int)) and width >= .9 * frame[0])


def unopposed_closeup(proof, quality):
    """A frame-wide crop can match the scene background shared by a minimal bank."""
    required = proof.get('required_support')
    return (not proof.get('rival') and proof.get('runner', -1.) == -1.
            and not proof.get('endpoint_review') and not proof.get('claim_review')
            and required is not None and required > 0 and proof.get('independent_support') == required
            and proof.get('score', 1.) < WEAK_MEAN and frame_wide(quality))


def disconnected_head(row, proof, quality, boxes):
    """Withhold an unsupported full-crop guess. Never transfer it to the visible face."""
    import json
    from .face_pose_points import pose_points
    from .unopposed_claims import WEAK_COSINE
    if (proof['reason'] != 'frozen_face_body_bank' or row.get('face')
            or quality.get('detected_people') != 1 or not frame_wide(quality)
            or len(boxes) != 1 or not row.get('geometry')
            or proof.get('score', 1.) >= WEAK_COSINE
            or proof.get('minimum', 1.) >= proof.get('threshold', 0.)
            or proof.get('endpoint_review') or proof.get('claim_review')):
        return False
    pose = json.loads(row['geometry'])
    if not pose.get('bounds'):
        return False
    points = pose_points(pose, count=7)
    if len(points) != 1 or min(points) > 2:
        return False
    x,y = next(iter(points.values()))
    l,t,r,b = boxes[0]
    return max(l-x, x-r, t-y, y-b) > max(r-l, b-t)


def review(rows, decisions, record, frozen, *, roots=None):
    from .body_identity import quality
    from .owner_probe import _prepared_bank, _prepared_row, challenge

    faces = defaultdict(set)
    pending = defaultdict(set)
    peers = defaultdict(list)
    for cue, person, _ in record.get('unlinked_faces', ()):
        faces[cue].add(person)
    # A linked peer still competes when its own body already occupies this
    # cue. Keep this snapshot immutable while individual claims are withdrawn.
    for row in rows:
        peers[row['cue']].append(row)
        other = decisions[row['id']]
        if (row.get('face_person') and other.get('status') == 'withheld'
                and other.get('reason') == 'unconfirmed_contact_face'):
            owner = row['face_person']
            pending[row['cue']].add((roots or {}).get(owner, owner))
        if (row.get('face_person') and other.get('reason') == 'measured_face_association'
                and other.get('status') == 'accepted' and other.get('person')):
            faces[row['cue']].add(other['person'])
    regions = record.get('face_regions', {})
    bank = None
    for row in rows:
        proof = decisions[row['id']]
        if (proof.get('status') != 'accepted' or proof.get('role') != 'auxiliary'
                or proof.get('reason') not in ('body_core_attachment', 'joint_body_claim', 'frozen_face_body_bank')
                or not proof.get('person') or row.get('face_person')
                or (row.get('face') and not row.get('face_rejected'))):
            continue
        q = quality(row)
        if q.get('embedding_foreground') != 'full':
            continue
        cue = row['cue']
        from .peer_occupancy import contested_joint
        occupied = record.get('peer_masks', {}).get(row['id'])
        competing = contested_joint(row, proof, peers[cue], decisions)
        if competing or (occupied and occupied['owner'] == proof['person']):
            proof.pop('retry_when', None)
            transition(proof, person=None, status='withheld', role='auxiliary',
                       reason='contested_joint_body' if competing else 'face_in_peer_mask',
                       contested_by=competing or occupied['peer'])
            if not competing:
                proof['peer_mask_coverage'] = occupied
            continue
        switched = False
        # Never turn an optional audit probe into a production veto.
        if (frozen and row.get('_paired_input') and proof['reason'] != 'body_core_attachment'
                and weak(proof)):
            from .paired_consumers import compared
            compared(row)
            if bank is None:
                bank = _prepared_bank(frozen)
            vote = challenge(_prepared_row(row), row['_paired_input'], bank)
            switched = vote['status'] == 'changed'
        reason = contact_risk(proof, q, regions.get(cue, ()), pending.get(cue, ()), len(peers[cue]))
        if (not reason and len(peers[cue]) == 1 and faces.get(cue, set()) - {proof['person']}
                and disconnected_head(row, proof, q, regions.get(cue, ()))):
            reason = 'disconnected_body_closeup'
        if not reason:
            reason = risk(proof, face_region=bool(regions.get(cue)),
                          foreign_face=bool(faces.get(cue, set()) - {proof['person']}),
                          rejected_link=bool(row.get('face_rejected')), overlap=q.get('box_overlap') or 0.,
                          joints=q.get('keypoints'), switched=switched)
        if reason:
            proof.pop('retry_when', None)
            transition(proof, person=None, status='withheld', role='auxiliary', reason=reason)
