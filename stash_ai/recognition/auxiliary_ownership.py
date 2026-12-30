"""Final per-observation abstentions for ambiguous full-frame body queries."""
from collections import defaultdict

from .body_attempts import transition


def weak(proof):
    score, low = proof.get('score'), proof.get('minimum')
    return score is not None and low is not None and score < .15 and low < .075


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


def review(rows, decisions, record, frozen):
    from .body_identity import quality
    from .owner_probe import _prepared_bank, _prepared_row, challenge

    faces = defaultdict(set)
    for cue, person, _ in record.get('unlinked_faces', ()):
        faces[cue].add(person)
    # A linked peer still competes when its own body already occupies this
    # cue. Keep this snapshot immutable while individual claims are withdrawn.
    for row in rows:
        other = decisions[row['id']]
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
        reason = risk(proof, face_region=bool(regions.get(cue)),
                      foreign_face=bool(faces.get(cue, set()) - {proof['person']}),
                      rejected_link=bool(row.get('face_rejected')), overlap=q.get('box_overlap') or 0.,
                      joints=q.get('keypoints'), switched=switched)
        if reason:
            proof.pop('retry_when', None)
            transition(proof, person=None, status='withheld', role='auxiliary', reason=reason)
