"""Shadow anchor admission. Never mutate collected risk flags or live banks."""
from .person_anchor import anchor_gate
from .pose_policy import anchor_sql
from .reference_roles import strict_sql


def linked_only(db, scan, row, clustering):
    # A second detection is a veto even when it has no identity yet.
    faces = db.execute(
        'SELECT o.id,m.person,' + strict_sql() + ' AS authority,' + anchor_sql('o', clustering) +
        ' AS qualified FROM observations o LEFT JOIN members m ON m.observation=o.id '
        'WHERE o.scan=? AND o.cue=? AND o.rejected IS NULL LIMIT 2', (scan, row['cue'])).fetchall()
    return (len(faces) == 1 and faces[0]['id'] == row['face'] and faces[0]['person'] == row['person']
            and bool(faces[0]['authority'] and faces[0]['qualified']))


def assess(metadata, person, decision, current, body, confirmed):
    q = metadata.get('quality') or {}
    review = q.get('single_box_review') or {}
    if review.get('signal') != 'unsupported_area':
        return None
    fraction = review.get('unsupported_fraction')
    if type(fraction) not in (int, float) or not .20 <= fraction < .30:
        return 'outside_band'
    if not current or not decision or not decision.get('policy_matches_current'):
        return 'stale'
    if not q.get('query_only') or q.get('query_only_reason') != 'unresolved_single_box':
        return 'other_gate'
    ref = person.get('pose_refinement') or {}
    trace = ref.get('rf_pose') or {}
    if (q.get('detected_people') != 1 or q.get('expected_people', 1) != 1 or q.get('box_overlap')
            or q.get('overlap') or q.get('collection_failures') or not ref.get('mask_valid')
            or ref.get('mask_conflict') or ref.get('contact_pose_recovered')
            or ref.get('foreign_core_points') or ref.get('foreign_prompt_hits')
            or trace.get('contact_signals') or ref.get('rf_limb_check', {}).get('result') == 'unresolved'
            or decision.get('track_blocker') or decision.get('view_exclusion')):
        return 'conflict_or_invalid'
    if (decision.get('status') != 'accepted' or decision.get('reason') != 'measured_face_association'
            or not decision.get('owner') or not confirmed()):
        return 'unconfirmed_face'
    if not person.get('keypoints'):
        return 'missing_pose'
    # Do not let the same face supply missing joints. Preserve all remaining
    # gates, including the configured masked KIM and minimum source resolution.
    settings = dict(body['identities'], anchor_face_landmark_fallback={})
    trial = dict(metadata, person=person, quality=dict(q, query_only=False))
    result = anchor_gate(trial, settings, collection=body['collection'])
    return 'would_qualify' if result['eligible'] else result['reason']
