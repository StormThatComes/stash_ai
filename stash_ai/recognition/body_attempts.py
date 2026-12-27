"""Retain the evidence for a superseded body comparison with its own outcome."""

COMPARISON_FIELDS = (
    'claim_check', 'attachment_blocker', 'candidate_owner', 'query_owner', 'score', 'minimum',
    'runner', 'rival', 'rival_evidence', 'bank_evidence', 'threshold', 'cohesion_threshold', 'required_margin',
    'reference_count', 'witness_ids', 'independent_support', 'required_support',
    'failed_checks', 'certified_floor', 'anchor_keypoint_rules', 'local_anchor_reason', 'entrant_score', 'roster_context',
)


def transition(proof, **outcome):
    if all(proof.get(key) == outcome.get(key, proof.get(key)) for key in ('reason', 'status', 'person')):
        proof.update(outcome)
        return
    previous = {key: proof[key] for key in ('reason', 'status', 'person', 'role') if key in proof}
    for key in COMPARISON_FIELDS:
        if key in proof:
            previous[key] = proof.pop(key)
    if previous.get('reason'):
        proof.setdefault('previous_attempts', []).append(previous)
    proof.update(outcome)


def terminal(proof):
    """Project older in-place recoveries without inventing overwritten measurements."""
    if 'previous_attempts' in proof:
        return proof
    reason = proof.get('reason')
    legacy_joint = reason == 'joint_body_claim' and 'query_owner' in proof
    if not legacy_joint and reason not in ('scene_body_attachment', 'body_confirmed_core_attachment'):
        return proof
    previous = {key: proof[key] for key in ('attachment_blocker', 'candidate_owner', 'query_owner',
                                            'anchor_keypoint_rules', 'independent_support',
                                            'required_support', 'certified_floor') if key in proof}
    if legacy_joint:
        previous.update({key: proof[key] for key in ('runner', 'threshold', 'required_margin') if key in proof})
    if legacy_joint or reason == 'scene_body_attachment':
        previous.update({key: proof[key] for key in ('minimum', 'rival', 'cohesion_threshold',
                                                     'reference_count') if key in proof})
    if not previous:
        return proof
    projected = {key: value for key, value in proof.items() if key not in previous}
    projected['previous_attempts'] = [previous]
    return projected
