"""Re-evaluate a former bank tie only after a real identity alias is present."""


def margin_attempt(proof):
    """The latest bank comparison is authoritative. Never search past a later failure."""
    bank = 'ambiguous_or_insufficient_face_body_bank'
    if proof.get('reason') == 'anonymous_body_track':
        proof = next((p for p in reversed(proof.get('previous_attempts', ()))
                      if p.get('reason') == bank), {})
    if proof.get('reason') == bank and proof.get('failed_checks') == ['margin']:
        return proof


def resolved(proof, canonical):
    if (proof.get('reason') != 'ambiguous_or_insufficient_face_body_bank'
            or proof.get('failed_checks') != ['margin']):
        return None
    left, right = proof.get('query_owner'), proof.get('rival')
    if not left or not right or left == right:
        return None
    owner = canonical(left)
    return owner if owner == canonical(right) else None


def original_anchor(row, proof, allowed, canonical):
    """Only original anchors downgraded by this confirmed body merge may vote."""
    link = proof.get('global_merge') or {}
    source, target = link.get('source'), link.get('target')
    return (link.get('route') == 'body_global' and source in allowed and source != target
            and target == row.get('person') and row.get('role') == 'auxiliary'
            and row.get('status') == 'accepted' and proof.get('role') == 'anchor'
            and proof.get('person') == source and proof.get('status') == 'accepted'
            and proof.get('reason') == 'measured_face_association'
            and proof.get('reference_scope') != 'scene' and not proof.get('view_exclusion')
            and canonical(source) == target)
