"""Re-evaluate a former bank tie only after a real identity alias is present."""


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
