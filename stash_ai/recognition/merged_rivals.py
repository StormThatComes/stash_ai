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


def view_bindings(db, targets, wanted):
    """Only committed replay redirects to live, unambiguous owners may discharge a veto."""
    from .database import encoded
    from collections import defaultdict
    if not targets or not wanted:
        return {}
    redirects = defaultdict(set)
    # Query only the final candidates of confirmed banks in this scene.
    for source,target in db.execute("""
        SELECT json_extract(r.value,'$.mapped'),c.person
        FROM candidates c JOIN json_each(c.payload,'$.final_view_review') r
        WHERE c.person IN (SELECT value FROM json_each(?))
          AND c.status='accepted' AND json_extract(r.value,'$.reason')='applied'
          AND json_extract(r.value,'$.simulated')=0
          AND json_extract(r.value,'$.current')=c.person
          AND json_extract(r.value,'$.mapped') IN (SELECT value FROM json_each(?))
          AND NOT EXISTS (SELECT 1 FROM members m WHERE m.person=json_extract(r.value,'$.mapped'))
          AND NOT EXISTS (SELECT 1 FROM identity_merges i WHERE i.source=json_extract(r.value,'$.mapped'))
          AND NOT EXISTS (SELECT 1 FROM identity_merges i WHERE i.source=c.person)
          AND EXISTS (SELECT 1 FROM members m WHERE m.person=c.person)
        """,(encoded(sorted(targets)),encoded(sorted(wanted)))):
        redirects[source].add(target)
    return {k:next(iter(v)) for k,v in redirects.items() if len(v)==1}


def view_anchor(db,row,proof,allowed,bindings):
    """Check strict face membership again. An attachment cannot bootstrap a bank."""
    from .reference_roles import strict_sql
    source = proof.get('person')
    if not (source in allowed and source in bindings and bindings[source]==row['person']
            and row.get('face') and row['status']=='accepted' and row['role']=='auxiliary'
            and proof.get('status')=='accepted' and proof.get('role')=='anchor'
            and proof.get('reason')=='measured_face_association' and not proof.get('view_exclusion')
            and proof.get('reference_scope')!='scene'):
        return False
    return bool(db.execute('SELECT 1 FROM members m JOIN observations o ON o.id=m.observation '
                           'WHERE m.person=? AND o.id=? AND o.rejected IS NULL AND '+strict_sql(),
                           (row['person'],row['face'])).fetchone())
