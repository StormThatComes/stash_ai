"""One strong rival can only lose authority through independent physical evidence."""
import json
from .fragment_claim_review import contradicts
from .models import checked_detection


def challenge(rows, decisions, limit):
    from .merged_rivals import margin_attempt
    suspects = set()
    for d in decisions.values():
        proof = margin_attempt(d)
        if not proof:
            continue
        rival = proof.get('rival_evidence', {})
        if (rival.get('would_pass_margin') and rival.get('independent_support') == 1
                and rival.get('owner_admissible') is False and rival.get('witness')):
            suspects.add(rival['witness'])
    if not suspects:
        return
    for row in rows:
        if row['id'] not in suspects or row.get('_contact_correction'):
            continue
        d = decisions[row['id']]
        if (d.get('role')!='anchor' or d.get('status')!='accepted' or d.get('view_exclusion')
                or d['reason']!='measured_face_association' or row.get('face_rejected')):
            continue
        try:
            face = checked_detection(json.loads(row.get('linked_geometry') or '[]'))
        except (ValueError,TypeError):
            continue
        # The number of lost queries is never a reason to remove a rival.
        if contradicts(row,[face],limit):
            d['view_exclusion'] = dict(reason='singleton_head_mismatch')
