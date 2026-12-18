"""Terminal abstentions for risky VTT bank assignments, scoped to a single body."""
from .body_attempts import transition
from .body_numeric import domain


def review(rows, decisions, frozen):
    from .body_identity import quality
    from .owner_probe import challenge, _prepared_bank, _prepared_row
    bank = None
    for row in rows:
        proof = decisions[row['id']]
        if (proof.get('reason') != 'frozen_face_body_bank' or proof.get('status') != 'accepted'
                or proof.get('role') != 'auxiliary'):
            continue
        overlap = quality(row).get('box_overlap') or 0
        disputed = (proof.get('track_blocker') or {}).get('reason') == 'unresolved_partner'
        if proof['score'] < .075 and (disputed or overlap >= .50):
            reason = 'weak_contact_bank'
        elif frozen and row.get('_paired_input') and domain(row) in ('full', 'masked'):
            # The transient audit buffer must never decide a membership.
            if bank is None:
                bank = _prepared_bank(frozen)
            vote = challenge(_prepared_row(row), row['_paired_input'], bank)
            if vote['status'] != 'changed' or any(
                    (vote[side]['margin'] or 0.) <= .05 for side in ('full', 'masked')):
                continue
            reason = 'conflicting_body_inputs'
            proof['owner_probe'] = vote
        else:
            continue
        proof.pop('retry_when', None)
        transition(proof, person=None, role='auxiliary', status='withheld', reason=reason)
