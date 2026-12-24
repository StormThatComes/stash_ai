"""Terminal abstentions for risky VTT bank assignments, scoped to a single body."""
from .body_attempts import transition
from .body_numeric import domain


def review(rows, decisions, frozen, *, graph=None, starts=(), audited=None):
    from .bank_stability import unstable, neighbors, paths
    indexed, cuts = None, set(starts)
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
            from .paired_consumers import compared
            compared(row)
            # The transient audit buffer must never decide a membership.
            reuse = (audited and audited[0] is frozen and
                     audited[1]==frozen.settings.get('mixed_mask_score_penalty',0.) and
                     audited[2].get(row['id']))
            if (reuse and reuse[0] is row and reuse[1] is row['_paired_input']
                    and reuse[2] is row['_vector']):
                vote = reuse[3]
            else:
                if bank is None:
                    bank = _prepared_bank(frozen)
                vote = challenge(_prepared_row(row), row['_paired_input'], bank)
            if vote['status'] != 'changed':
                continue
            strong = all((vote[side]['margin'] or 0.) > .05 for side in ('full', 'masked'))
            status = None
            side = unstable(vote, proof.get('person'))
            if side:
                if indexed is None:
                    indexed = paths(graph)
                status = neighbors(row, proof, decisions, indexed, cuts, frozen.settings)
                proof['bank_stability'] = dict(side=side, neighbors=status, durable=True)
                proof['owner_probe'] = vote
            if strong:
                threshold = frozen.settings.get('match_threshold', proof.get('threshold', 0.))
                side = min(('full','masked'), key=lambda name: vote[name]['score'])
                weak = vote[side]['score'] < threshold
                proof['input_dispute'] = dict(owner=proof.get('person'), side=side,
                    score=vote[side]['score'], threshold=threshold,
                    status='weak_alternative' if weak else 'conflict')
                reason = 'weak_body_alternative' if weak else 'conflicting_body_inputs'
            elif side and status != 'confirmed':
                reason = 'unstable_bank_winner'
            else:
                continue
            proof['owner_probe'] = vote
        else:
            # Transient diagnostic inputs can explain a decision but never veto it.
            side = unstable(proof.get('owner_probe'), proof.get('person'))
            if side:
                if indexed is None:
                    indexed = paths(graph)
                status = neighbors(row, proof, decisions, indexed, cuts, frozen.settings if frozen else {})
                proof['bank_stability'] = dict(side=side, neighbors=status, durable=False)
            continue
        proof.pop('retry_when', None)
        transition(proof, person=None, role='auxiliary', status='withheld', reason=reason)
