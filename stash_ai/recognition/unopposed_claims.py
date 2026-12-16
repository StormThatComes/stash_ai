"""Last-pass corroboration of risky bank queries without changing the bank."""
from .body_attempts import transition
from .sparse_claims import defended

# Diagnostic band for otherwise unopposed cosine scores. Never relax configured gates.
WEAK_COSINE = .13


def review(rows, decisions, graph, settings, cuts):
    from .body_identity import quality

    protected = None
    for row in rows:
        d = decisions[row['id']]
        if (d.get('reason') != 'frozen_face_body_bank' or d.get('status') != 'accepted'
                or d.get('role') != 'auxiliary' or row.get('face_person')):
            continue
        unresolved = quality(row).get('query_only_reason') == 'unresolved_single_box'
        weak = (d.get('rival') is None and d.get('runner', -1.) == -1.
                and d.get('score', 1.) < WEAK_COSINE)
        if not unresolved and not weak:
            continue
        if protected is None:
            protected = set(defended(graph, decisions, settings, set(cuts)))
        if row['id'] in protected:
            d['claim_review'] = 'supported_by_both_endpoints'
            continue
        transition(d, person=None, status='withheld', reason='body_owner_unconfirmed',
                   claim_review='unresolved_single_box' if unresolved else 'weak_unopposed_bank',
                   track_blocker=dict(reason='unresolved_partner', cue=row['cue']))
        for key in ('rooted_view', 'rooted_track', 'retry_when'):
            d.pop(key, None)
