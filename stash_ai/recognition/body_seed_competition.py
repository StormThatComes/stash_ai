"""Contradictions between simultaneous anonymous bodies in permissive policies."""
from collections import defaultdict
from functools import lru_cache

from .body_identity import independent
from .body_numeric import body_similarity
from .foreground_identity import active, evidence
from .unopposed_claims import WEAK_COSINE


def permissive(settings):
    # The low-cosine diagnostic band is already used by the face/body bank.
    return (active(settings)
            and max(settings['match_threshold'], settings['cohesion_threshold']) < WEAK_COSINE)


def competition(rows, settings, scores):
    """Veto a seed edge only when the opposite pairing repeats in a third cue."""
    if not permissive(settings) or len(rows) < 6:
        return None
    by_cue = defaultdict(list)
    by_id = {}
    # Bound this additional comparison pass. All rows still enter the normal solver.
    if len(rows) > settings.get('contact_max_cues', 12):
        return None
    for row in rows:
        if not row.get('face_person') and row.get('_face_vector') is None and evidence(row):
            by_id[row['id']] = row
            by_cue[row['cue']].append(row['id'])
    if sum(len(ids) >= 2 for ids in by_cue.values()) < 3:
        return None
    # Same strict appearance standard as the masked torso pair check.
    gap = max(.2, 2 * settings['ambiguity_margin'])

    @lru_cache(maxsize=1024)
    def score(a, b):
        return body_similarity(scores, by_id[a], by_id[b])

    def witness(ids, own, rivals):
        found = False
        for oid in ids:
            direct = min(score(oid, ref) for ref in own)
            if (direct >= .7 and direct >= max(score(oid, ref) for ref in rivals) + gap
                    and len(independent([by_id[x] for x in (*own, oid)], settings)) == 3):
                if found:
                    return False
                found = True
        return found

    @lru_cache(maxsize=1024)
    def contradicted(left, right):
        i, j = by_id[left]['cue'], by_id[right]['cue']
        for a in by_cue[i]:
            if a == left:
                continue
            for b in by_cue[j]:
                if b == right:
                    continue
                direct = min(score(left, b), score(right, a))
                cross = max(score(left, right), score(a, b), score(left, a), score(right, b))
                if direct < max(.7, cross + gap):
                    continue
                for cue, peers in by_cue.items():
                    if (cue not in (i, j) and len(peers) >= 2
                            and witness(peers, (left, b), (a, right))
                            and witness(peers, (a, right), (left, b))):
                        return True
        return False

    def allows(row, group):
        return row['id'] not in by_id or not any(
            ref['id'] in by_id and contradicted(row['id'], ref['id']) for ref in group)
    return allows


def protect_occupied(proposals, by_cue, lookup, decisions, settings):
    """A weak roster claim must not evict an existing, strongly supported body."""
    if not permissive(settings):
        return
    gap = max(.2, 2 * settings['ambiguity_margin'])
    for oid, (mean, owner, *_) in list(proposals.items()):
        row = lookup[oid]
        if row.get('_face_vector') is not None:
            continue
        for peer in by_cue[row['cue']]:
            d = decisions[peer['id']]
            if (d.get('person') == owner and d.get('status') == 'accepted'
                    and d.get('reason') == 'body_core_attachment'
                    and d.get('reference_count', 0) >= 2
                    and d.get('minimum', -1.) >= max(.7, mean + gap)):
                proposals.pop(oid)
                break
