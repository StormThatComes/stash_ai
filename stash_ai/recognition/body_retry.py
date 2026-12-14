"""Bounded second look at previously unresolved body queries."""
from collections import Counter, defaultdict


def failures(proof):
    tests = [('score',proof['score'],proof['threshold']),
             ('minimum',proof['minimum'],proof['cohesion_threshold']),
             ('support',proof['independent_support'],proof['required_support']),
             ('margin',proof['score']-proof['runner'],proof['required_margin'])]
    return [reason for reason,measured,limit in tests if measured<limit]


def locked(rows, decisions):
    # A previous inferred winner must not be displaced by a retried query.
    occupied = defaultdict(set)
    certain = defaultdict(set)
    for r in rows:
        d=decisions[r['id']]
        if d['status']=='accepted' and d['person'] is not None:
            occupied[r['cue']].add(d['person'])
            if d['reason']=='measured_face_association':
                certain[r['cue']].add(d['person'])
    return occupied, certain


def retryable(row, proof, certain):
    if proof['status']=='provisional':
        return proof['reason']=='anonymous_body_track' and bool(proof['person'])
    if proof['status']!='withheld':
        return False
    if proof['reason']=='ambiguous_or_insufficient_face_body_bank':
        return 'support' in proof.get('failed_checks',())
    if proof['reason']=='body_copresence_conflict' and not row.get('face'):
        previous = proof.get('previous_attempts') or [{}]
        return previous[-1].get('person') in certain[row['cue']]
    return False


def commit(rows, decisions, proposed, settings, scores):
    """Require independent track support and a unanimous full-track owner before publishing."""
    from .body_identity import independent
    from .body_attempts import transition
    tracks = defaultdict(list)
    for r in rows:
        d = decisions[r['id']]
        if d['reason']=='anonymous_body_track' and d.get('person'):
            tracks[d['person']].append(r)
    claims = Counter((proposed[r['id']]['person'], r['cue']) for r in rows if r['id'] in proposed)
    keep = {r['id'] for r in rows if r['id'] in proposed and claims[proposed[r['id']]['person'],r['cue']]==1}
    for owner, track in tracks.items():
        ids = {r['id'] for r in track}
        if not ids & keep:
            continue
        if (not ids <= keep or len({proposed[i]['person'] for i in ids})!=1
                or len(independent(track, settings))<max(2,settings['attach_min_support'])
                or any(scores.compare([r],track)[1] < settings['cohesion_threshold'] for r in track)):
            keep.difference_update(ids)
        else:
            for i in ids:
                proposed[i].update(anonymous_fragment=owner, fragment_size=len(ids))
    for oid in sorted(keep):
        transition(decisions[oid], **proposed[oid])
