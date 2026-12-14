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


def supplement(query, ranking, modes, confirmed, decisions):
    """Use additional original, confirmed scene modes only on the recovery pass."""
    from .body_identity import independent
    settings = modes.settings
    floor = max(settings['match_threshold'], settings['cohesion_threshold'])
    result = []
    lineage = decisions[query['id']].get('anonymous_fragment')
    for entry in ranking:
        mean, low, owner, bank, valid, peak = entry
        if valid or owner not in confirmed or peak < floor or len(modes.modes[owner]) < 2:
            result.append(entry)
            continue
        pool = []
        for mode in modes.modes[owner]:
            if modes.scores.compare([query], mode)[1] < floor:
                continue
            for row in mode:
                d = decisions[row['id']]
                if (d['status']=='accepted' and d['person']==owner and d['role']=='anchor'
                        and d['reason'] in ('body_scene_core','measured_face_association')
                        and row['id']!=query['id'] and row['cue']!=query['cue']
                        and (not lineage or lineage!=d.get('anonymous_fragment'))):
                    pool.append(row)
        refs = independent(pool,settings)
        if (len(refs)>=settings['attach_min_support'] and len(independent([query,*refs],settings))>len(refs)):
            # Use the weakest individual score as the vote, retaining the original rival ceiling.
            minimum = modes.scores.compare([query],refs)[1]
            entry = (minimum,minimum,owner,refs,minimum>=floor,peak)
        result.append(entry)
    return sorted(result, key=lambda e:(-e[0], e[2]))


def commit(rows, decisions, proposed, settings, scores):
    """Require independent track support and a unanimous full-track owner before publishing."""
    from .body_identity import independent
    from .body_attempts import transition
    tracks = defaultdict(list)
    for r in rows:
        d = decisions[r['id']]
        if d['reason']=='anonymous_body_track' and d.get('person'):
            tracks[d.get('anonymous_fragment') or d['person']].append(r)
        elif d.get('anonymous_fragment') and d['status']=='withheld':
            tracks[d['anonymous_fragment']].append(r)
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
