"""Neighbor evidence for a bank winner sensitive to a single witness."""


def unstable(vote, owner):
    if not vote or vote.get('status') != 'changed' or owner is None:
        return
    for side in ('full', 'masked'):
        choice = vote.get(side) or {}
        drop = choice.get('without_anchor') or {}
        if (choice.get('owner') == owner and drop.get('changed') and drop.get('owner')
                and drop['owner'] != owner):
            return side


def paths(graph):
    result = {}
    for chain, _ in graph or ():
        for left, row, right in zip(chain, chain[1:], chain[2:]):
            key = row['id']
            result[key] = (left, right) if key not in result else None
    return result


def neighbors(row, d, decisions, indexed, cuts, settings):
    from .body_identity import independent, quality
    if row['id'] not in indexed:
        return 'missing_path'
    pair = indexed[row['id']]
    if pair is None:
        return 'ambiguous_path'
    left, right = pair
    shot = quality(row).get('view_shot')
    if shot is None or cuts.intersection((row['cue'], right['cue'])):
        return 'cut_or_unknown'
    if d.get('track_blocker') or d.get('contested_by') or d.get('view_exclusion'):
        return 'contested'
    for ref, delta in ((left, -1), (right, 1)):
        if (ref['cue'] != row['cue'] + delta or ref['scan'] != row['scan']
                or quality(ref).get('view_shot') != shot):
            return 'non_adjacent'
        proof = decisions[ref['id']]
        if (not ref.get('face_anchor') or proof.get('role') != 'anchor'
                or proof.get('reason') != 'measured_face_association' or proof.get('status') != 'accepted'):
            return 'missing_anchor'
        if proof.get('person') != d['person']:
            return 'different_owner'
    if len(independent([left, row, right], {'min_appearance_distance': 0, **settings})) != 3:
        return 'duplicate'
    return 'confirmed'
