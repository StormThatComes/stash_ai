"""Separate coherent tracks only with independent support on both sides."""
from collections import defaultdict


def separate(groups, graph, scores, settings):
    from .body_identity import independent
    if not graph:
        return groups
    lane = {r['id']: i for i,(chain,_) in enumerate(graph) for r in chain}
    result = []
    floor = settings['match_threshold'] + settings['ambiguity_margin']
    required = max(2, settings['min_support'])
    for group in groups:
        parts = defaultdict(list)
        for r in group:
            parts[lane.get(r['id'])].append(r)
        if (len(parts) != 2 or None in parts or
                any(len(independent(p, settings)) < required for p in parts.values())):
            result.append(group)
            continue
        left,right = parts.values()
        # Require a full margin of separation from the weakest internal link.
        # A strong bridge across the tracks is evidence against a split.
        between, _ = scores.compare(left, right)
        if (between >= floor or min(scores.compare(p,p)[1] for p in (left,right))
                < max(floor, between + settings['ambiguity_margin'])
                or any(scores.compare([r], [s])[0] >= floor for r in left for s in right)):
            result.append(group)
            continue
        result.extend((left, right))
    return result
