"""Non-nominating checks on the original members of an already dense face graph."""
from math import isfinite

from .inspection_runtime import check_cancelled


MIN_DENSE_OWNERS = 8


def sparse_pair(pair, a, b, graph, people, pairs, config):
    """Two sparse endpoints need direct support from the dense interior on both sides."""
    from .strict_cohorts import strong
    face, grouping = config.data['recognition'], config.data['clustering']
    required = max(2, face['min_merge_support'], grouping['view_min_support'])
    margin = min(.01, face['ambiguity_margin'] / 2)
    if (len(people) < MIN_DENSE_OWNERS or b in graph[a] or not graph[a] & graph[b]
            or not all(map(isfinite, (pair.mean, pair.peak, pair.minimum, pair.tail)))
            or min(pair.support) < required or max(pair.support) > 2 * required
            or pair.minimum < -.05 or pair.tail < -.03
            or pair.mean < max(.04, config.data['sapiensid']['matching']['face_floor']) - margin
            or pair.peak < max(.10, grouping['view_cohesion_threshold'])):
        return
    support = {}
    for owner in (a, b):
        # Use original strong edges to well-connected owners, never another
        # inferred agreement or a large number of votes from just one owner.
        trusted = []
        for other in sorted(graph[owner]):
            edge = pairs[tuple(sorted((owner,other)))]
            if (2 * len(graph[other]) >= len(people) and strong(edge, config)
                    and edge.peak >= face['match_threshold'] + face['ambiguity_margin']):
                trusted.append(other)
        if len(trusted) < 3 or not any(
                max(pairs[tuple(sorted((owner,q)))].support) >= 4 * required for q in trusted):
            return
        support[owner] = trusted
    return support


def isolated_minimum(link, left, right, score, evidence, config):
    """Bound a single poor body comparison, checking every other pairing."""
    settings = config.data['sapiensid']['global_matching']
    face, grouping = config.data['recognition'], config.data['clustering']
    indices = getattr(score, 'indices', None)
    if (not indices or not all(map(isfinite, score)) or not link.get('decisive') or link.get('withdrawals')
            or min(link.get('support', (0,))) < 8
            or link.get('mean', -1.) < max(.30, face['match_threshold'] + face['ambiguity_margin'])
            or link.get('minimum', -1.) < max(.05, grouping['view_cohesion_threshold'])
            or score[0] < max(.30, settings['match_threshold'])
            or score[1] < -.05 - min(.01, face['ambiguity_margin']/2)):
        return
    for side in (left, right):
        # No missing, capped, duplicated or inherited veto witnesses.
        if (len(side['cores']) != 1 or len({r['id'] for r in side['refs']}) != side['support'] or len(side['refs']) != side['support']
                or side['support'] < max(8, settings['min_support'])
                or sorted(r['id'] for r in side['cores'][0]) != sorted(r['id'] for r in side['refs'])):
            return
    i, j = indices
    a, b = left['refs'], right['refs']
    if not (0 <= i < len(a) and 0 <= j < len(b)):
        return
    other_a, other_b = a[:i]+a[i+1:], b[:j]+b[j+1:]
    check_cancelled()
    parts = [evidence.compare(x,y) for x,y in (
        ([a[i]],other_b), (other_a,[b[j]]), (other_a,other_b))]
    floor = max(0., settings['cohesion_threshold'])
    if (any(not (mean >= floor and low >= -.05) for mean,low in parts)
            or parts[-1][0] < max(.30, settings['match_threshold'])):
        return
    return dict(observations=[a[i]['id'],b[j]['id']], remaining_minimum=min(p[1] for p in parts),
                row_mean=parts[0][0], column_mean=parts[1][0])
