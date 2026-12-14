"""Separate coherent tracks only with independent support on both sides."""
from collections import defaultdict


def separate(groups, graph, scores, settings, *, weak=None, audit=None):
    """Untracked rows may query the resulting cores, but never train either one."""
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
        loose = parts.pop(None, [])
        if len(parts) < 2:
            result.append(group)
            continue
        tracks = [p for p in parts.values() if len(independent(p, settings)) >= required]
        info = dict(tracks=len(parts), supported=len(tracks), untracked=len(loose))
        if audit is not None:
            for row in group:
                audit[row['id']] = info
        if len(tracks) != 2:
            info['reason'] = 'support' if len(tracks) < 2 else 'multiple_supported_tracks'
        elif len(parts) != 2 or (loose and weak is None):
            # A third actual path requires its own split decision.
            info['reason'] = 'unresolved_path'
        else:
            left, right = tracks
            between, _ = scores.compare(left, right)
            info['between'] = between
            if between >= floor:
                info['reason'] = 'similar_tracks'
            elif min(scores.compare(p,p)[1] for p in tracks) < max(floor, between + settings['ambiguity_margin']):
                info['reason'] = 'weak_internal_support'
            elif any(scores.compare([r], [s])[0] >= floor for r in left for s in right):
                info['reason'] = 'strong_bridge'
            else:
                info['reason'] = 'separate'
                result.extend(tracks)
                if loose:
                    weak.extend(loose)
                continue
        result.append(group)
    return result
