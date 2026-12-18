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


def verify(groups, mean_only, scores, settings, decisions, audit):
    """Check each seed against independent peers before assigning body origins."""
    from .body_identity import independent
    from .scene_body_anchors import distinct_references

    result = []
    floor, cohesion = settings['match_threshold'], settings['cohesion_threshold']
    for group in groups:
        if not any(r['id'] in mean_only for r in group):
            result.append(group)
            continue
        while group:
            # One frozen vote set per round. Never let a sample raise its own
            # mean, even through a repeated crop at a different cue.
            votes = independent(group, settings)
            if len(votes) < 2:
                for row in group:
                    audit[row['id']] = dict(reason='insufficient_independent_support', reference_count=0)
                break
            keep = []
            for row in group:
                refs = list(distinct_references(row, votes, settings))
                proof = dict(reference_count=len(refs), threshold=floor, cohesion_threshold=cohesion)
                audit[row['id']] = proof
                if refs:
                    mean, minimum = scores.compare_query(row, refs)
                    proof.update(score=mean, minimum=minimum)
                    if mean >= floor and minimum >= cohesion:
                        proof['reason'] = 'confirmed'
                        keep.append(row)
                        continue
                    proof['reason'] = 'weak_mean' if mean < floor else 'weak_minimum'
                else:
                    proof['reason'] = 'no_independent_peer'
                decisions[row['id']] = dict(person=None, status='withheld', role='auxiliary',
                    reason='body_core_inconsistent', witness_ids=[r['id'] for r in refs[:8]],
                    **{k: v for k, v in proof.items() if k != 'reason'})
            if len(keep) == len(group):
                break
            # Removing a bridge may invalidate another member's evidence.
            group = keep
        if group:
            result.append(group)
    return result
