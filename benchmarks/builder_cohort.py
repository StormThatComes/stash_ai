"""Align reviewed groups without assuming that either group or owner IDs persist."""
from collections import Counter, defaultdict


def _unique(votes):
    top = votes.most_common(2)
    if top and (len(top) == 1 or top[0][1] > top[1][1]):
        return top[0][0]


def _pairs(counts):
    return sum(n * (n - 1) // 2 for n in counts.values())


def _metrics(rows):
    groups = Counter()
    before, after, both = Counter(), Counter(), Counter()
    for left, right in rows:
        key = left['group']
        groups[key] += 1
        before[key, left['member']] += 1
        after[key, right['member']] += 1
        both[key, left['member'], right['member']] += 1
    return dict(samples=len(rows), groups=len(groups), before_excess=len(before)-len(groups),
                after_excess=len(after)-len(groups), possible_pairs=_pairs(groups),
                before_pairs=_pairs(before), after_pairs=_pairs(after), retained_pairs=_pairs(both))


def _coverage(occupied):
    counts = Counter()
    for records in occupied.values():
        for row in records:
            if row['kind'] != 'body':
                continue
            probe = row.get('probe') or {}
            full, masked = [(probe.get(k) or {}).get('owner') for k in ('full', 'masked')]
            if full and masked:
                counts['agree' if full == masked else 'disagree'] += 1
            else:
                counts['incomplete' if probe else 'missing'] += 1
    return {k: counts[k] for k in ('agree', 'disagree', 'missing', 'incomplete')}


def audit(matches, previous, current, flags):
    votes = defaultdict(Counter)
    for left, right in matches:
        if right['group'] is not None:
            votes[left['group']][right['group']] += 1
    candidates = {key: _unique(value) for key, value in votes.items()}
    incoming = Counter(candidates.values())
    stable, changes = [], []
    omitted = Counter()
    for left, right in matches:
        key = left['group']
        target = candidates.get(key)
        if right['group'] is None:
            reason = 'unreviewed_group'
        elif target is None or incoming[target] != 1:
            reason = 'ambiguous_group_mapping'
        elif target != right['group']:
            reason = 'group_changed'
            changes.append(dict(scene=right['scene'], cue=right['cue'], kind=right['kind'],
                                observation=right['id'], previous_group=key,
                                expected_group=target, actual_group=right['group']))
        else:
            stable.append((left, right))
            continue
        flags[right['id']].add(reason)
        omitted[reason] += 1
    fixed = _metrics(stable)
    fixed['by_kind'] = {kind: _metrics([p for p in stable if p[0]['kind'] == kind])
                        for kind in ('face', 'body')}
    fixed['by_group'] = {key: _metrics([p for p in stable if p[0]['group'] == key])
                         for key in votes if candidates[key] is not None and incoming[candidates[key]] == 1}
    return dict(fixed=fixed, omitted=dict(omitted), group_changes=changes,
                owner_probe=dict(before=_coverage(previous), after=_coverage(current)))
