"""Score exported Solver Builder constraints without using them as recognition inputs."""
from collections import Counter, defaultdict


def controls(groups, mapping, goals, scenes, *, original=None):
    owners = defaultdict(set)
    cast = defaultdict(set)
    for oid, owner in mapping.items():
        if not owner:
            continue
        if oid in groups:
            owners[groups[oid]].add(owner)
        if oid in scenes:
            cast[scenes[oid]].add(owner)
    result = dict(labelled=len(groups), assigned_labelled=sum(bool(mapping.get(k)) for k in groups))
    expected, covered = defaultdict(set), defaultdict(set)
    totals, retained = Counter(groups.values()), Counter()
    for oid, label in groups.items():
        if oid in scenes:
            expected[label].add(scenes[oid])
        if mapping.get(oid):
            retained[label] += 1
            if oid in scenes:
                covered[label].add(scenes[oid])
    result['labelled_scenes'] = dict(total=sum(map(len, expected.values())),
                                      covered=sum(map(len, covered.values())),
                                      missing_metadata=sum(k not in scenes for k in groups))
    result['per_group'] = [dict(group=label, labelled=totals[label], assigned=retained[label],
                                owners=len(owners[label]), scenes=len(expected[label]),
                                covered_scenes=len(covered[label])) for label in sorted(totals)]
    if original is not None:
        result['original_fragments'] = fragments(groups, original, mapping)
    for field in ('observation_exclusions','positive_observations'):
        total = missing = unassigned = same = unresolved = 0
        for rule in goals.get(field, ()):
            sample = set(rule.get('physical_sample') or rule['requested'])
            available = sample.intersection(mapping)
            actual = {mapping[oid] for oid in available if mapping[oid]}
            total += 1
            if not available:
                missing += 1
            elif not actual:
                unassigned += 1
            elif not owners[rule['group']]:
                unresolved += 1
            elif actual & owners[rule['group']]:
                same += 1
        result[field] = dict(total=total, missing=missing, unassigned=unassigned,
                             unresolved_group=unresolved, assigned_to_group=same,
                             assigned_elsewhere=total-missing-unassigned-unresolved-same)
    limits = goals.get('complete_cast', ())
    result['complete_cast'] = dict(total=len(limits),
        over_limit=sum(len(cast[r['scene']])>r['maximum'] for r in limits))
    excluded = goals.get('scene_exclusions', ())
    result['scene_exclusions'] = dict(total=len(excluded),
        violations=sum(bool(cast[r['scene']] & owners[r['group']]) for r in excluded))
    return result


def fragments(groups, original, mapping):
    """Check all labelled original fragment pairs in linear space and time.

    A source is a group and its original owner. Each source must still be
    represented by a single owner, even if some individual rows now abstain.
    Missing and split sources contribute unresolved pairs, never successes.
    """
    targets = defaultdict(set)
    without_source = 0
    for oid, group in groups.items():
        if not (source := original.get(oid)):
            without_source += 1
            continue
        owners = targets[group, source]
        if current := mapping.get(oid):
            owners.add(current)

    def pairs(count):
        return count * (count - 1) // 2

    def within(keys):
        return sum(pairs(n) for n in Counter(keys).values())

    resolved = [(group, next(iter(owners))) for (group, _), owners in targets.items() if len(owners) == 1]
    same = within(group for group, _ in targets)
    comparable = within(group for group, _ in resolved)
    joined = within(resolved)
    mixed = within(owner for _, owner in resolved) - joined
    different = pairs(len(targets)) - same
    separated = pairs(len(resolved)) - comparable - mixed
    return dict(total=len(targets), missing=sum(not v for v in targets.values()),
                split=sum(len(v) > 1 for v in targets.values()), observations_without_source=without_source,
                same_group=dict(total=same, joined=joined, separated=comparable-joined, unresolved=same-comparable),
                different_group=dict(total=different, separated=separated, joined=mixed,
                                     unresolved=different-separated-mixed))
