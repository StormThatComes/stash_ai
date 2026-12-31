"""Score exported Solver Builder constraints without using them as recognition inputs."""
from collections import defaultdict


def controls(groups, mapping, goals, scenes):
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
