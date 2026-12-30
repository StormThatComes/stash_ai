"""Check an independent replay against the original Builder evidence and controls.

Run python -m benchmarks.verify_fragmentation before.zip after.zip. Input IDs
may be rebound. A withheld exclusion is reported as an abstention and never
counted as a correct reassignment. No thresholds are learned from the labels.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from zipfile import ZipFile

from benchmarks.fixed_controls import Addresses, location, samples


def _read(path):
    addresses = Addresses()
    records = {}
    counts = Counter()
    scene_owners = defaultdict(set)
    with ZipFile(path) as archive:
        scenes = json.loads(archive.read('scenes.json'))
        if not scenes or not all(s['complete'] and not s.get('superseded_since_run') for s in scenes):
            raise ValueError('Require complete, current scans in both archives.')
        for row in samples(archive):
            loc = location(row)
            addresses.add(row,loc)
            counts[loc] += 1
            owner = row.get('member')
            if owner:
                scene_owners[row['scene']].add(owner)
            anchor = row.get('strict_authority') or (row.get('decision') or {}).get('role') == 'anchor'
            if row['id'] in records:
                raise ValueError('Repeated observation ID.')
            records[row['id']] = (loc, owner, bool(anchor), (row.get('quality') or {}).get('kim'))
    return (sorted((s['scene'],s['total']) for s in scenes), records, addresses, counts, scene_owners)


def evaluate(baseline, candidate):
    with ZipFile(baseline) as archive:
        goals = json.loads(archive.read('goals.json'))
        pairs = [json.loads(row) for row in archive.open('pairs.jsonl')]
    if any(goals.get(k) for k in ('splits','physical_pairs','scene_exclusions','positive_observations')):
        raise ValueError('This check is for identity groups and observation exclusions only.')
    labels = {m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
    if (not labels or len(labels) != sum(len(g['members']) for g in goals['groups'])
            or any(g.get('excluded_members') or not g['members'] for g in goals['groups'])):
        raise ValueError('Every group must have unique, active source identities.')
    scenes, before, sources, old_counts, _ = _read(baseline)
    updated, after, targets, new_counts, scene_owners = _read(candidate)
    if scenes != updated:
        raise ValueError('The comparison requires the same scenes and cue counts.')
    locations = {r[0]:r for r in after.values() if r[0]}

    def current(oid):
        loc, _, _, kim = before.get(oid,(None,None,None,None))
        if not loc or old_counts[loc]!=1:
            return None, 'unverified'
        dest = targets.resolve(sources.freeze(loc), locations)
        if not dest or new_counts[dest]!=1 or locations[dest][3]!=kim:
            return None, 'unverified'
        owner = locations[dest][1]
        return owner, 'assigned' if owner else 'abstained'

    excluded = {i:lab['group'] for lab in goals.get('observation_exclusions',())
                for i in lab.get('physical_sample') or lab['requested']}
    retained, owners, expected = defaultdict(set), defaultdict(set), defaultdict(set)
    coverage, actual = set(), set()
    lost, unknown = Counter(), Counter()
    for oid,(loc,source,anchor,_) in before.items():
        if oid in excluded or source not in labels:
            continue
        owner, status = current(oid)
        if status=='unverified':
            unknown[source] += 1
        if not loc:
            continue
        cue = loc[:2]
        coverage.add((labels[source],loc[0]))
        if anchor:
            expected[source].add(cue)
        if owner:
            owners[source].add(owner)
            actual.add((labels[source],loc[0]))
            if anchor:
                retained[source].add(cue)
        else:
            lost[source] += 1

    policy = goals.get('policy') or {}
    required = max(2,policy.get('minimum_core_support',2))
    keep = max(.8,1-policy.get('core_outlier_fraction',.2))
    mapped = {}
    errors = []
    for source in sorted(labels):
        if (len(owners[source]) != 1 or len(retained[source]) < required
                or len(retained[source]) < keep * len(expected[source])):
            errors.append(source)
        else:
            mapped[source] = next(iter(owners[source]))
    groups = defaultdict(set)
    for source, group in labels.items():
        groups[group].update(owners[source])
    inverse = defaultdict(set)
    for group, values in groups.items():
        for value in values:
            inverse[value].add(group)
    mixed = sum(len(groups)>1 for groups in inverse.values())
    outside = set()
    for oid,(_,source,_,_) in before.items():
        if oid not in excluded and source and source not in labels:
            owner,_ = current(oid)
            if owner in inverse:
                outside.add(source)
    controls = defaultdict(Counter)
    declared = set()
    for p in pairs:
        a,b = p['people']
        kind = p['relation']
        if kind not in ('same_person_goal','different_group_control'):
            raise ValueError('Unknown pair relation.')
        same = kind == 'same_person_goal'
        if a == b or (labels[a] == labels[b]) != same:
            raise ValueError('Inconsistent baseline pair.')
        key = tuple(sorted((a,b)))
        if key in declared:
            raise ValueError('Repeated baseline pair.')
        declared.add(key)
        outcome = ('unverified' if a not in mapped or b not in mapped else
                   'pass' if (mapped[a] == mapped[b]) == same else 'fail')
        controls[kind][outcome] += 1
    missing_pairs = sum(labels[a]==labels[b] and (a,b) not in declared
                        for a,b in combinations(sorted(labels),2))
    exclusions = Counter()
    for item in goals.get('observation_exclusions',()):
        outcomes = set()
        for oid in item.get('physical_sample') or item['requested']:
            owner, status = current(oid)
            if owner:
                status = ('violation' if item['group'] in inverse[owner] else
                          'reassigned' if len(inverse[owner])==1 else 'unverified')
            outcomes.add(status)
        exclusions[next(k for k in ('violation','unverified','reassigned','abstained') if k in outcomes)] += 1
    over = [x['scene'] for x in goals.get('complete_cast',())
            if len(scene_owners[x['scene']])>x['maximum']]
    excess = sum(max(0,len(ids)-1) for ids in groups.values())
    lost_scenes = sorted(coverage-actual)
    ok = not (errors or mixed or outside or excess or missing_pairs or lost_scenes or over or
              exclusions['violation'] or exclusions['unverified'] or
              any(c['unverified'] or c['fail'] for c in controls.values()))
    return dict(passed=ok, pairs=dict(controls), missing_pairs=missing_pairs,
                groups=len(groups), excess=excess, different_groups_sharing_an_owner=mixed,
                scene_coverage=len(actual), missing_group_scenes=lost_scenes,
                cast_over_limit=over, unresolved_or_split_sources=errors, unlabelled_sources_joined=len(outside),
                exclusions=exclusions,
                unmatched_samples=sum(unknown.values()), lost_or_unverified_samples=sum(lost.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    args = parser.parse_args()
    result = evaluate(args.baseline,args.candidate)
    print(json.dumps(result,indent=2,sort_keys=True))
    raise SystemExit(0 if result['passed'] else 1)
