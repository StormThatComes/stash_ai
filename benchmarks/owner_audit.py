"""Measure probe coverage of Builder sample exclusions in a fragmentation archive."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile


def summarize(archive, profile=None):
    linked = defaultdict(set)
    with ZipFile(archive) as report:
        goals = json.loads(report.read('goals.json'))['observation_exclusions']
        for index, goal in enumerate(goals):
            for oid in goal['physical_sample']:
                linked[oid].add(index)
        samples = defaultdict(list)
        counts = Counter()
        for line in report.open('observations.jsonl'):
            row = json.loads(line)
            if row['kind'] != 'body':
                continue
            probe = row.get('quality', {}).get('foreground_probe') or {}
            owner = (row.get('decision') or {}).get('owner_probe') or {}
            status = owner.get('status', 'not_compared')
            counts[status] += 1
            for index in linked.get(row['id'], ()):
                samples[index].append((probe, owner, row.get('scene'), row.get('cue')))
    outcomes, details = Counter(), []
    for index in range(len(goals)):
        entry = dict(exclusion=index+1)
        bodies = samples[index]
        if len(bodies) != 1:
            status = 'ambiguous_sample' if bodies else 'no_retained_body'
        else:
            probe, owner, scene, cue = bodies[0]
            entry.update(scene=scene, cue=cue)
            status = owner.get('status', 'not_compared')
            entry['probe'] = probe.get('status', 'not_measured')
            for domain in ('masked', 'full'):
                if domain in owner:
                    side = owner[domain]
                    entry[domain] = dict(has_rival=side.get('rival') is not None, margin=side.get('margin'))
        outcomes[status] += 1
        details.append(dict(entry, status=status))
    result = dict(exclusions=len(goals), outcomes=outcomes, all_bodies=counts, details=details)
    result['input_probe'] = Counter(x['probe'] for x in details if 'probe' in x)
    result['without_rival'] = {d:sum(d in x and not x[d]['has_rival'] for x in details)
                               for d in ('full', 'masked')}
    if profile is not None:
        with open(profile, encoding='utf-8-sig') as source:
            data = json.load(source)
        counters = data.get('inference_profile', {}).get('counts', {})
        stages = data.get('stages', {})
        result['run_cost'] = dict(
            forwards=counters.get('body_foreground_probe_calls'),
            inputs=counters.get('body_foreground_probe_inputs'),
            stages={k:{m:stages[k].get(m) for m in ('calls', 'total_s', 'errors')}
                    for k in ('body_foreground_probe', 'body_foreground_batch') if k in stages})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--profile')
    args = parser.parse_args()
    print(json.dumps(summarize(args.archive, args.profile), indent=2))
