"""Report model costs and direct mask outcomes against explicit Builder labels."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from .fixed_controls import samples

MODELS = ('rtmo', 'parts', 'sam3d', 'fov')


def label_sets(goals, name):
    labels = defaultdict(set)
    for entry in goals.get(name, []):
        for oid in entry.get('physical_sample') or entry.get('requested', []):
            labels[oid].add(entry['group'])
    return labels


def read(path):
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
        positive = label_sets(goals, 'positive_observations')
        negative = label_sets(goals, 'observation_exclusions')
        costs = {run['run']:run.get('contact_profile')
                 for run in json.loads(archive.read('runs.json'))['retained']}
        for_index = {}
        for r in samples(archive):
            if r['kind'] != 'body':
                continue
            oid = r['id']
            goal = positive.get(oid, set())
            actual = groups.get(r.get('member'))
            expected = next(iter(goal)) if len(goal) == 1 else None
            if goal & negative.get(oid, set()):
                expected = None
            outcome = ('excluded' if actual in negative.get(oid, set()) else
                       'unlabelled' if expected is None else 'correct' if actual == expected else
                       'unassigned' if not r.get('member') else 'other' if actual is not None else 'unknown')
            c = r.get('control') or {}
            key = ((c['frame'],tuple(c['detector'])) if c.get('frame') and c.get('detector')
                   else ('observation', oid))
            changed = [m for m in MODELS if (r.get('mask_stats') or {}).get('changed_' + m)]
            for_index.setdefault(key, []).append((changed, expected, outcome))
        return costs, for_index


def report(path, baseline=None):
    before = read(baseline)[1] if baseline else {}
    costs, after = read(path)
    totals = {m: Counter() for m in (*MODELS, 'any')}
    # Track removals even if the second run applied no correction at all.
    for key, prior in before.items():
        current = after.get(key, [])
        for changes, expected, old in prior:
            for model in [*changes, *(['any'] if changes else [])]:
                counts = totals[model]
                if not current:
                    counts['missing_after'] += 1
                    continue
                if len(prior)!=1 or len(current)!=1:
                    if not any(model in active or (model=='any' and active) for active,_,_ in current):
                        counts['ambiguous_removal'] += 1
                    continue
                active, target, outcome = current[0]
                if model in active or (model=='any' and active):
                    continue
                counts['removed'] += 1
                if expected is None or expected!=target or 'unknown' in (old,outcome):
                    counts['unscored'] += 1
                    continue
                counts['paired'] += 1
                counts['removed_'+outcome] += 1
                counts['lost_correct'] += int(old=='correct' and outcome!='correct')
                counts['gained_correct'] += int(old!='correct' and outcome=='correct')
    for key, rows in after.items():
        for changed, expected, outcome in rows:
            for model in [*changed, *(['any'] if changed else [])]:
                counts = totals[model]
                counts['changed_masks'] += 1
                counts[outcome] += 1
                if not baseline:
                    continue
                prior = before.get(key, [])
                if (len(rows)!=1 or len(prior)!=1 or expected is None or prior[0][1]!=expected
                        or 'unknown' in (prior[0][2], outcome)):
                    counts['unscored'] += 1
                    continue
                counts['paired'] += 1
                old = prior[0][2]
                counts['gained_correct'] += int(old!='correct' and outcome=='correct')
                counts['lost_correct'] += int(old=='correct' and outcome!='correct')
    return dict(run_costs=costs, corrections=totals, paired=bool(baseline))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--baseline')
    args = parser.parse_args()
    print(json.dumps(report(args.archive, args.baseline), indent=2, sort_keys=True))
