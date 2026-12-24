"""Aggregate recorded second-pass work by Builder group and projection disagreement."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

from .fixed_controls import samples


def review(path):
    totals = defaultdict(Counter)
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
        denied = {(item['group'],oid) for item in goals.get('observation_exclusions',())
                  for oid in item.get('physical_sample') or item['requested']}
        for row in samples(archive):
            mask = row.get('negative_mask') or {}
            mesh = mask.get('mesh_generation') or {}
            if not mesh:
                continue
            group = groups.get(row.get('member'))
            bucket = totals[str(group) if group is not None else 'unmapped']
            bucket['reports'] += 1
            for status, n in mesh.get('temporal_support',{}).items():
                bucket['temporal_'+status] += n
            if 'comparison' not in mesh:
                bucket['unmeasured'] += 1
                continue
            info = mesh['comparison']
            bucket['second_jobs'] += info['second_jobs']
            bucket['second_selected'] += int(info.get('second_selected',False))
            if info['second_jobs']:
                delta = info.get('max_disagreement')
                tag = 'unknown' if delta is None else 'below_10pct' if delta<.10 else 'above_or_equal_10pct'
                bucket[tag] += 1
                bucket[tag+'_assigned'] += bool(row.get('member'))
                bucket[tag+'_excluded'] += (group,row['id']) in denied
                bucket[tag+'_mesh_corrected'] += mask.get('source')=='mesh' and mask.get('final')=='corrected'
    return dict(totals)


def controls(path):
    """Compare sampled and unsampled VTT attempts within equal pre-retry budgets."""
    histogram = defaultdict(Counter)
    trials = Counter()
    with ZipFile(path) as archive:
        for row in samples(archive):
            info = row.get('contact_trials') or {}
            for name in ('confirmed_trial_status','torso_trial','rotations'):
                if name in info:
                    trials[name+'.'+info[name]] += 1
            if 'overhang' in info:
                trials['overhang_checked'] += 1
                trials['overhang_flagged'] += bool(info['overhang'].get('flagged'))
            if 'budget_before' in info and 'control' in info:
                bucket = histogram[str(info['budget_before'])]
                group = 'control' if info['control'] else 'other'
                bucket[group] += 1
                bucket[group+'_assigned'] += bool(row.get('member'))
    return dict(by_initial_budget=dict(histogram), trials=trials)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--controls',action='store_true')
    args = parser.parse_args()
    print(json.dumps((controls if args.controls else review)(args.archive),indent=2,sort_keys=True))
