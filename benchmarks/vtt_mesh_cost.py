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


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(review(parser.parse_args().archive),indent=2,sort_keys=True))
