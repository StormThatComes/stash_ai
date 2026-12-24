"""Count final recurring face IDs even when older archives lack pose geometry."""
from collections import Counter, defaultdict
from zipfile import ZipFile
import argparse
import json

from .fixed_controls import samples


def review(path):
    faces, seen, totals = defaultdict(set), defaultdict(set), Counter()
    bodies = []
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        groups = {m['identity']:g['index'] for g in goals['groups'] for m in g['members']}
        denied = {(item['group'],oid) for item in goals.get('observation_exclusions',())
                  for oid in item.get('physical_sample') or item['requested']}
        for row in samples(archive):
            if not (owner := row.get('member')):
                continue
            key = row['scene'],row['cue']
            if row['kind']=='face':
                faces[key].add(owner)
            elif row['kind']=='body':
                decision = row.get('decision') or {}
                double = all((decision.get(k) or {}).get('status')=='changed' for k in ('owner_probe','paired_banks'))
                bodies.append((key,owner,row['id'],decision.get('reason'),double,
                               (decision.get('final_owner_review') or {}).get('spatial','unmeasured')))
    for key, owner, *_ in bodies:
        for peer in faces[key]-{owner}:
            seen[key[0],owner,peer].add(key[1])
    for key, owner, oid, reason, double, spatial in bodies:
        if reason=='joint_body_claim' and double:
            totals['joint_switch'] += 1
        if reason!='body_core_attachment':
            continue
        totals['attachments'] += 1
        if any(len(seen[key[0],owner,p])>=2 for p in faces[key]-{owner}):
            totals['recurring'] += 1
            totals[spatial] += 1
            totals['excluded_in_group'] += (groups.get(owner),oid) in denied
    return dict(totals)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives',nargs='+')
    for archive in parser.parse_args().archives:
        print(json.dumps(review(archive),sort_keys=True))
