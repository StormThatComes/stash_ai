"""Measure off-shot ownership trials in one Builder archive without assigning labels."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from zipfile import ZipFile


def review(path):
    events = defaultdict(Counter)
    scenes, pairs = defaultdict(set), defaultdict(set)
    with ZipFile(path) as archive:
        goals = json.loads(archive.read('goals.json'))
        mapping = {m['identity']:g['index'] for g in goals.get('groups',()) for m in g['members']}
        denied = {(item['group'],item['scene']) for item in goals.get('scene_exclusions',())}
        labels = defaultdict(set)
        for key in ('positive_observations','observation_exclusions'):
            for item in goals.get(key,()):
                for oid in item.get('physical_sample') or item['requested']:
                    labels[key,oid].add(item['group'])
        confirmed = defaultdict(list)
        for row in map(json.loads, archive.open('observations.jsonl')):
            if row.get('kind') != 'body' or not row.get('contract_matches_current',True):
                continue
            d = row.get('decision') or {}
            for field in ('joint_trial','rival_review','input_dispute'):
                trial = d.get(field)
                if not trial:
                    continue
                tag = field+'.'+(trial.get('cause') or trial.get('status') or 'unknown')
                scenes[tag].add(row['scene'])
                counter = events[tag]
                counter['observations'] += 1
                counter[trial.get('outside') or 'not_checked'] += 1
                if trial.get('outside') != 'confirmed':
                    continue
                group = mapping.get(trial.get('owner'))
                positive = labels['positive_observations',row['id']]
                if group is None:
                    outcome = 'unscored'
                elif (group in labels['observation_exclusions',row['id']] or
                      (group,row['scene']) in denied or (positive and group not in positive)):
                    outcome = 'violation'
                elif group in positive:
                    outcome = 'positive'
                else:
                    outcome = 'unscored'
                counter[outcome] += 1
                if field == 'joint_trial':
                    confirmed[row['scene'],row['cue']].append((tag,trial['owner'],outcome))
    for address, items in confirmed.items():
        for left,right in combinations(items,2):
            tag = left[0]
            pairs[tag].add(address)
            events[tag]['same_owner_pairs' if left[1]==right[1] else 'distinct_owner_pairs'] += 1
            if 'violation' in (left[2], right[2]):
                events[tag]['violating_pairs'] += 1
    return {tag:dict(counts,scenes=len(scenes[tag]),paired_cues=len(pairs[tag])) for tag,counts in events.items()}


if __name__ == '__main__':
    import sys
    print(json.dumps(review(sys.argv[1]), sort_keys=True, indent=2))
