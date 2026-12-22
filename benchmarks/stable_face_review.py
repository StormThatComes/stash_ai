"""Queue four-profile face contradictions for manual review without relaxing vetoes."""
import argparse
from collections import Counter, defaultdict
import json
from zipfile import ZipFile

PROFILES = ('standard', 'balanced', 'reverse', 'omit_dominant')


def evidence(item):
    result = {}
    for route in ('hybrid', 'body_global'):
        veto = (item.get(route) or {}).get('face_veto')
        if not veto:
            continue
        result[route] = dict(complete=veto.get('complete'), violations=veto.get('violations'),
            witnesses=veto.get('weakest'), omit_reference=veto.get('omit_endpoint'),
            omit_shot=veto.get('omit_shot'))
    return result


def queue(pairs, focus=()):
    totals = defaultdict(Counter)
    waiting = []
    priority = {number: i for i, number in enumerate(focus)}
    for item in pairs:
        trial = item.get('face_experiments') or {}
        profiles = trial.get('cohort_stability') or {}
        counts = totals[item['relation']]
        counts['pairs'] += 1
        measured = all(type(profiles.get(p, {}).get('supported')) is bool for p in PROFILES)
        support = sum(profiles.get(p, {}).get('supported') is True for p in PROFILES)
        counts['measured'] += int(measured)
        counts['stable'] += int(support == 4)
        locks = set(trial.get('blocking') or ())
        if 'face_contradiction' not in locks:
            continue
        counts['contradictions'] += 1
        physical = bool(locks & {'physical_conflict','person_copresence'}
                        or any((item.get(route) or {}).get('cooccurring')
                               for route in ('strict_core', 'confirmed_views')))
        control = item['relation'] != 'same_person_goal' or 'negative_control' in locks
        groups = item['groups']
        order = min((priority.get(g, len(priority)) for g in groups), default=len(priority))
        status = ('control' if control else 'physical_veto' if physical else
                  'unmeasured' if not measured else 'stable' if support == 4 else 'partial')
        rank = (control, physical, not measured, -support, order, groups, item['people'])
        waiting.append((rank, dict(groups=groups, people=item['people'], status=status,
            supported_profiles=support, physical_veto=physical, blocking=sorted(locks),
            competition=trial.get('competition'), conflicts=evidence(item))))
    return dict(mode='review_only', totals=totals, queue=[r for _,r in sorted(waiting,key=lambda x:x[0])])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--focus', type=int, nargs='+', default=[])
    args = parser.parse_args()
    with ZipFile(args.archive) as source, source.open('pairs.jsonl') as stream:
        print(json.dumps(queue(map(json.loads, stream), args.focus), indent=2, sort_keys=True))
