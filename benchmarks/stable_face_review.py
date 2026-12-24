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


def competition(trial):
    values = trial.get('competition') or []
    missing = [i for i in range(2) if i>=len(values) or values[i] in (None,'competition_unavailable','budget')]
    failed = [i for i,value in enumerate(values[:2]) if i not in missing and value!='supported']
    state = 'missing' if missing else 'failed' if failed else 'confirmed'
    return dict(state=state, missing_directions=missing, failed_directions=failed)


def retry_plan(waiting, budget):
    """One full catalogue pass per missing source. Pay once across shared pairs."""
    if budget < 0:
        raise ValueError('The direction budget cannot be negative.')
    selected, deferred = {}, 0
    for row in waiting:
        directions = row['retry_directions']
        if not directions:
            continue
        endpoints = row['people']
        sources = {endpoints[i] for i in directions}
        if len(selected) + len(sources - selected.keys()) > budget:
            deferred += 1
            continue
        for i in directions:
            selected.setdefault(endpoints[i],set()).add(endpoints[1-i])
    return dict(budget=budget, used=len(selected), deferred_pairs=deferred,
                passes=[dict(source=p,targets=sorted(targets)) for p,targets in selected.items()])


def queue(pairs, focus=(), observations=(), searches=(), *, retry_budget=None):
    from benchmarks.vtt_face_groups import Groups
    review = Groups()
    coverage = defaultdict(Counter)
    totals = defaultdict(Counter)
    waiting = []
    competition_counts = Counter()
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
        physical = bool(locks & {'physical_conflict','person_copresence'}
                        or any((item.get(route) or {}).get('cooccurring')
                               for route in ('strict_core', 'confirmed_views', 'hybrid', 'body_global')))
        control = item['relation'] != 'same_person_goal' or 'negative_control' in locks
        groups = item['groups']
        scope = item.get('scene_relation', 'unknown')
        coverage[item['relation']][scope] += 1
        inactive = scope == 'missing_current_members'
        if not inactive:
            coverage[item['relation']]['active'] += 1
            if not control:
                review.add(item, trial, support==4, physical)
        if 'face_contradiction' not in locks:
            continue
        counts['contradictions'] += 1
        ratios = [profiles[p]['numeric_edges']/profiles[p]['comparisons'] for p in PROFILES
                  if profiles.get(p,{}).get('comparisons') and 'numeric_edges' in profiles[p]]
        fraction = min(ratios) if len(ratios)==4 else None
        tail = trial.get('tail') or {}
        shots = min(tail.get('shot_counts') or [0])
        order = min((priority.get(g, len(priority)) for g in groups), default=len(priority))
        status = ('control' if control else 'physical_veto' if physical else
                  'unmeasured' if not measured else 'stable' if support == 4 else 'partial')
        rivals = competition(trial)
        if status=='stable' and not inactive:
            competition_counts[rivals['state']] += 1
        # Only missing directions without a known defeat benefit from filling
        # a competition slot. Measured vetoes stay in the review list.
        replay = (not inactive and status=='stable' and rivals['state']=='missing'
                  and not rivals['failed_directions'])
        rank = (inactive, control, physical, not measured, -support, not replay, order, -(fraction or 0),
                -shots, -tail.get('p05', -1.), groups, item['people'])
        waiting.append((rank, dict(groups=groups, people=item['people'], status=status,
            active=not inactive, scope=scope, minimum_edge_fraction=fraction,
            minimum_shots=shots, p05=tail.get('p05'), supported_profiles=support, physical_veto=physical, blocking=sorted(locks),
            competition=trial.get('competition'), competition_review=rivals,
            retry_directions=rivals['missing_directions'] if replay else [], conflicts=evidence(item))))
    ordered = [r for _,r in sorted(waiting,key=lambda x:x[0])]
    report = dict(mode='review_only', totals=totals, coverage=coverage, stable_competition=dict(competition_counts),
                  group_review=review.report(observations, searches), queue=ordered)
    if retry_budget is not None:
        report['retry_plan'] = retry_plan(ordered,retry_budget)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--focus', type=int, nargs='+', default=[])
    parser.add_argument('--retry-directions', type=int,
                        help='Plan at most this many complete missing catalogue passes.')
    args = parser.parse_args()
    with ZipFile(args.archive) as source, source.open('pairs.jsonl') as stream:
        from benchmarks.fixed_controls import samples
        rows = samples(source) if 'observations.jsonl' in source.namelist() else ()
        searches = (json.loads(source.read('catalogue.json')).get('subgroup_search',())
                    if 'catalogue.json' in source.namelist() else ())
        print(json.dumps(queue(map(json.loads, stream), args.focus, rows, searches, retry_budget=args.retry_directions), indent=2, sort_keys=True))
