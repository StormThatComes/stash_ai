"""Largest complete view subgroups and their common core, for inspection only."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from zipfile import ZipFile


def largest(graph, budget=100000):
    """Enumerate all maximum cliques with pivoting. Never infer from partial results."""
    if len(graph) > 128:
        return dict(status='size_limit')
    best, steps, count, winners, common = 1, 0, 0, [], set()

    def visit(path, potential, done):
        nonlocal best, steps, count, winners, common
        steps += 1
        if steps > budget:
            raise OverflowError
        if len(path) + len(potential) < best:
            return
        if not potential and not done and len(path) >= 2:
            if len(path) > best:
                best, count, winners, common = len(path), 0, [], set(path)
            count += 1
            common.intersection_update(path)
            if len(winners) < 64:
                winners.append(sorted(path))
            return
        if not potential:
            return
        pivot = min(potential | done, key=lambda x: (-len(graph[x] & potential), x))
        for vertex in sorted(potential - graph[pivot]):
            visit(path | {vertex}, potential & graph[vertex], done & graph[vertex])
            potential.remove(vertex)
            done.add(vertex)
    try:
        visit(set(), set(graph), set())
    except OverflowError:
        return dict(status='search_limit')
    return dict(status='complete', largest=best if count else 0, count=count, common=sorted(common),
                groups=winners, examples_truncated=count > len(winners))


def analyze(people, rows):
    graph = {p:set() for p in people}
    if len(graph) > 128:
        return dict(status='size_limit')
    pairs, missing = [], False
    for a, b in combinations(sorted(graph), 2):
        row = rows.get((a,b), {})
        view = row.get('confirmed_views', {})
        stage = view.get('stage')
        if stage not in ('planned','component_blocked','pair_blocked','no_shared_component'):
            missing = True
        if stage in ('planned','component_blocked') and view.get('blockers') == []:
            graph[a].add(b)
            graph[b].add(a)
        pairs.append(dict(people=[a,b], routes={k: {field:row.get(k, {}).get(field)
            for field in ('stage','blockers','component_blockers')}
            for k in ('confirmed_views','body_global','hybrid')}))
    result = dict(status='incomplete_graph') if missing else largest(graph)
    common = set(result.get('common', ()))
    result['common_body_blockers'] = Counter(b for p in pairs if set(p['people']) <= common
                                for b in p['routes']['body_global']['blockers'] or ())
    return dict(result, pairs=pairs)


def run(archive):
    with ZipFile(archive) as report:
        goals = json.loads(report.read('goals.json'))
        pairs = defaultdict(dict)
        for row in map(json.loads, report.open('pairs.jsonl')):
            if row['relation'] == 'same_person_goal':
                pairs[row['groups'][0]][tuple(sorted(row['people']))] = row
        frozen = {}
        for row in map(json.loads, report.open('observations.jsonl')):
            for record in (row.get('decision') or {}).get('final_view_review', ()):
                if pair := record.get('frozen_pair'):
                    frozen.setdefault((record['component'], tuple(pair.get('owners', ()))), pair)
    return dict(diagnostic_only=True, frozen_failures=list(frozen.values()), groups={
        g['index']:analyze([m['identity'] for m in g['members']], pairs[g['index']])
        for g in goals['groups'] if len(g['members']) > 1})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    print(json.dumps(run(parser.parse_args().archive), indent=2))
