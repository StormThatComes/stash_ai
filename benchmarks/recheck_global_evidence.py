"""Audit changed global components, optionally replaying all rivals on a snapshot.

The sensitivity arms remove one *missing flag* at a time, never add evidence.
Only the untouched control can demonstrate support. Nothing is published.
"""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from stash_ai.recognition import body_global, hybrid_evidence, hybrid_sources
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_records import key, obs, person
from stash_ai.recognition.global_body_audit import compare
from stash_ai.recognition.incomplete_rivals import protect
from .replay_body_exclusions import _snapshot


def sources(record):
    rows = []
    for oid, gap in sorted(record.get('gaps', {}).items()):
        active = gap.get('active_candidate') or gap
        relation = active.get('owner_relation')
        if gap.get('reason') == 'inactive_scan' and not gap.get('active_candidate'):
            relation = 'unresolved'
        rows.append(dict(original=oid, owner=gap['owner'], observation=active.get('observation'),
                         current_owner=active.get('current_owner'), relation=relation,
                         scene=active.get('scene'), cue=active.get('cue')))
    return dict(counts=Counter(row['relation'] or 'unknown' for row in rows), rows=rows,
                truncated=record.get('truncated', True))


def edges(report):
    return {tuple(sorted(map(person, pair))) for decision in report['decisions']
            if decision['outcome'] == 'merge' for pair in combinations(decision['people'], 2)}


def assess(target, body, hybrid, controls, baseline):
    target = sorted(target)
    proofs = {tuple(sorted((person(p['left']), person(p['right'])))): p for p in hybrid['pairs']}
    physical = {tuple(sorted(map(person, p['people']))): p for p in body['pairs']}
    rows = []
    for pair in combinations(target, 2):
        a, b = physical.get(pair, {}), proofs.get(pair, {})
        flags = set(a.get('blockers', ['missing_body_pair'])) | set(b.get('blockers', ['missing_hybrid_pair']))
        if b.get('cooccurring'):
            flags.add('copresence')
        rows.append(dict(people=pair, body_support=a.get('support'), hybrid_support=b.get('support'),
                         missing=[[obs(i) for i in side] for side in b.get('missing_original_cores', ())],
                         blockers=sorted(flags)))
    proposed = edges(hybrid)
    new = proposed - baseline
    cross = sorted(new & controls)
    unexpected = sorted(new - set(combinations(target, 2)))
    exact = all(any(d['outcome'] == 'merge' and sorted(map(person, d['people'])) == target
                    for d in report['decisions']) for report in (body, hybrid))
    return dict(pairs=rows, exact_component=exact, new_controls=cross, new_outside_pairs=unexpected,
                complete=bool(rows) and exact and not (cross or unexpected or any(r['blockers'] for r in rows)))


def sensitivity(db, cfg, scope, ns, targets, controls, focus):
    # No focus filter in either planner. Every identity can compete and veto.
    bank = hybrid_evidence.catalogue(db, cfg, scope, ns)
    body = body_global.report(db, cfg, scope, ns)

    def plan(items):
        return protect(db, scope, ns, hybrid_evidence.plan(db, cfg, items))

    frozen = plan(bank)
    record = sources(hybrid_sources.review(db, cfg, scope, ns, frozen, focus))
    baseline = edges(frozen)
    arms = {}
    for mode in ('control', 'different_owner', 'unassigned', 'both'):
        remove = {(r['owner'], r['original']) for r in record['rows']
                  if r['relation'] in ('different_owner', 'unassigned') and mode in (r['relation'], 'both')}
        trial = frozen
        if remove:
            trial = plan(tuple(replace(i, guard_missing=tuple(v for v in i.guard_missing
                                if (person(i.person), obs(v)) not in remove)) for i in bank))
        reviews = [assess(target, body, trial, controls, baseline) for target in targets]
        arms[mode] = dict(ignored_missing_flags=len(remove), components=reviews,
                          review_only=mode == 'control' and not record['truncated'] and bool(reviews)
                          and all(r['complete'] for r in reviews))
    return dict(sources=record, arms=arms, identities=len(bank))


def run(path, config=None):
    with ZipFile(path) as archive:
        audit = json.loads(archive.read('catalogue.json'))['global_body_audit']
        summary = json.loads(archive.read('summary.json'))
        goals = json.loads(archive.read('goals.json'))
        scans = {s['scan'] for s in json.loads(archive.read('scenes.json'))}
        groups = {m['identity']: g['index'] for g in goals['groups'] for m in g['members']}
        controls = {tuple(sorted(p['people'])) for p in map(json.loads, archive.open('pairs.jsonl'))
                    if p['relation'] == 'different_group_control'}
    changes = audit['changes']
    targets = [r['people'] for r in changes['reviews'] if not r['blockers']]
    result = dict(diagnostic_only=True, controls=len(controls), changes=changes,
                  sources=sources(summary['measurement_coverage']['hybrid']['original_sources']))
    if config is None:
        return result
    if not targets or not controls or changes['status'] != 'compared':
        raise ValueError('Need a complete comparison with changed components and controls.')
    with TemporaryDirectory() as work:
        path = Path(work)/'copy.db'
        _snapshot(Path(config.database), path)
        with FaceDatabase(path) as state:
            db = state.connection
            selected = [r for r in db.execute("SELECT id,scene,scope,namespace FROM scans WHERE status='complete'")
                        if key('s', r['id']) in scans]
            context = {(r['scope'], r['namespace']) for r in selected}
            if len(context) != 1 or len(selected) != len(scans):
                raise ValueError('Refresh the scan selection.')
            scope, ns = context.pop()
            current = compare(db, config, scope, ns, {r['scene']: r for r in selected})
            if any(current[k] != audit[k] for k in ('last_reconciliation', 'current_compact_plan')):
                raise ValueError('Reconciliation or policy changed. Refresh the archive.')
            focus = {p: groups[person(p)] for p, in db.execute(
                'SELECT id FROM people WHERE scope=? AND namespace=?', (scope, ns)) if person(p) in groups}
            if not all(set(t) <= set(map(person, focus)) for t in targets):
                raise ValueError('Missing target identities.')
            result['snapshot'] = sensitivity(db, replace(config, database=path), scope, ns, targets, controls, focus)
    return result


if __name__ == '__main__':
    from stash_ai.recognition.config import load
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--config')
    parser.add_argument('--database')
    args = parser.parse_args()
    if bool(args.config) != bool(args.database):
        parser.error('Supply --config and --database together.')
    cfg = load(args.config, database=args.database) if args.config else None
    print(json.dumps(run(args.archive, cfg), indent=2))
