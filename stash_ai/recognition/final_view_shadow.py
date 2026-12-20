"""One private before/after comparison. Never feed an experiment into assignment."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import combinations
import json

from .fragmentation_records import person
from .inspection_runtime import check_cancelled
from .resource_errors import ResourceLimit

_sink = ContextVar('final_view_shadow', default=None)


@contextmanager
def observe(output):
    token = _sink.set(output)
    try:
        yield
    finally:
        _sink.reset(token)


def affected(before, after, redirects, changed=()):
    """The endpoints of a changed rival dependency need not have changed IDs."""
    roots = set(changed) | set(redirects) | set(redirects.values())
    return {pair for pair in before.keys() | after.keys()
            if roots.intersection(pair) or before.get(pair) != after.get(pair)
            or any(roots.intersection((entry.get('rival'),)) for entry in
                   (before.get(pair, {}),after.get(pair, {})))}


def freeze(db, config, scope, namespace):
    from . import global_views
    from .reference_usage import ReferenceUsage
    from .scanning import scan_identity
    from .view_group_preview import variants
    usage = ReferenceUsage(config.data['clustering']['max_reference_bytes'],None)
    bank = global_views.catalogue(db,config,scope,namespace,usage=usage,
                                 scan_policy=scan_identity(config,namespace),complete=True)
    records, shared, decisions = {}, set(), {}
    budget = config.data['sapiensid']['execution']['plan_bytes']//2048

    def trace(people, edges, threshold, decide):
        if len(people)<2:
            return
        if not edges.available or len(people)*(len(people)-1)//2+len(records)>budget:
            raise ResourceLimit('Incomplete frozen graph for final view review.')
        # Competition is recomputed for the actual subset. An internal member
        # can defeat the two-person option without defeating the whole group.
        for group,kind in variants(people,edges,threshold):
            if kind=='shared':
                shared.add(tuple(sorted(group)))
            decisions[tuple(sorted(group))] = decide(group,True,parent=people)['blocker']
        for pair in combinations(sorted(people),2):
            check_cancelled()
            if edges.score(*pair) < threshold:
                records[pair] = dict(blocker='unsupported_edge')
                continue
            plan = decide(pair,True,parent=people)
            rival = plan['nearest_rival'] or {}
            records[pair] = dict(blocker=plan['blocker'],rival=rival.get('rival'),gap=rival.get('gap'),
                                 score=edges.score(*pair))


    plans = global_views.consolidation_plan(db,bank,config,shadow_trace=trace) if bank else []
    groups = {tuple(sorted(p['people'])) for p in plans if p['outcome']=='merge'}
    for plan in plans:
        decisions[tuple(sorted(plan['people']))] = plan['blocker']
    return bank, records, groups, shared, decisions


def reconcile(pair, views, hybrid, bodies):
    reasons = []
    for name, row in (('confirmed_views',views.get(pair)),('hybrid',hybrid.get(pair)),
                      ('body_global',bodies.get(pair))):
        if not row:
            reasons.append(name+'.missing')
            continue
        if row.get('blocker'):
            reasons.append(name+'.'+row['blocker'])
        reasons.extend(name+'.'+reason for reason in row.get('blockers',()))
        if any(row.get('missing_original_cores',())):
            reasons.append(name+'.original_source_gap')
    return sorted(set(reasons))


def compare(db,config,scope,namespace,previous):
    from .final_body_pass import checked_root
    from . import hybrid_evidence, body_global
    from .view_recheck import _check
    from .view_plan_review import checks
    old, before, _, _, _ = previous
    bank, after, groups, shared, decisions = freeze(db,config,scope,namespace)
    frozen, originals = defaultdict(list), defaultdict(set)
    redirects = {}
    for view in old:
        p = view.group.identifier
        root = checked_root(db,p,scope,namespace)
        if root is None:
            return dict(complete=False,reason='unresolved_history')
        originals[root].add(p)
        frozen[p].append(view)
        if root!=p:
            redirects[p] = root
    def support(views):
        return {(v.group.identifier,v.medoid,tuple(sorted(v.source_ids))) for v in views}
    changed = {x[0] for x in support(bank)^support(old)}
    affected_pairs = affected(before,after,redirects,changed)
    hybrid = hybrid_evidence.report(db,config,scope,namespace)
    bodies = body_global.report(db,config,scope,namespace)
    routes = [{tuple(sorted(d['people'])) for d in report.get('decisions',()) if d['outcome']=='merge'}
              for report in (hybrid,bodies)]
    intersections = set()
    for a in groups:
        for route in routes:
            for b in route:
                common = tuple(sorted(set(a)&set(b)))
                if len(common)>1:
                    intersections.add(common)
    hp = {tuple(sorted((p['left'],p['right']))):p for p in hybrid.get('pairs',())}
    bp = {tuple(sorted(p['people'])):p for p in bodies.get('pairs',())}
    results = []
    for people in sorted(groups | shared | intersections | affected_pairs):
        check_cancelled()
        reasons = set()
        matrix = []
        for pair in combinations(people,2):
            conflicts = reconcile(pair,after,hp,bp)
            reasons.update(c for c in conflicts if len(people)==2 or c!='confirmed_views.competing_view')
            matrix.append(dict(people=list(map(person,pair)),blockers=conflicts,
                changed=pair in affected_pairs,previous_rival=person(before.get(pair,{}).get('rival')),
                current_rival=person(after.get(pair,{}).get('rival')),gap=after.get(pair,{}).get('gap')))
        if len(people)>2 and (blocker := decisions.get(people,'subset_competition_unknown')):
            reasons.add(blocker)
        for route, candidates in zip(('hybrid','body_global'),routes):
            if not any(set(people)<=set(group) for group in candidates):
                reasons.add(route+'.competition_unresolved')
        for p in people:
            if not originals[p]:
                reasons.add('missing_frozen_owner')
        detail = {}
        if 'missing_frozen_owner' not in reasons:
            guard = _check(db,config,people,originals,frozen,lambda _:None,detail)
            if guard:
                reasons.add(guard)
        reasons.update(set(checks(db,config,people)['observed'])-{'merge_history','auxiliary_members'})
        shots = defaultdict(set)
        for v in bank:
            if v.group.identifier in people:
                for oid in v.source_ids:
                    row = db.execute("SELECT scan,json_extract(quality,'$.view_shot') FROM observations WHERE id=?",
                                     (oid,)).fetchone()
                    if row and row[1] is not None:
                        shots[v.group.identifier].add(tuple(row))
        if any(len(shots[p])<2 for p in people):
            reasons.add('independent_shots_unverified')
        results.append(dict(people=list(map(person,people)),matrix=matrix,shared=people in shared,
                            intersection=people in intersections,blockers=sorted(reasons),
                            original_sources=[sorted(map(person,originals[p])) for p in people],
                            candidate_for_review=not reasons))
    return dict(complete=True,read_only=True,affected_pairs=len(affected_pairs),candidates=results)


@contextmanager
def transaction(db,selected,config):
    output = _sink.get()
    if output is None:
        yield
        return
    scope, ns = db.execute('SELECT scope,namespace FROM scans WHERE id=?',(selected[0]['scan'],)).fetchone()
    try:
        previous = freeze(db,config,scope,ns)
    except ResourceLimit:
        output.append(dict(complete=False,reason='before_budget'))
        previous = None
    yield
    if previous is not None:
        try:
            result = compare(db,config,scope,ns,previous)
            if len(json.dumps(result)) > config.data['sapiensid']['execution']['plan_bytes']:
                raise ResourceLimit('Shadow report too large')
            output.append(result)
        except ResourceLimit:
            output.append(dict(complete=False,reason='after_budget'))
