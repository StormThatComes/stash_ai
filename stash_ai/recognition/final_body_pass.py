"""One additional frozen pass after global ownership changes."""
from .config import digest
from .identity_merges import canonical
from .resource_errors import ResourceLimit


def checked_root(db, owner, scope, namespace):
    """No pending, foreign, cyclic or dangling alias can validate a source."""
    seen = set()
    while owner is not None:
        if owner in seen:
            raise ValueError('Recognition identity aliases contain a cycle.')
        seen.add(owner)
        current = db.execute('SELECT a.target,a.status FROM people p LEFT JOIN identity_merges a '
                             'ON a.source=p.id WHERE p.id=? AND p.scope=? AND p.namespace=?',
                             (owner,scope,namespace)).fetchone()
        if not current:
            return None
        if current[0] is None:
            return owner
        if current[1] not in ('local','confirmed'):
            return None
        owner = current[0]


def confirmed_components(body, hybrid, changed):
    """No transitive closure, no subsetting a larger disputed component."""
    confirmed = {tuple(sorted(d['people'])) for d in hybrid['decisions']
                 if d['outcome']=='merge' and not d.get('blockers')}
    for d in body['decisions']:
        group = tuple(sorted(d['people']))
        if (d['outcome']=='merge' and not d.get('blockers') and group in confirmed
                and len(group)>1 and changed.intersection(group)):
            yield d


def after_changes(db, config, scope, namespace, selected, initial, applied, result):
    from .scene_consensus import finalize
    yield from _ordinary(db, config, scope, namespace, selected, initial, applied, result)
    yield from finalize(db, config, scope, namespace, selected, result)


def _ordinary(db, config, scope, namespace, selected, initial, applied, result):
    from .body_global import _report, _scenes
    from .hybrid_evidence import report
    from .replay_intervention import allow
    from .memory_size import size

    # The caller consumes and applies each disjoint decision before resuming.
    yield from initial
    if not applied or not allow('hybrid_merge'):
        return
    changed = {canonical(db,p) for p in applied.values()}
    changed = {p for p in changed if db.execute('SELECT 1 FROM members WHERE person=? LIMIT 1',(p,)).fetchone()}
    if not changed:
        return

    # Rebuild from the actual transaction, never reuse the pre-merge checkpoint.
    fresh = _report(db,config,scope,namespace,compact=True,decisions_only=True)
    if not any(d['outcome']=='merge' and changed.intersection(d['people']) for d in fresh['decisions']):
        return
    hybrid = report(db,config,scope,namespace,compact=True)
    limit = config.data['sapiensid']['execution']['plan_bytes']
    if size(result)+size(fresh)+size(hybrid)>limit:
        raise ResourceLimit('Final owner recheck exceeds sapiensid.execution.plan_bytes.')
    by_group = {tuple(sorted(d['people'])):d for d in hybrid['decisions'] if d['outcome']=='merge'}
    for d in confirmed_components(fresh, hybrid, changed):
        people = d['people']
        if not _scenes(db,people)<=selected:
            continue
        if any(checked_root(db,p,scope,namespace)!=p for p in people):
            raise ValueError('Global recheck encountered a changed owner.')
        decision = dict(d, final_owner_recheck=True,
                        hybrid_plan_digest=digest(by_group[tuple(sorted(people))]))
        result['decisions'].append(decision)
        yield decision
        for p in people:
            canonical(db,p)
