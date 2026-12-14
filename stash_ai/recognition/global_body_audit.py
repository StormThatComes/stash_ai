"""Bounded provenance of the last global body transaction and read-only recheck."""
import json

from .config import digest
from .database import encoded


def _key(scope, namespace):
    return 'last-global-body-plan:' + digest([scope, namespace])


def project(decisions, applied, *, replay=False):
    from .fragmentation_records import code, person, obs
    rows = []
    remaining = 1024
    for d in decisions:
        people = d['people']
        if len(people) > remaining:
            return dict(components=rows, truncated=True)
        remaining -= len(people)
        target = applied.get(tuple(people))
        cores = d.get('cores', {})
        rows.append(dict(people=[person(p) for p in people],
                         outcome=code(d['outcome']), blockers=[code(b) for b in d.get('blockers', ())[:8]],
                         applied_to=person(target), order=len(rows),
                         core_sizes=[len(cores.get(p, ())) for p in people],
                         examples=[[obs(oid) for oid in cores.get(p, ())[:2]] for p in people],
                         status=('rechecked' if replay else 'applied' if target else
                                 'blocked' if d['outcome'] != 'merge' else 'not_applied')))
    return dict(components=rows, truncated=False)


def record(db, config, scope, namespace, selected, decisions, applied):
    from .body_identity import policy
    value = dict(policy=policy(config), selection=digest(sorted(s['scan'] for s in selected)),
                 **project(decisions, applied))
    db.execute('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)',
               (_key(scope,namespace), encoded(value)))


def compare(db, config, scope, namespace, scans):
    """Repeat the production planner on current evidence, without applying aliases."""
    from .body_identity import policy
    from .body_global import _report
    from .fragmentation_records import code
    import re
    row = db.execute('SELECT value FROM metadata WHERE key=?', (_key(scope,namespace),)).fetchone()
    previous = dict(status='unavailable')
    if row:
        saved = json.loads(row[0])
        if saved['policy'] != policy(config):
            previous = dict(status='different_policy')
        elif saved['selection'] != digest(sorted(s['id'] for s in scans.values())):
            previous = dict(status='different_scan_selection')
        else:
            # Whitelist the retained projection again at the export boundary.
            def token(value, prefix):
                return value if isinstance(value,str) and re.fullmatch(prefix+'[0-9a-f]{20}',value) else None
            previous = dict(status='recorded', truncated=bool(saved['truncated']), components=[
                dict(people=[token(p,'p') for p in item['people']], outcome=code(item['outcome']),
                     status=code(item['status']), applied_to=token(item.get('applied_to'),'p'),
                     blockers=[code(b) for b in item['blockers']], order=i,
                     core_sizes=[int(v) for v in item['core_sizes']],
                     examples=[[token(o,'o') for o in side] for side in item['examples']])
                for i,item in enumerate(saved['components'])])
    final = _report(db,config,scope,namespace,compact=True,decisions_only=True)
    current = project(final['decisions'], {}, replay=True)
    before = {tuple(sorted(c['people'])) for c in previous.get('components',()) if c['status']=='applied'}
    for item in current['components']:
        if item['outcome']=='merge' and previous['status']=='recorded' and not previous['truncated']:
            item['same_group_applied'] = tuple(sorted(item['people'])) in before
    return dict(last_reconciliation=previous, current_compact_plan=current)
