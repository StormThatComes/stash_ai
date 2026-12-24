"""Translate audit votes only through the verified last reconciliation."""
from collections import defaultdict
import json

from .fragmentation_records import person


def redirects(history):
    if history.get('status') != 'recorded' or history.get('truncated', True):
        return {}
    edges = defaultdict(set)
    for entry in history.get('components', ()):
        if entry.get('status') != 'applied' or entry.get('outcome') != 'merge':
            continue
        target = entry.get('applied_to')
        members = entry.get('people', ())
        if not target or target not in members or not all(members):
            return {}
        for source in members:
            if source != target:
                edges[source].add(target)
    result = {}
    for source in edges:
        node, seen = source, set()
        while node in edges:
            if node in seen or len(edges[node]) != 1:
                break  # Keep the original warning for cycles and conflicting aliases.
            seen.add(node)
            node = next(iter(edges[node]))
        else:
            result[source] = node
    return result


def current(db, catalogue):
    from .body_identity import policy
    from .config import digest
    from .global_body_audit import _key
    from .inspection_policy import selection
    row = db.execute('SELECT value FROM metadata WHERE key=?',
                     (_key(catalogue.scope, catalogue.ns),)).fetchone()
    if not row:
        return {}
    history = json.loads(row[0])
    if history.get('policy') != policy(catalogue.config):
        return {}
    where, args = selection(catalogue.config, 'face')
    scans = db.execute("SELECT id FROM scans s WHERE scope=? AND namespace=? "
                       "AND status='complete' AND cursor=total AND " + where,
                       (catalogue.scope, catalogue.ns, *args))
    if history.get('selection') != digest(sorted(r[0] for r in scans)):
        return {}
    return redirects(dict(history, status='recorded'))


def normalized(probe, aliases, *, raw=False):
    """Return a separate projection. Never rewrite a retained vote or score."""
    if not probe or not aliases:
        return probe
    result = dict(probe)
    for side in ('full', 'masked'):
        vote = probe.get(side)
        if vote and vote.get('owner'):
            token = person(vote['owner']) if raw else vote['owner']
            result[side] = dict(vote, owner=aliases.get(token, token))
    owners = [(result.get(side) or {}).get('owner') for side in ('full','masked')]
    if probe.get('status') in ('same','changed') and all(owners):
        result['resolved_status'] = 'same' if owners[0]==owners[1] else 'changed'
    return result
