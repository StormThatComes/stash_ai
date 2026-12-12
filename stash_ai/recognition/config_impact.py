"""Estimate local work using production contracts without network or model loads."""
from contextlib import closing
import sqlite3

from .clustering import matching_policy
from .inspection_runtime import open_readonly
from .models import namespace
from .person_collection import PersonCollector
from .portraits import policy_identity
from .scan_heads import predicate
from .scanning import scan_identity


def estimate(before, after, *, scope=None):
    old_ns, new_ns = namespace(before), namespace(after)
    policy = scan_identity(after, new_ns)
    collector = PersonCollector(after, {})
    matching = (matching_policy(before) != matching_policy(after) or
                before.data['sapiensid']['enabled'] != after.data['sapiensid']['enabled'])
    portraits = policy_identity(before) != policy_identity(after)
    counts = dict(scenes=0, detection=0, body=0, rebuild=0, portraits=0, unchanged=0, unknown=0)
    result = dict(counts=counts, examples=[], source_verified=False,
        assumption='Offline estimate for the current source selection. VTT and sprites must still be verified online. '
                   'Historical alternatives and cross-scene effects can change the actual work.')
    if not before.database.is_file():
        return dict(result, status='database_missing')
    with closing(open_readonly(before.database)) as db:
        selected = 'SELECT s.* FROM scans s WHERE s.namespace=? AND ' + predicate()
        args = [old_ns]
        if scope is not None:
            selected += ' AND s.scope=?'
            args.append(scope)
        for scan in db.execute(selected + ' ORDER BY s.scope,length(s.scene),s.scene', args):
            counts['scenes'] += 1
            if (not scan['input_sha'] or scan['status'] != 'complete' or scan['cursor'] != scan['total']
                    or not 0 <= scan['total'] <= 10_000_000):
                stages = ['unknown']
            else:
                detection = old_ns != new_ns or scan['policy_sha'] != policy
                try:
                    body = bool(after.data['sapiensid']['enabled'] and
                                (detection or collector.missing_cues(db, scan['id'], scan['total'])))
                except sqlite3.OperationalError as error:
                    if 'no such table' not in str(error):
                        raise
                    body = None
                rebuild = detection or body or matching
                stages = [name for name, needed in [('detection', detection), ('body', body), ('rebuild', rebuild),
                          ('portraits', portraits or rebuild), ('unknown', body is None)] if needed] or ['unchanged']
            for name in stages:
                counts[name] += 1
            if stages != ['unchanged'] and len(result['examples']) < 50:
                result['examples'].append(dict(scope=scan['scope'], scene=scan['scene'], stages=stages))
    return dict(result, status='estimated' if counts['scenes'] else 'no_matching_scans')
