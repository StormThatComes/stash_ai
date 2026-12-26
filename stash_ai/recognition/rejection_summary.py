"""Separate face rejection, independent body rejection and unavailable projections."""
import json
import sqlite3
from collections import Counter

from .body_observations import contract as body_contract, enabled as bodies_enabled
from .database import encoded
from .dependencies import cache_writable, snapshot, version
from .person_signal import contract

PREFIX = 'recognition-rejections-v1:'


def counts(db, scan, kind, policy, config, details=None):
    if kind in ('face', 'body'):
        from .kim_policy import rejection_sql
        rejection, args = rejection_sql(kind, config)
        table = 'observations' if kind == 'face' else 'body_observations'
        where = 'o.scan=? AND o.rejected IS NOT NULL'
        args.append(scan)
        if kind == 'body':
            from .body_diagnostics import POSE_SQL, QUALITY_SQL, tally_rejections
            where += ' AND o.contract=?'
            args.append(policy)
            rows = db.execute(f'SELECT {rejection},{QUALITY_SQL},{POSE_SQL} FROM {table} o WHERE {where}', args)
            return tally_rejections(rows, details if details is not None else Counter())
        return dict(db.execute(f'SELECT {rejection},COUNT(*) FROM {table} o WHERE {where} GROUP BY 1', args))
    return dict(db.execute("SELECT COALESCE(json_extract(p.metadata,'$.identity_rejection'),'unavailable'),COUNT(*) "
        "FROM person_evidence p JOIN observations o ON o.id=p.observation WHERE o.scan=? "
        "AND p.contract=? AND p.status='unavailable' GROUP BY 1", (scan, policy)))


CUE_KEYS = ('body_cues_evaluated', 'body_cues_empty', 'body_cues_all_rejected', 'body_cues_accepted')


def cue_counts(db, scan, policy):
    """Count checkpointed body cues. A pass here is not an identity decision."""
    row = db.execute("""
        SELECT COUNT(*), COUNT(*) FILTER (WHERE n=0),
               COUNT(*) FILTER (WHERE n>0 AND n=failures),
               COUNT(*) FILTER (WHERE n>failures)
          FROM (
            SELECT c.cue, COUNT(o.id) AS n, COUNT(o.rejected) AS failures
              FROM body_cues c LEFT JOIN body_observations o
                ON o.scan=c.scan AND o.contract=c.contract AND o.cue=c.cue
             WHERE c.scan=? AND c.contract=?
             GROUP BY c.cue
          )
    """, (scan, policy)).fetchone()
    return dict(zip(CUE_KEYS, row, strict=True))


def _valid_cues(data):
    return (isinstance(data, dict) and set(data) == set(CUE_KEYS)
            and all(type(n) is int and n >= 0 for n in data.values())
            and data[CUE_KEYS[0]] == sum(data[key] for key in CUE_KEYS[1:]))


def summary(db, scan, config, *, body_details=None, body_cue_counts=None):
    from .kim_policy import contract as kim_contract
    policies = dict(face=['kim-v2', kim_contract(config.data['detection'])], body=body_contract(config) if bodies_enabled(config) else None,
                    person_evidence_unavailable=contract(config) if config.data['sapiensid']['enabled'] else None)
    if db.execute('PRAGMA user_version').fetchone()[0] < 13:
        if body_cue_counts is not None and policies['body'] is not None:
            body_cue_counts.update(cue_counts(db, scan, policies['body']))
        return {kind: counts(db, scan, kind, policy, config, body_details) if policy is not None else {}
                for kind, policy in policies.items()}
    from .dependency_schema import validate_triggers
    from .local_dependencies import scene_key
    validate_triggers(db, required=True)
    key = PREFIX + scan
    with snapshot(db):
        saved = db.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
        try:
            cached = json.loads(saved[0]) if saved else {}
        except (ValueError, TypeError):
            cached = {}
        result, fresh = {}, {}
        for kind, policy in policies.items():
            if policy is None:
                result[kind] = {}
                continue
            dependency = {'face': 'raw-observations', 'person_evidence_unavailable': 'raw-person', 'body': 'raw-body'}[kind]
            stamp = ['kim-v2', policy, version(db, dependency, scan)]
            if kind == 'body':
                # The scene clock includes the old address of a cross-scan SQLite REPLACE.
                stamp.append(version(db, 'scene', scene_key(db, scan)))
                stamp.append('body-diagnostics-v1')
            entry = cached.get(kind) if isinstance(cached, dict) else None
            values = entry.get('values') if isinstance(entry, dict) and entry.get('stamp') == stamp else None
            details = entry.get('details') if kind == 'body' and values is not None else {}
            cues = entry.get('cues') if kind == 'body' and values is not None else None
            if any(not isinstance(group, dict) or any(type(n) is not int or n < 0 for n in group.values())
                   for group in (values, details)):
                details = Counter()
                values = counts(db, scan, kind, policy, config, details)
            result[kind] = values
            fresh[kind] = dict(stamp=stamp, values=values)
            if kind == 'body':
                if not _valid_cues(cues):
                    cues = cue_counts(db, scan, policy)
                fresh[kind]['cues'] = cues
                if body_cue_counts is not None:
                    body_cue_counts.update(cues)
                fresh[kind]['details'] = dict(details)
                if body_details is not None:
                    body_details.update(details)
        if fresh != cached and cache_writable(db):
            try:
                db.execute('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)', (key, encoded(fresh)))
            except sqlite3.OperationalError as error:
                # Concurrent writers or read-only reports can always use the measured result.
                code = (getattr(error, 'sqlite_errorcode', 0) or 0) & 255
                if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_LOCKED):
                    raise
        return result
