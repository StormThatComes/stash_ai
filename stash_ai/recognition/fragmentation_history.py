"""Join retained rebuild telemetry to exact scan IDs, scoped to one recognizer."""
from collections import Counter
import json

from .clustering import matching_policy
from .database import encoded
from .fragmentation_records import code, key, numbers, settings
from .inspection_runtime import check_cancelled
from .scan_heads import predicate
from .scanning import scan_identity


def rebuilds(db, scope):
    for row in db.execute("SELECT r.id,r.status,p.data FROM runs r JOIN progress p ON p.run=r.id "
                          "WHERE r.scope=? AND p.phase='rebuild' ORDER BY r.started DESC,r.rowid DESC", (scope,)):
        check_cancelled()
        data = json.loads(row['data'])
        requested = {s['scan'] for s in data.get('selection', ())}
        scans = {s['scan']: s['scene'] for s in data.get('rebuild_selection', data.get('selection', ()))}
        yield row, data, requested, scans


def latest(db, scope, namespace):
    for _, _, _, scans in rebuilds(db, scope):
        matches = {r['id']: r['scene'] for r in db.execute(
            'SELECT id,scene FROM scans WHERE scope=? AND namespace=? AND id IN (SELECT value FROM json_each(?))',
            (scope, namespace, encoded(list(scans)))) if scans[r['id']] == r['scene']}
        if matches:
            return matches
    raise ValueError('No retained recognition rebuild found for this scope and recognizer.')


def select(db, config, context, scenes, *, latest_scans=None):
    scope, namespace = context['scope'], context['namespace']
    args = [scope, namespace, encoded(sorted(scenes))]
    sql = ('SELECT s.id,s.scene,s.status,s.total,s.cursor,s.policy_sha,s.input_sha FROM scans s WHERE s.scope=? '
           'AND s.namespace=? AND s.scene IN (SELECT value FROM json_each(?)) AND '+predicate()+
           ' ORDER BY CAST(s.scene AS INTEGER),s.scene')
    scans = {r['scene']: dict(r) for r in db.execute(sql, args)}
    if set(scans) != scenes or any(not s.isascii() or not s.isdecimal() for s in scenes):
        raise ValueError('Missing or invalid scene in the selected scope and recognizer.')
    current = scan_identity(config, namespace)
    for scan in scans.values():
        scan['complete'] = scan['status'] == 'complete' and scan['cursor'] == scan['total']
        scan['policy_matches_current'] = scan['policy_sha'] == current
        scan['rebuild'] = None
        if latest_scans is not None and scan['id'] not in latest_scans:
            # There is no guarantee that the old decisions survived a later rescan.
            scan['superseded_since_run'] = True
    return scans


def history(db, config, scope, scans, *, latest_scans=None):
    remaining = latest_scans.copy() if latest_scans is not None else {s['id']: scene for scene, s in scans.items()}
    policy = matching_policy(config)
    current = settings(config.data)
    result = []
    for row, data, requested, addresses in rebuilds(db, scope):
        hits = [i for i in remaining.keys() & addresses.keys() if remaining[i] == addresses[i]]
        if not hits:
            continue
        run = key('r', row['id'])
        for i in hits:
            scan = scans[remaining.pop(i)]
            scan.update(rebuild=run, explicitly_selected=i in requested)
        saved = db.execute('SELECT config,summary FROM runs WHERE id=?', (row['id'],)).fetchone()
        effective = json.loads(saved['config']).get('effective')
        from .contact_profile import summary as contact_summary
        from .run_diagnostics import body_details
        summary = json.loads(saved['summary'])
        details = body_details(summary)
        counters = summary.get('counts') or {}
        decisions = db.execute("SELECT data FROM progress WHERE run=? AND phase='identity_decisions'",
                               (row['id'],)).fetchone()
        totals = Counter()
        if decisions:
            for group in json.loads(decisions[0]).get('groups', ()):
                name = (code(group.get('status')) or 'unknown')+'.'+(code(group.get('reason')) or 'unknown')
                if type(group.get('count')) is int:
                    totals[name] += group['count']
        recorded = data.get('matching_policy')
        import re
        source = summary.get('recognition_source_sha256')
        source = source if isinstance(source, str) and re.fullmatch('[a-f0-9]{64}', source) else None
        previous = settings(effective) if effective else None
        differences = sorted(k for k in current.keys() & previous.keys() if current[k] != previous[k]) if previous else None
        result.append(dict(run=run, recorded_source_sha256=source, status=code(row['status']), matched_scenes=sorted((addresses[i] for i in hits), key=int),
                           selected_count=len(requested), rebuilt_count=len(addresses),
                           contact_profile=contact_summary(summary.get('pipeline_profile')),
                           **({'body_rejection_details': details} if details else {}),
                           modes={k: code(data.get(k)) for k in ('face_mode', 'body_mode', 'hybrid_mode')},
                           policy=key('m', recorded), policy_matches_current=recorded == policy if recorded else None,
                           settings=previous, changed_shared_settings=differences,
                           counts=numbers(counters, ('scenes_failed', 'publication_selected', 'scenes_scanned',
                                                     'scenes_reused', 'people_failed', 'scenes_processed', 'vtt_complete',
                                                     'face_cues', 'pose_cues', 'pose_backfilled', 'groups_withheld',
                                                     'observations_withheld', 'face_observations_rejected',
                                                     'body_observations_rejected', 'person_evidence_unavailable')),
                           selected_face_decisions=totals if decisions else None))
        if not remaining:
            break
    return result
