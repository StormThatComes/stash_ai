"""Per-scene cast ceilings frozen from accepted memberships in the input snapshot."""
from bisect import bisect_left
from collections import defaultdict

from .database import encoded


def freeze(db, config, scope, ranges):
    from .offline_evaluation import _selection
    from .body_identity import available
    from .body_observations import contract

    _, scans = _selection(db, config, None, scope, allow_partial=True)
    by_scene = {int(scan['scene']): scan['id'] for scan in scans}
    existing = sorted(by_scene)
    selected = {}
    # Seek the first missing ID even for a very wide interval without expanding it.
    for start, end in sorted(ranges):
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError('Complete cast scenes require positive ascending integer intervals.')
        offset = bisect_left(existing, start)
        for expected in range(start, end + 1):
            if offset == len(existing) or existing[offset] != expected:
                raise ValueError(f'Complete cast scene {expected} requires a compatible complete current scan.')
            selected[by_scene[expected]] = str(expected)
            offset += 1

    ids = encoded(list(selected))
    sql = ('SELECT o.scan,m.person FROM observations o JOIN members m ON m.observation=o.id '
           'WHERE o.scan IN (SELECT value FROM json_each(?))')
    args = [ids]
    if available(db):
        sql += (" UNION ALL SELECT b.scan,m.person FROM body_observations b JOIN body_members m ON m.observation=b.id "
                "WHERE m.status='accepted' AND b.contract=? AND b.scan IN (SELECT value FROM json_each(?))")
        args.extend([contract(config), ids])
    counts = dict(db.execute('SELECT scan,COUNT(DISTINCT person) FROM (' + sql + ') GROUP BY scan', args))
    return [dict(scene=scene, scan=scan, maximum=counts.get(scan, 0)) for scan, scene in selected.items()]


def assess(limits, status, observations, retained, predicted):
    from .partition_delta import Predictions
    from .solver_slot_index import Slots

    scenes = {row['scene'] for row in limits}
    if isinstance(observations, Slots):
        changes = predicted.changes if isinstance(predicted, Predictions) else {}
        rows = ((scene, old, changes.get(oid, baseline)) for oid, scene, old, baseline in
                observations.db.execute('SELECT id,scene,retained,baseline FROM slots '
                                        'WHERE scene IN (SELECT value FROM json_each(?))', (encoded(sorted(scenes)),)))
    else:
        rows = ((scene, retained.get(oid), predicted.get(oid))
                for oid, scene in observations.items() if scene in scenes)
    destinations, represented = defaultdict(set), defaultdict(set)
    for scene, old, new in rows:
        if new is not None:
            destinations[scene].add(new)
            if old is not None:
                represented[scene].add(old)
    checks = []
    for row in limits:
        scene, maximum = row['scene'], row['maximum']
        actual = len(destinations[scene])
        lost = maximum - len(represented[scene])
        passed = actual <= maximum and (actual == maximum or lost == 0)
        checks.append(dict(scene=scene, maximum=maximum, actual=actual, unrepresented=lost, satisfied=passed))
    status['complete_cast'] = checks
    status['cast_satisfied'] = all(check['satisfied'] for check in checks)
    status['admissible'] &= status['cast_satisfied']
    status['fully_solved'] &= status['cast_satisfied']


def violations(status):
    return [dict(row, reason='scene_cast_exceeded' if row['actual'] > row['maximum'] else 'scene_cast_lost')
            for row in status.get('complete_cast', ()) if not row['satisfied']]
