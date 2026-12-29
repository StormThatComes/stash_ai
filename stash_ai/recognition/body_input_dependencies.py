"""Private mask and alternate-encoder inputs consumed by body replay."""


def triggers():
    from .dependency_schema import _bump
    result = {}
    for table in ('body_quality_masks', 'body_input_pairs'):
        for event, sides in [('INSERT', ('new',)), ('DELETE', ('old',)), ('UPDATE', ('old', 'new'))]:
            name = f'recognition_input_{table}_{event.lower()}'
            body = _bump('global', "'*'")
            for side in sides:
                scan = f'(SELECT scan FROM body_observations WHERE id={side}.observation)'
                body += _bump('raw-body', scan) + _bump('scan', scan)
            result[name] = f'CREATE TRIGGER {name} AFTER {event} ON {table} BEGIN {body} END'

    # SQLite's implicit DELETE during REPLACE need not fire delete triggers.
    # An ordinary same-address UPSERT is handled by the existing write clocks.
    name = 'recognition_input_old_body_scan'
    old = '(SELECT scan FROM body_observations WHERE id=new.id)'
    body = _bump('raw-body', old) + _bump('scan', old)
    result[name] = (f'CREATE TRIGGER {name} BEFORE INSERT ON body_observations '
                    f'WHEN {old}<>new.scan BEGIN {body} END')
    return result


TRIGGERS = triggers()


def queries(db, scan):
    """Hash the actual bytes, so a rolled-back generation cannot alias a plan."""
    tables = {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('body_quality_masks','body_input_pairs')")}
    for table, columns in [('body_quality_masks', 'x.mask'), ('body_input_pairs', 'x.original,x.alternate')]:
        if table in tables:
            yield (f'SELECT b.id,{columns} FROM body_observations b JOIN {table} x ON x.observation=b.id '
                   'WHERE b.scan=? ORDER BY b.contract,b.cue,b.id', (scan,))


def digests(db, scans):
    """Reuse the same per-scan mask/alternate digest in both plan layers."""
    from .dependencies import cached_many
    from .derived_cache import fingerprint
    def compute(scan):
        return fingerprint(db, queries(db, scan), 'private-body-inputs-v1')
    if db.execute('PRAGMA user_version').fetchone()[0] < 20:
        return {scan: compute(scan) for scan in scans}
    return cached_many(db, 'private-body-inputs', scans, 'v1', compute, dependency='raw-body')
