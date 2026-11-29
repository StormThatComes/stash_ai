"""Content hashes of retained observations and encoder inputs, scoped to one scan."""
import hashlib
import json

from .dependencies import version

TABLES = {'observations': 'raw-observations', 'body_observations': 'raw-body',
          'person_evidence': 'raw-person'}


def _policy(db, table, scan):
    # The compact person projection also depends on the linked body donor.
    return ('scan-inputs-v1:' + str(version(db, 'raw-body', scan))) if table == 'person_evidence' else 'scan-inputs-v1'


def stored(db, table, scan):
    policy = _policy(db, table, scan)
    row = db.execute('SELECT digest FROM evidence_fingerprints WHERE kind=? AND key=? AND policy=? AND version=?',
                     ('replay-' + table, scan, policy, version(db, TABLES[table], scan))).fetchone()
    return row[0] if row else None


def calculate(db, table, scan):
    columns = [r[1] for r in db.execute(f'PRAGMA table_info({table})') if r[1] not in ('crop', 'rowid')]
    if table == 'person_evidence':
        from .person_signal import compact_feature_sql
        feature = compact_feature_sql(db)
        fields = ','.join(feature if column == 'embedding' else 'e.'+column for column in columns)
        rows = db.execute(f'SELECT {fields} FROM person_evidence e JOIN observations o ON o.id=e.observation '
                          'WHERE o.scan=? ORDER BY e.observation,e.contract', (scan,))
    else:
        rows = db.execute(f'SELECT {",".join(columns)} FROM {table} WHERE scan=? ORDER BY id', (scan,))
    result = hashlib.sha256()
    for row in rows:
        for field, value in zip(columns, row):
            if (table, field) in (('person_evidence', 'metadata'), ('body_observations', 'quality')):
                document = json.loads(value)
                if isinstance(document, dict):
                    document.pop('crop_status', None)
                    document.pop('crop_attempt_limit', None)
                    value = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False)
            if isinstance(value, bytes):
                result.update(b'b')
                data = value
            else:
                result.update(b'j')
                data = json.dumps(value, allow_nan=False).encode()
            result.update(len(data).to_bytes(8, 'big'))
            result.update(data)
    return result.hexdigest()


def retain(db, scan):
    from .dependencies import store
    for table, clock in TABLES.items():
        if stored(db, table, scan) is None:
            store(db, 'replay-'+table, scan, _policy(db, table, scan), version(db, clock, scan),
                  calculate(db, table, scan))


def snapshot_hashes(source, seed):
    if source.execute('PRAGMA user_version').fetchone()[0] < 12:
        return {}
    from .dependency_schema import validate_triggers
    validate_triggers(source, required=True)
    result = {}
    for scan, in seed.execute('SELECT id FROM scans'):
        for table in TABLES:
            value = stored(source, table, scan)
            if value is not None:
                result[table, scan] = value
    return result
