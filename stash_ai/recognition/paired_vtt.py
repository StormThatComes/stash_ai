"""Private alternate input for a measured VTT body. Only the private Replay mode can carry raw features."""
from hashlib import sha256

SCHEMA = """
CREATE TABLE body_input_pairs (
 observation TEXT PRIMARY KEY REFERENCES body_observations(id) ON DELETE CASCADE,
 original BLOB NOT NULL CHECK(length(original)=32),
 alternate BLOB NOT NULL CHECK(length(alternate)=16384)
);
"""


def save(db, oid, feature, alternate):
    if alternate is None or feature is None:
        db.execute('DELETE FROM body_input_pairs WHERE observation=?', (oid,))
    else:
        db.execute('INSERT OR REPLACE INTO body_input_pairs VALUES (?,?,?)',
                   (oid, sha256(feature).digest(), alternate))
        from .profiling import pipeline_count
        pipeline_count('paired_input_writes')
        pipeline_count('paired_input_vector_bytes',len(alternate))


def supply(db, scan, contract, rows, room):
    from .resource_errors import ResourceLimit
    from .body_identity import vector
    if not rows or db.execute('PRAGMA user_version').fetchone()[0] < 19:
        return 0
    by_id = {r['id']: r for r in rows}
    cost = 0
    for oid, digest, blob in db.execute(
            'SELECT b.id,p.original,p.alternate FROM body_observations b '
            'JOIN body_input_pairs p ON p.observation=b.id WHERE b.scan=? AND b.contract=?',
            (scan, contract)):
        row = by_id.get(oid)
        if row is None or sha256(row['embedding']).digest() != digest:
            continue
        cost += len(blob) + 128
        if cost > room:
            raise ResourceLimit('Paired body inputs exceed sapiensid.execution.reference_bytes.')
        # Validate length, finite values and norm before using the retained bytes.
        vector(dict(embedding=blob))
        row['_paired_input'] = blob
        row['_owner_probe'] = blob
    if cost:
        from .profiling import pipeline_count, pipeline_max
        pipeline_count('paired_input_reference_bytes', cost)
        pipeline_max('paired_input_scene_peak_bytes', cost)
    return cost


def copy(source, target, scan):
    if source.execute('PRAGMA user_version').fetchone()[0] >= 19:
        target.executemany('INSERT OR REPLACE INTO body_input_pairs VALUES (?,?,?)', source.execute(
            'SELECT p.* FROM body_observations b JOIN body_input_pairs p ON p.observation=b.id WHERE b.scan=?',
            (scan,)))
