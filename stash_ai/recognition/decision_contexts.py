"""Shared immutable policy/admission documents for durable candidate rows."""
import hashlib
import json

FIELDS = ('policy', 'representative_limit', 'resource_limits', 'compared_references')
MERGE_FIELDS = ('same_scene_merge', 'global_view_merge', 'final_subcomponent_merge', 'replay_merge_chain')
MERGE_KEY = "CASE WHEN json_valid(payload) THEN json_extract(payload,'$.merge_context') END"

SCHEMA='''
CREATE TABLE decision_contexts(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE INDEX candidates_context ON candidates(CASE WHEN json_valid(payload) THEN json_extract(payload,'$.decision_context') END);
'''


class Packer:
    """Scoped to one assignment iterator/transaction, so rollback cannot leave cached IDs."""
    def __init__(self,db):
        self.db=db
        self.enabled=db.execute("SELECT 1 FROM sqlite_master WHERE name='decision_contexts'").fetchone()
        self.last = {}

    def __call__(self,payload):
        from .database import encoded
        if not self.enabled:return payload
        value=json.loads(payload)
        for link, fields in (('decision_context', FIELDS), ('merge_context', MERGE_FIELDS)):
            shared = {k: value.pop(k) for k in fields if k in value}
            if not shared:
                continue
            previous, key = self.last.get(link, (None, None))
            if previous != shared:
                raw = encoded(shared)
                key = hashlib.sha256(raw.encode()).hexdigest()
                self.db.execute('INSERT OR IGNORE INTO decision_contexts VALUES (?,?)', (key, raw))
                self.last[link] = shared, key
            value[link] = key
        return encoded(value)


def pack(db,payload):
    return Packer(db)(payload)


def _verify(key, raw, error):
    if raw is None or hashlib.sha256(raw.encode()).hexdigest() != key:
        raise ValueError(error)
    return raw


def _context(db, key, error):
    row = db.execute('SELECT payload FROM decision_contexts WHERE id=?', (key,)).fetchone()
    return _verify(key, row[0] if row else None, error)


def _contexts(db, keys, error):
    if not keys:
        return {}
    if len(keys) == 1:
        rows = db.execute('SELECT id,payload FROM decision_contexts WHERE id=?', (next(iter(keys)),))
    else:
        rows = db.execute('SELECT id,payload FROM decision_contexts WHERE id IN (SELECT value FROM json_each(?))',
                          (json.dumps(sorted(keys)),))
    result = {}
    for key, raw in rows:
        result[key] = _verify(key, raw, error)
    if len(result) != len(keys):
        raise ValueError(error)
    return result


def unpack_many(db, payloads):
    values = [json.loads(raw) for raw in payloads]
    # Expand in storage order. A shared document can introduce the next link,
    # and fields stored inline take precedence over both shared documents.
    for link in ('decision_context', 'merge_context'):
        shared = _contexts(db, {v[link] for v in values if v.get(link) is not None},
                           'Missing or corrupt candidate decision context.')
        for value in values:
            key = value.pop(link, None)
            if key is not None:
                for field, item in json.loads(shared[key]).items():
                    value.setdefault(field, item)
    proofs = [v['provisional_pool'] for v in values if v.get('provisional_pool')]
    witnesses = _contexts(db, {p['witness_context'] for p in proofs if p.get('witness_context')},
                          'Missing or corrupt pooled witnesses.')
    for proof in proofs:
        key = proof.pop('witness_context', None)
        if key:
            proof.update(json.loads(witnesses[key]))
    return values


def unpack(db, payload):
    # The replay/export paths stream individual payloads. Keep their single-key
    # lookups independent of the graph page's batch bookkeeping.
    value = json.loads(payload)
    for link in ('decision_context', 'merge_context'):
        key = value.pop(link, None)
        if key is not None:
            raw = _context(db, key, 'Missing or corrupt candidate decision context.')
            value = json.loads(raw) | value
    proof = value.get('provisional_pool') or {}
    key = proof.pop('witness_context', None)
    if key:
        proof.update(json.loads(_context(db, key, 'Missing or corrupt pooled witnesses.')))
    return value


def limits_sql(db,alias='c'):
    inline=f"json_extract({alias}.payload,'$.resource_limits')"
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='decision_contexts'").fetchone():return inline
    return (f"coalesce({inline},(SELECT json_extract(payload,'$.resource_limits') FROM decision_contexts "
            f"WHERE id=json_extract({alias}.payload,'$.decision_context')))")


def collect(db):
    db.execute("DELETE FROM decision_contexts WHERE NOT EXISTS (SELECT 1 FROM candidates "
               "WHERE CASE WHEN json_valid(payload) THEN json_extract(payload,'$.decision_context') END=decision_contexts.id) "
               f"AND NOT EXISTS (SELECT 1 FROM candidates WHERE {MERGE_KEY}=decision_contexts.id) "
               "AND id NOT IN (SELECT json_extract(payload,'$.provisional_pool.witness_context') FROM candidates WHERE CASE WHEN json_valid(payload) THEN "
               "json_extract(payload,'$.provisional_pool.witness_context') END IS NOT NULL)")
