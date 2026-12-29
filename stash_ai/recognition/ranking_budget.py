"""Transactional, connection-local accounting for the portrait ranking cache."""

_PREFIX = "'vtt-ranking-cache:%'"
_COST = 'length(CAST(value AS BLOB)) + length(key) + 256'


def _budget(db, version):
    # The meter contains only a total and a lower bound for the oldest row.
    # Direct edits on this connection invalidate it, even inside savepoints.
    # Other connections invalidate it through main.data_version.
    if db.execute("SELECT 1 FROM sqlite_temp_master WHERE name='vtt_rank_budget'").fetchone() is None:
        db.execute('CREATE TEMP TABLE vtt_rank_budget(version INTEGER, used INTEGER, oldest INTEGER)')
        for event, condition in (
                ('insert', f'NEW.key LIKE {_PREFIX}'),
                ('delete', f'OLD.key LIKE {_PREFIX}'),
                ('update', f'OLD.key LIKE {_PREFIX} OR NEW.key LIKE {_PREFIX}')):
            db.execute(f'CREATE TEMP TRIGGER vtt_rank_budget_{event} AFTER {event} ON main.metadata '
                       f'WHEN {condition} BEGIN DELETE FROM vtt_rank_budget; END')
    row = db.execute('SELECT used,oldest FROM temp.vtt_rank_budget WHERE version=?', (version,)).fetchone()
    if row is not None:
        return row
    return db.execute(f'SELECT coalesce(sum({_COST}),0), min(rowid) FROM main.metadata '
                      f'WHERE key LIKE {_PREFIX}').fetchone()


def save(db, key, payload, limit):
    """Preserve the newest complete rankings within the byte limit."""
    with db:
        if not db.in_transaction:
            db.execute('BEGIN IMMEDIATE')
        version = db.execute('PRAGMA main.data_version').fetchone()[0]
        used, oldest = _budget(db, version)
        previous = db.execute(f'SELECT {_COST} FROM main.metadata WHERE key=?', (key,)).fetchone()
        db.execute('INSERT OR REPLACE INTO main.metadata VALUES (?,?)', (key, payload))
        new_id, cost = db.execute(f'SELECT rowid, {_COST} FROM main.metadata WHERE key=?', (key,)).fetchone()
        used += cost - (previous[0] if previous is not None else 0)
        oldest = min(oldest, new_id) if oldest is not None else new_id
        while used > limit:
            rowid, cost = db.execute(f'SELECT rowid,{_COST} FROM main.metadata '
                                     f'WHERE rowid>=? AND key LIKE {_PREFIX} ORDER BY rowid LIMIT 1',
                                     (oldest,)).fetchone()
            db.execute('DELETE FROM main.metadata WHERE rowid=?', (rowid,))
            oldest = rowid + 1
            used -= cost
        # The insert (and any eviction) cleared the old total. A rollback
        # restores both the metadata and the previous meter together.
        db.execute('INSERT INTO temp.vtt_rank_budget VALUES (?,?,?)', (version, used, oldest))
