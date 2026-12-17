"""Bounded coordinator reads and per-scan measurements for body planning."""
from contextvars import ContextVar
from contextlib import contextmanager
from time import perf_counter, thread_time

from .database import encoded
from .profiling import _active


scene_batch = ContextVar('scene_body_read_batch', default=64)


scene_prefetch = ContextVar('scene_body_prefetch', default=False)


@contextmanager
def prefetch_window(enabled):
    """Opt-in benchmark arm, local to the planning coordinator."""
    token = scene_prefetch.set(enabled)
    try:
        yield
    finally:
        scene_prefetch.reset(token)


@contextmanager
def batch_size(size):
    if type(size) is not int or not 1 <= size <= 4096:
        raise ValueError('Body read batches must contain 1 to 4096 rows.')
    token = scene_batch.set(size)
    try:
        yield
    finally:
        scene_batch.reset(token)


def worker_metrics(scan):
    profile = _active.get()
    if profile is not None:
        from .fragmentation_records import key
        table = profile.setdefault('body_workers', {})
        address = key('s', scan)
        if len(table) >= 512 and address not in table:
            address = 'other'
        return table.setdefault(address, {})


def metrics(scan, query):
    profile = _active.get()
    if profile is None:
        return None
    from .fragmentation_records import key
    table = profile.setdefault('body_reads',{})
    address = query+'_'+key('s',scan)
    if len(table)>=512 and address not in table:
        address = query+'_other'
    return table.setdefault(address,{})


def stream(db, stats, sql, args, *, batch=1):
    if stats is None:
        cursor = db.execute(sql,args)
        if batch==1:
            yield from cursor
        else:
            while rows := cursor.fetchmany(batch):
                yield from rows
        return
    start, cpu = perf_counter(),thread_time()
    cursor = db.execute(sql,args)
    def record(label):
        elapsed = perf_counter()-start
        stats[label] = stats.get(label,0.)+elapsed
        # Wall minus this thread's CPU includes scheduling and I/O. It is
        # not a measurement of SQLite lock contention.
        elapsed_cpu = thread_time() - cpu
        stats['read_cpu_seconds'] = stats.get('read_cpu_seconds', 0.) + elapsed_cpu
        stats['wait_estimate_seconds'] = stats.get('wait_estimate_seconds',0.)+max(0.,elapsed-elapsed_cpu)
    record('execute_seconds')
    stats['statements'] = stats.get('statements',0)+1
    while True:
        start,cpu = perf_counter(),thread_time()
        rows = cursor.fetchmany(batch)
        record('fetch_seconds')
        stats['fetches'] = stats.get('fetches',0)+1
        stats['rows'] = stats.get('rows',0)+len(rows)
        if not rows:
            break
        yield from rows


def scans(db,selected):
    """Fetch only the fields needed for publication. Keep the requested order."""
    from .rebuild import _batches
    for group in _batches(selected,128):
        ids = encoded([r['scan'] for r in group])
        records = {r['id']:r for r in db.execute(
            'SELECT id,scope,namespace,scene FROM scans WHERE id IN (SELECT value FROM json_each(?))',(ids,))}
        for item in group:
            if item['scan'] not in records:
                raise ValueError('Selected body scan is unavailable.')
            yield item,records[item['scan']]


def recoverable(db,selected,reasons):
    """Bound the list of scans, using indexed EXISTS to stop on the first retry."""
    from .rebuild import _batches
    wanted = encoded(sorted(reasons))
    for group in _batches(selected,128):
        ids = encoded([r['scan'] for r in group])
        found = {r[0] for r in db.execute(
            "SELECT j.value FROM json_each(?) j WHERE EXISTS ("
            "SELECT 1 FROM body_observations b JOIN body_members m ON m.observation=b.id "
            "WHERE b.scan=j.value AND m.status IN ('withheld','provisional') AND (json_extract(m.proof,'$.reason') IN "
            "(SELECT value FROM json_each(?)) OR json_extract(m.proof,'$.retry_when')='confirmed_core_changes'))",
            (ids,wanted))}
        yield from (item for item in group if item['scan'] in found)
