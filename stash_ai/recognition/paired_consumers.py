"""Count actual comparisons using stored VTT alternatives, scoped to a scene."""
from contextlib import contextmanager
from contextvars import ContextVar

_usage = ContextVar('paired_consumers', default=None)


def compared(query, refs=()):
    if (usage := _usage.get()) is not None:
        usage[0].add(query['id'])
        usage[1].update(refs)


@contextmanager
def observe(rows, decisions):
    from .profiling import pipeline_count
    queries, witnesses = set(), set()
    token = _usage.set((queries, witnesses))
    try:
        yield
    finally:
        _usage.reset(token)
    for row in rows:
        if not row.get('_paired_input'):
            continue
        key = row['id']
        used = ('both' if key in queries and key in witnesses else 'query' if key in queries else
                'reference' if key in witnesses else 'audit')
        decisions[key]['paired_use'] = used
        pipeline_count('paired_input_use_'+used)
