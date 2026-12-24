"""Count actual comparisons using stored VTT alternatives, scoped to a scene."""
from contextlib import contextmanager
from contextvars import ContextVar

_usage = ContextVar('paired_consumers', default=None)


def compared(query, refs=()):
    if (usage := _usage.get()) is not None:
        usage[0].add(query['id'])
        usage[1].update(refs)


@contextmanager
def observe():
    # Keep earlier comparisons when quarantine requests a new plan for the scene.
    usage = (set(), set())
    token = _usage.set(usage)
    try:
        yield usage
    finally:
        _usage.reset(token)


def report(rows, decisions, usage):
    from .profiling import pipeline_count
    queries, witnesses = usage
    for row in rows:
        if not row.get('_paired_input'):
            continue
        key = row['id']
        used = ('both' if key in queries and key in witnesses else 'query' if key in queries else
                'reference' if key in witnesses else 'audit')
        decisions[key]['paired_use'] = used
        pipeline_count('paired_input_use_'+used)


# Audit work cannot exhaust an authoritative comparison allowance or supply
# an incomplete result to a guard that consumes stored vectors.
_meter = ContextVar('paired_comparison_budget', default=None)
_audit = ContextVar('paired_diagnostics', default=False)


@contextmanager
def comparisons(limit):
    from .profiling import pipeline_count
    counts = dict(audit=0, decision=0)
    token = _meter.set((limit,counts))
    try:
        yield counts
    finally:
        _meter.reset(token)
        for stage, count in counts.items():
            pipeline_count('paired_comparisons_'+stage, count)


@contextmanager
def diagnostics():
    token = _audit.set(True)
    try:
        yield
    finally:
        _audit.reset(token)


def reserve(count):
    """Charge complete mode batches. A partial ranking is never a winner."""
    meter = _meter.get()
    if meter is None:
        return True
    from stash_ai.runtime.cancellation import current
    from .resource_errors import ResourceLimit
    cancellation = current()
    if cancellation is not None:
        cancellation.check()
    limit,counts = meter
    stage = 'audit' if _audit.get() else 'decision'
    if counts[stage] + count > limit:
        if stage == 'audit':
            return False
        raise ResourceLimit(f'Paired body comparisons exceed max_witness_comparisons={limit}.',
                            budget='paired_body_comparisons', limit=limit,
                            requested=counts[stage]+count)
    counts[stage] += count
    return True
