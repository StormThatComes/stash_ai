"""Aggregate planning intervals on the coordinator, including isolated scene workers."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

from .profiling import _active

_worker = ContextVar('scene_plan_measurements', default=None)


@contextmanager
def worker_scope(counters):
    token = _worker.set(counters)
    try:
        yield
    finally:
        _worker.reset(token)


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            counters = _worker.get()
            profile = _active.get()
            if counters is None and profile is None:
                return fn(*args, **kwargs)
            started = perf_counter()
            failed = True
            try:
                result = fn(*args, **kwargs)
                failed = False
                return result
            finally:
                elapsed = perf_counter()-started
                if counters is not None:
                    for metric, value in (('calls',1),('seconds',elapsed),('errors',int(failed))):
                        key = name+'_'+metric
                        counters[key] = counters.get(key,0)+value
                else:
                    stage = profile['stages'].setdefault(name,dict(calls=0,errors=0,seconds=0.))
                    stage['calls']+=1
                    stage['seconds']+=elapsed
                    stage['errors']+=int(failed)
        return run
    return decorate
