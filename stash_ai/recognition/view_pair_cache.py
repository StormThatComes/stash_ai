"""Immutable numeric comparisons only. Resolve ownership and every rival on each plan."""
from contextvars import ContextVar
from contextlib import contextmanager
from hashlib import sha256
import math

from .config import digest
from .run_cache import cross_scores

_active = ContextVar('view_pair_measurement',default=None)
KIND = 'frozen-face-pair-v1'


def version(view):
    payload = sha256()
    for example in view.examples:
        payload.update(str((example.shape,example.dtype.str)).encode())
        payload.update(example.tobytes())
    return (view.group.identifier,view.medoid,view.authority,view.support_count,
            view.source_ids,view.scene_sources,view.source_scenes,payload.hexdigest())


def score(left,right,config):
    from .derived_cache import current
    from .clustering import MATCHING_FORMAT
    measure = _active.get()
    store = measure[0] if measure else current()
    if store is None:
        return cross_scores(left.examples,right.examples)
    settings = config.data['clustering']
    policy = (MATCHING_FORMAT,config.data['recognition']['match_threshold'],
              settings['view_match_threshold'],settings['view_cohesion_threshold'],settings['cohesion_threshold'])
    key = digest([KIND,policy,version(left),version(right)])
    if measure:
        measure[1]['pairs']+=1
    found = store.get(KIND,key) if not measure or measure[2] else None
    if (isinstance(found,(tuple,list)) and len(found)==2
            and all(type(v) in (float,int) and math.isfinite(v) for v in found)):
        if measure:
            measure[1]['hits']+=1
        return tuple(found)
    values = cross_scores(left.examples,right.examples)
    store.put(KIND,key,list(values))
    return values


def record(plans, edges):
    active = _active.get()
    if active:
        _,counts,_,proof = active
        counts['candidates']+=len(plans)
        counts['blocked']+=sum(p['outcome']!='merge' for p in plans)
        if not edges.available:
            counts['unavailable_graphs']+=1
        for p in plans:
            rival = p.get('nearest_rival') or {}
            proof.update(digest([p['people'],p['outcome'],p['blocker'],rival.get('rival'),rival.get('gap')]).encode())


@contextmanager
def measure(store,counts,warm,proof):
    token = _active.set((store,counts,warm,proof))
    try:
        yield
    finally:
        _active.reset(token)
