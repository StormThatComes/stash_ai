"""Disposable run-wide immutable evidence, under one conservative byte budget.

Keys contain content or a live database generation, never an identity label
alone. Eviction changes cost only: all callers have their original exact path.
"""
from .resource_errors import ResourceLimit
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
import json

from .profiling import count

MISSING = object()
_MATRIX_KINDS = ('matrix', 'paged-matrix')
_active = ContextVar('recognition_run_cache', default=None)


class Cache:
    def __init__(self, limit, matrix_limit):
        self.limit, self.matrix_limit = limit, min(limit, matrix_limit)
        self.entries, self.size, self.peak = OrderedDict(), 0, 0
        self.matrices, self.matrix_bytes = OrderedDict(), 0
        from .host_memory import current as host_current
        self.host=host_current()
        self.working = None
        self.reservations = {}
        self.reserved_size = 0
        self.ceiling, self.matrix_ceiling = limit, matrix_limit
        self.databases = {}
        self.reserved_peak = 0

    def configure_working(self, working, ceiling):
        self.working, self.ceiling = working, ceiling
        self._resize()

    def reserve(self, owner, size):
        if self.working is None:
            return
        total = self.reserved_size - self.reservations.get(owner, 0) + size
        if total > self.working:
            raise self.resource_error(owner, total)
        if self.host is not None:
            while self.entries and total+self.size>self.reserved_size+self.host.available()+self.size:
                self._evict(self.entries, 'host_pressure')
            self.host.replace(('rebuild',id(self)),total+self.size,required=True)
        self.reserved_size = total
        if size:
            self.reservations[owner] = size
        else:
            self.reservations.pop(owner, None)
        self._resize()
        self.reserved_peak = max(self.reserved_peak, total)
        # Each writer may borrow unused space, but its SQLite page ceiling must
        # shrink before another owner is allowed to allocate that space.
        for key, db in self.databases.items():
            db.set_capacity(self.working - total + self.reservations.get(key, 0))

    def resource_error(self, owner, total, *, minimum=False):
        label = str(owner[0]) if isinstance(owner, tuple) else str(owner)
        owners = {}
        for key, size in self.reservations.items():
            name = str(key[0]) if isinstance(key, tuple) else str(key)
            owners[name] = owners.get(name, 0) + size
        detail = ', '.join(f'{name}={size}' for name, size in sorted(owners.items())) or 'none'
        requested = 'requested_total_at_least_bytes' if minimum else 'requested_total_bytes'
        return ResourceLimit(
            'Recognition working allocations exceed execution.rebuild_memory_bytes: '
            f'owner={label}, {requested}={total}, limit_bytes={self.working}, '
            f'reserved_bytes={self.reserved_size}, reservations=[{detail}].',
            budget='execution.rebuild_memory_bytes', limit=self.working, requested=None if minimum else total)

    def register_database(self, db):
        self.databases[db.owner] = db
        try:
            db.account_pages()
        except BaseException:
            self.databases.pop(db.owner, None)
            raise

    def release_database(self, db):
        self.databases.pop(db.owner, None)
        self.reserve(db.owner, 0)

    def _resize(self):
        if self.working is None:
            return
        self.limit = max(0, min(self.ceiling, self.working-self.reserved_size))
        self.matrix_limit = min(self.matrix_ceiling, self.limit)
        while self.entries and self.size > self.limit:
            self._evict(self.entries, 'working_budget')
        while self.matrices and self.matrix_bytes > self.matrix_limit:
            self._evict(self.matrices, 'matrix_reservation')

    def get(self, key):
        found = self.entries.pop(key, MISSING)
        count('ram_' + key[0] + ('_misses' if found is MISSING else '_hits'))
        if found is MISSING:
            count('ram_miss_not_resident' if self.entries else 'ram_miss_empty')
            return MISSING
        self.entries[key] = found
        if key[0] in _MATRIX_KINDS:
            self.matrices.move_to_end(key)
        return found[0]

    def sample_token(self, samples, *, kind='scalar-bank'):
        """Share one exact, ordered byte key across all scalar comparisons.

        An opaque token cannot be reused while any old score still holds it.
        Eviction can therefore cause a miss but never a hit on another bank.
        The bytes and the scores compete in the same bounded LRU.
        """
        if not self.limit:
            return None
        values = immutable_samples(samples)
        if values is None:
            return None
        key = (kind, values)
        token = self.get(key)
        if token is MISSING:
            token = self.put(key, object(), sum(len(value)+128 for value in values))
            if key not in self.entries:
                return None
        return token

    def _evict(self, collection, cause):
        self._remove(next(iter(collection)))
        count('ram_evictions')
        count('ram_evicted_' + cause)

    def _remove(self, key):
        _, size = self.entries.pop(key)
        self.size -= size
        if self.host is not None:self.host.replace(('rebuild',id(self)),self.reserved_size+self.size)
        if key[0] in _MATRIX_KINDS:
            self.matrices.pop(key)
            self.matrix_bytes -= size

    def put(self, key, value, size):
        # Callers include retained key owners as well as payload and scratch.
        size += 512
        if key in self.entries:
            self._remove(key)
        limit = self.matrix_limit if key[0] in _MATRIX_KINDS else self.limit
        if size > limit:
            count('ram_' + key[0] + '_oversize')
            return value
        if self.host is not None and size > self.host.available():
            count('ram_admission_host_budget')
            return value
        while self.entries and self.size + size > self.limit:
            self._evict(self.entries, 'capacity')
        if key[0] in _MATRIX_KINDS:
            while self.matrices and self.matrix_bytes + size > self.matrix_limit:
                self._evict(self.matrices, 'matrix_capacity')
        if self.host is not None and not self.host.replace(
                ('rebuild', id(self)), self.reserved_size + self.size + size):
            count('ram_admission_host_budget')
            return value
        if key[0] in _MATRIX_KINDS:
            self.matrices[key] = None
            self.matrix_bytes += size
        self.entries[key] = value, size
        self.size += size
        self.peak = max(self.peak, self.size)
        return value

    def discard(self, predicate):
        for key in list(self.entries):
            if predicate(key):
                self._remove(key)
                count('ram_discarded_explicit')

    def clear(self):
        self.entries.clear()
        self.matrices.clear()
        self.size = self.matrix_bytes = 0
        if self.host is not None:self.host.replace(('rebuild',id(self)),self.reserved_size)

    def retain_numeric(self):
        # Closed trial database handles, ownership plans and evidence partitions
        # must not survive a trial. These keys depend exclusively on content.
        pure = {'metadata','pair','pair-bank','packed','matrix','body-exact','body-plan','vector-sha','solver-face-stats','solver-anchor-review'}
        self.discard(lambda key:key[0] not in pure or key[:2] == ('matrix', 'witness-block'))


class Partition:
    """A sealed replay's evidence shares the run budget, with private keys."""
    def __init__(self, cache):
        self.cache, self.owner = cache, object()
        self.limit = cache.limit

    def get(self, key):
        return self.cache.get(('evidence', self.owner, key))

    def put(self, key, value, size):
        return self.cache.put(('evidence', self.owner, key), value, size)

    def discard_vectors(self):
        self.cache.discard(lambda k: k[0] == 'evidence' and k[1] is self.owner and k[2][0] == 'vector')

    def clear(self):
        self.cache.discard(lambda k: k[0] == 'evidence' and k[1] is self.owner)


def current():
    return _active.get()


@contextmanager
def scope(config):
    if current() is not None:
        yield current()
        return
    settings = config.data['execution']
    # The cache borrows the shared budget left by live pages, queues and banks.
    from .resource_plan import plan
    limit = plan(config).cache
    from .host_memory import scope as host_scope
    with host_scope(config):
        with _scope(config,limit,settings) as value:yield value


@contextmanager
def _scope(config,limit,settings):
    from .resource_plan import plan
    value = Cache(limit, settings['rebuild_matrix_cache_bytes'])
    value.configure_working(plan(config).working, settings.get('rebuild_cache_bytes',0))
    token = _active.set(value)
    try:
        yield value
    finally:
        count('ram_cache_peak_bytes', value.peak)
        count('ram_cache_limit_bytes', value.limit)
        count('ram_working_peak_bytes', value.reserved_peak)
        count('ram_working_limit_bytes', value.working)
        value.clear()
        if value.host is not None:value.host.replace(('rebuild',id(value)),0)
        _active.reset(token)


def immutable_samples(samples):
    """Exact keys only for complete, immutable float32 byte-backed vectors."""
    import numpy as np
    keys = []
    for sample in samples:
        if (not isinstance(sample, np.ndarray) or sample.dtype != np.dtype('<f4') or sample.ndim != 1
                or sample.flags.writeable or not isinstance(sample.base, bytes)
                or sample.nbytes != len(sample.base) or not sample.flags.c_contiguous):
            return None
        keys.append(sample.base)
    return tuple(keys)


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    return tuple(_freeze(v) for v in value) if isinstance(value, list) else value


def metadata(raw):
    cache = current()
    if cache is None or not isinstance(raw, str):
        return json.loads(raw)
    key = 'metadata', raw
    found = cache.get(key)
    if found is MISSING:
        found = _freeze(json.loads(raw))
        # JSON nodes can dwarf their source; reserve a deliberately generous bound.
        cache.put(key, found, len(raw)*128 + 256)
    return found


def cross_scores(left, right):
    """Cache only numerical evidence; gates, ownership and rivals stay live."""
    import numpy as np
    cache = current()
    # A frozen view is compared with many rivals. Retain its ordered bytes
    # once, independently of scalar queries that are cleared between trials.
    a = cache.sample_token(left, kind='pair-bank') if cache is not None else None
    b = cache.sample_token(right, kind='pair-bank') if a is not None else None
    key = ('pair', a, b) if b is not None else None
    result = cache.get(key) if key is not None else MISSING
    if result is MISSING:
        scores = [float(np.dot(x, y)) for x in left for y in right]
        result = min(scores), sum(scores)/len(scores)
        if cache is not None and key is not None:
            cache.put(key, result, 128)
    return result


def database_key(db):
    """Rollback-safe generation, including writes through other connections."""
    from .dependencies import supported, version
    if current() is None or not supported(db):
        return None
    raw = getattr(db, 'raw', db)
    return raw, (raw.total_changes if raw.in_transaction else None), raw.execute('PRAGMA data_version').fetchone()[0], version(db)


def packed(bank):
    """Immutable content-keyed float64 banks shared across independent trials."""
    import numpy as np
    cache=current()
    if cache is None:return np.asarray(bank,dtype='float64')
    content=bank.tobytes()
    key=('packed',bank.dtype.str,bank.shape,content)
    result=cache.get(key)
    if result is MISSING:
        from .solver_shared import numerical
        result=numerical('packed-f64-v1', (bank,), lambda: np.array(bank,dtype='float64',copy=True,order='C'))
        result.flags.writeable=False
        cache.put(key,result,len(content)+result.nbytes+256)
    return result


def product_input(left, right):
    """Coordinator-only cache lookup; return the key and optional frozen tile."""
    cache = current()
    from .solver_shared import current as shared_current, key as shared_key
    shared = shared_current()
    signature = None
    key = None
    found = MISSING
    if cache is not None:
        key = ('matrix', 'hybrid-products', left.dtype.str, right.dtype.str,
               left.shape, right.shape, left.tobytes(), right.tobytes())
        found = cache.get(key)
    if found is MISSING and shared is not None:
        signature = shared_key('hybrid-products-v1', (left, right))
        value = shared.get(signature)
        if value is None and left.nbytes + right.nbytes >= 65536:
            value = shared.claim(signature)
        if value is not None:
            found = value
            if cache is not None and key is not None:
                cache.put(key,value,len(key[-2])+len(key[-1])+value.nbytes)
    return (key, signature), None if found is MISSING else found


def product_output(identity, value):
    """Publish pure worker output under its exact input content identity."""
    from .solver_shared import current as shared_current
    key, signature = identity
    shared = shared_current()
    if shared is not None:
        try:
            value = shared.put(signature, value)
        finally:
            shared.release(signature)
    value.flags.writeable = False
    cache = current()
    if cache is not None and key is not None:
        cache.put(key, value, len(key[-2])+len(key[-1])+value.nbytes)
    return value


def products(left,right):
    """Reuse unchanged graph tiles while all candidates/rivals stay live."""
    key, found = product_input(left, right)
    return found if found is not None else product_output(key, left @ right.T)
