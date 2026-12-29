"""Exact ordered body/face reductions, reusable across independent trials."""
import numpy as np
from .run_cache import current, MISSING
from .solver_shared import current as shared_current, key as shared_key


class Reduction(tuple):
    """Preserve the two-score API. Positions refer to this ordered bank only."""
    def __new__(cls, mean, minimum, indices):
        result = super().__new__(cls, (mean, minimum))
        result.indices = indices
        return result

    def __getnewargs__(self):
        return (*self, self.indices)


def _pack(result):
    indices = getattr(result, 'indices', None)
    return (*result, *indices) if indices is not None else tuple(result)


def _unpack(values):
    mean, minimum, *indices = values
    if not indices:
        return float(mean), float(minimum)
    i, j = indices
    return Reduction(float(mean), float(minimum), (int(i), int(j)))


def vector_digest(value):
    from hashlib import sha256
    cache = current()
    owner=value
    while isinstance(owner.base,np.ndarray):owner=owner.base
    if cache is None or value.flags.writeable or not isinstance(owner.base, bytes):
        return sha256(value.tobytes()).digest()
    # Retain the exact immutable view, including its offset/strides. Slices of
    # one byte owner can have equal shapes and different contents.
    key = ('vector-sha', id(value), value.dtype.str, value.shape, value.strides)
    result = cache.get(key)
    if result is MISSING:
        result = sha256(value.tobytes()).digest()
        cache.put(key, (value,result), len(owner.base)+256)
        return result
    return result[1]


def domain(row, quality=None):
    from .run_cache import metadata
    if 'embedding_foreground' in row.keys():return row['embedding_foreground']
    if quality is None:
        quality = metadata(row['quality']).get('quality', {}) if 'quality' in row.keys() else {}
    return quality.get('embedding_foreground')


def pixel(row, quality=None):
    """Read the crop digest from a global address or a retained observation."""
    if 'pixel_digest' in row.keys():
        return row['pixel_digest']
    if quality is None:
        from .run_cache import metadata
        quality = metadata(row['quality']).get('quality', {}) if 'quality' in row.keys() else {}
    return quality.get('pixel_digest')


def first_vote(seen, row, fields=None):
    """Only the first occurrence of both a crop and a source tile votes in the mean.

    A duplicate can still veto by lowering the minimum. Keep the two
    constraints separate, as the same crop can occur on different tiles.
    """
    crop = pixel(row, fields) or ('observation', row['id'])
    fresh = crop not in seen
    seen.add(crop)
    if '_source_tile' in row.keys():
        source = ('tile', row['_source_tile'])
        fresh = fresh and source not in seen
        seen.add(source)
    return fresh


def _duplicate_body_pixels(rows):
    from .paged_references import Rows
    if isinstance(rows, Rows):
        yield from rows.duplicate_body_pixels()
        return
    from stash_ai.runtime.cancellation import current
    token = current()
    seen = set()
    for index, row in enumerate(rows):
        if token is not None and index % 256 == 0:
            token.check()
        if not first_vote(seen, row):
            yield index


def mean_votes(rows, reserve):
    """One mean vote per crop and source tile. None means all vote."""
    if len(rows) < 2:
        return None
    from .paged_references import Rows
    # RAM banks own their input strings. Allow for set slots and legacy ID
    # tuples. Paged banks use SQLite's existing file-backed GROUP/sort space.
    seen_bytes = 0 if isinstance(rows, Rows) else 256 * len(rows)
    reserve(seen_bytes)
    votes = None
    for index in _duplicate_body_pixels(rows):
        if votes is None:
            reserve(seen_bytes + 2 * len(rows))
            votes = bytearray([1]) * len(rows)
        votes[index] = 0
    return bytes(votes) if votes is not None else None


def vote_count(rows, votes):
    return len(rows) if votes is None else votes.count(1)


def domain_adjusted_score(value, left_domain, right_domain, penalty):
    if left_domain is not None and right_domain is not None and left_domain != right_domain:
        return value - penalty
    return value


def body_similarity(scores,left,right):
    value=scores.face_similarity(left['_vector'],right['_vector'])
    penalty=getattr(scores,'mask_penalty',0.)
    if penalty:
        return domain_adjusted_score(value, domain(left), domain(right), penalty)
    return value


def lookup(left, right, kind, votes=(None, None), *, adjustment=None):
    cache, shared = current(), shared_current()
    arrays = tuple(left) + tuple(right)
    from .config import digest
    extra = ('first-minimum-v1', kind, len(left), len(right))
    if adjustment is not None:
        # Equal embeddings can represent different masked/full-domain sequences.
        extra += ('mixed-mask-v1', digest(adjustment))
    if any(mask is not None for mask in votes):
        # The same ordered vectors can belong to different physical crops.
        # Only the two vote patterns affect this numerical result.
        from hashlib import sha256
        extra += ('pixel-votes-v1', *(sha256(mask).hexdigest() if mask is not None else None for mask in votes))
    signature = None
    key = ('body-exact', extra, tuple((v.dtype.str, v.shape, vector_digest(v)) for v in arrays)) if cache else None
    found = cache.get(key) if cache else MISSING
    # Files/ledger/checksums cost more than a local float32 dot. Reserve the
    # shared cache for complete reductions with meaningful recomputation work.
    work = len(left)*len(right)
    profitable = work >= 256 and work*(len(arrays[0]) if arrays else 0) >= 1024**2
    from .derived_cache import current as derived
    store=derived() if profitable else None
    durable=None
    if found is MISSING and store:
        durable=digest([extra,[(v.dtype.str,v.shape,vector_digest(v).hex()) for v in arrays]])
        result=store.get('body-witness',durable)
        if result is not None:found=_unpack(result)
    if found is MISSING and shared and profitable:
        signature = shared_key('ordered-witness-digests-f32-v2',
                               [np.frombuffer(vector_digest(v),dtype=np.uint8) for v in arrays],
                               (extra,[(v.dtype.str,v.shape) for v in arrays]))
        value = shared.get(signature)
        if value is not None:
            found = _unpack(value)
            if cache and key is not None:
                cache.put(key,found,sum(len(v[2])+256 for v in key[2])+256)
    return (key, signature, durable), None if found is MISSING else found


def publish(identity, result):
    key, signature, durable = identity
    shared, cache = shared_current(), current()
    if shared and signature is not None:
        result = _unpack(shared.put(signature, np.asarray(_pack(result), dtype='<f8')))
    if cache and key is not None:
        cache.put(key, result, sum(len(v[2])+256 for v in key[2])+256)
    if durable is not None:
        from .derived_cache import current as derived
        derived().put('body-witness',durable,_pack(result))
    return result


def dot(first, second, charge, kind='body-dot'):
    # A scalar pair is below the shared/durable cache admission threshold.
    # Scene workers already retain numerical results in their local Scores.
    charge()
    return float(np.dot(first, second))
