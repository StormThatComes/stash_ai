"""Reusable RF segmentation outputs before ownership, rotation or pose decisions."""
from copy import deepcopy
import math
import zlib

import numpy as np

from .inference_cache import cache_prefix, current, fingerprint
from .profiling import pipeline_count
from .rf_instances import Proposal


_STAGE = 'rf_mask_proposals'


def _compress(plane):
    return np.frombuffer(zlib.compress(plane.tobytes(), level=1), dtype=np.uint8)


def _expand(blob, length):
    if not isinstance(blob, np.ndarray) or blob.dtype != np.uint8 or blob.ndim != 1:
        raise ValueError('Invalid RF plane')
    reader = zlib.decompressobj()
    raw = reader.decompress(blob, length + 1)
    if len(raw) != length or not reader.eof or reader.unused_data:
        raise ValueError('Invalid RF plane size')
    return np.frombuffer(raw, dtype=np.uint8)


def _pack(pool):
    return [(p.query, float(p.score), _compress(np.packbits(p.mask, axis=None)),
             None if p.probability is None else _compress(p.probability)) for p in pool]


def _restore(rows, size, limit, soft):
    if not isinstance(rows, list) or len(rows) > limit:
        raise ValueError('Invalid RF proposal count')
    result, seen = [], set()
    pixels = size[0] * size[1]
    for query, score, packed, probability in rows:
        if (type(query) is not int or query < 0 or query in seen
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError('Invalid RF proposal')
        seen.add(query)
        bits = _expand(packed, (pixels + 7) // 8)
        mask = np.unpackbits(bits, count=pixels).reshape(size[::-1]).view(bool)
        if not mask.any() or (probability is not None and not soft):
            raise ValueError('Invalid RF foreground')
        if probability is not None:
            probability = _expand(probability, pixels).reshape(size[::-1]).copy()
        result.append(Proposal(query, mask, score, probability))
    return result


def resolve(source, images, calculate, *, limit, roi=None):
    """Deduplicate misses within the bounded RF window and preserve input order."""
    from .rfdetr_masks import MODELS, VERSION
    store = current()
    settings = source.settings
    backend = settings.get('backend')
    if store is None or backend not in MODELS or not settings.get('rf_mask_first'):
        return calculate(images)
    soft = settings['rf_soft_masks']
    # Coordinates of ROI proposals are already expanded into the original
    # image. Include both the original pixels and the exact crop rectangle.
    contract = ['rf-proposals-v1', VERSION, backend, MODELS[backend][-1], source.resolution,
                source.precision, str(source.device), source.threshold, soft, limit, roi]
    prefix = cache_prefix(_STAGE, contract)
    keys = [prefix + ':' + fingerprint(image) for image in images]
    unique = dict(zip(keys, images))
    cached = store.get_many(list(unique))
    results, missing = {}, []
    for key, image in unique.items():
        if key in cached:
            try:
                results[key] = _restore(cached.pop(key), image.size, limit, soft)
            except (TypeError, ValueError, OverflowError, zlib.error):
                pipeline_count('rf_proposal_invalid')
            else:
                pipeline_count('rf_proposal_hits')
                continue
        missing.append(key)
    if missing:
        pools = calculate([unique[key] for key in missing])
        if len(pools) != len(missing):
            raise ValueError('Unexpected RF proposal batch size.')
        results.update(zip(missing, pools))
        store.enqueue_many(((key, _pack(results[key])) for key in missing), _STAGE)
        pipeline_count('rf_proposal_misses', len(missing))
    if len(keys) != len(unique):
        pipeline_count('rf_proposal_duplicates', len(keys) - len(unique))
    seen, ordered = set(), []
    for key in keys:
        ordered.append(deepcopy(results[key]) if key in seen else results[key])
        seen.add(key)
    return ordered
