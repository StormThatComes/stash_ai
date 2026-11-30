"""Exact complete body/face witness proofs; workers receive vectors, never SQL."""
from itertools import islice
import numpy as np

from .compute import current
from .parallel_numeric import map_bounded


def _compare(payload):
    from .body_numeric import vote_count
    left, right = payload[:2]
    left_votes, right_votes = payload[2:] or (None, None)
    from stash_ai.runtime.cancellation import current as cancellation
    token = cancellation()
    total, minimum = 0., float('inf')
    for i, first in enumerate(left):
        if token is not None:
            token.check()
        vote = left_votes is None or left_votes[i]
        for j, second in enumerate(right):
            if len(first) != len(second):
                raise ValueError('Incompatible face namespaces in body consolidation.')
            # Preserve production float32 dot and Python accumulation order.
            score = float(np.dot(first, second))
            if vote and (right_votes is None or right_votes[j]):
                total += score
            minimum = min(minimum, score)
    count = vote_count(left, left_votes) * vote_count(right, right_votes)
    return (total/count, minimum) if count else (-1., -1.)


def comparisons(evidence, requests):
    """Yield (caller metadata, score) with bounded deduplication and input banks.

    Keys use the immutable catalogue's witness IDs. Budgets, SQLite reads and
    cache publication belong to the coordinator; no original core is sampled.
    """
    pool = current()
    if pool is None or pool.workers == 1 or getattr(evidence,'mask_penalty',0.):
        for metadata, left, right, kind in requests:
            yield metadata, evidence.compare(left, right, kind)
        return
    source = iter(requests)
    while batch := list(islice(source, pool.workers*2)):
        resolved, pending = {}, {}
        def prepare():
            for position, (metadata, left, right, kind) in enumerate(batch):
                cacheable = len(left)+len(right) <= 128
                key = (kind, tuple(r['id'] for r in left), tuple(r['id'] for r in right)) if cacheable else None
                if cacheable and key in evidence.scores:
                    evidence.stats['score_cache_hits'] += 1
                    evidence.scores.move_to_end(key)
                    resolved[position] = evidence.scores[key]
                    continue
                if cacheable and key in pending:
                    evidence.stats['score_cache_hits'] += 1
                    pending[key].append(position)
                    continue
                # Body dimensions are fixed; face dimensions are at most 1024.
                estimate = (len(left)+len(right))*(4096*4+512)+4096
                if estimate > pool.limit//4:
                    pool.fallback('body_proof_admission')
                    resolved[position] = evidence.compare(left, right, kind)
                    continue
                a = evidence.features(left, kind)
                b = evidence.features(right, kind)
                from .body_numeric import lookup
                # The queue estimate includes these masks once the job is admitted.
                with evidence.votes(left, right, kind) as votes:
                    identity, found = lookup(a, b, kind, votes)
                if found is not None:
                    evidence.stats['score_cache_hits'] += 1
                    resolved[position] = found
                    if cacheable:evidence.remember(key,found)
                    continue
                evidence.charge(len(left)*len(right), kind)
                for vector in a+b:
                    vector.flags.writeable = False
                positions = [position]
                if cacheable:
                    pending[key] = positions
                yield key, positions, (a, b, *votes), estimate, cacheable, identity
        for item, value in map_bounded(_compare, prepare(), stream=True, cost=lambda item: item[3],
                                      payload=lambda item: item[2], kind='body_witness_proofs'):
            key, positions, _, _, cacheable, identity = item
            from .body_numeric import publish
            value = publish(identity, value)
            if cacheable:
                evidence.remember(key, value)
            for position in positions:
                resolved[position] = value
        # A duplicate can be discovered after the original job retired.
        for key, positions in pending.items():
            value = resolved[positions[0]]
            for position in positions:
                resolved[position] = value
        for position, (metadata, _, _, _) in enumerate(batch):
            yield metadata, resolved[position]
