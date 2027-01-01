"""Exact scalar comparisons share byte owners without trusting row or page IDs."""
from collections import Counter

import numpy as np
import pytest

from stash_ai.recognition import run_cache
from stash_ai.recognition.clustering import Group, _similarities
from tests.test_recognition_clustering import setup
from tests.test_recognition_score_blocks import immutable


def test_token_order_duplicates_mutability_and_eviction():
    cache = run_cache.Cache(4096, 0)
    x, y = immutable([1,0]), immutable([0,1])
    first = cache.sample_token((x, y))
    assert first is not None
    assert cache.sample_token((immutable(x), immutable(y))) is first
    assert cache.sample_token((y, x)) is not first
    assert cache.sample_token((x, x, y)) is not first
    assert cache.sample_token((x.copy(),)) is None
    assert cache.sample_token((x[:1],)) is None
    assert cache.sample_token((x[::-1],)) is None
    assert cache.sample_token((x.astype('float64'),)) is None
    # The pair entry may outlive either token. Its key must be unreachable.
    old = ('scalar-query', first, first)
    cache.put(old, 'previous score', 128)
    cache.discard(lambda key: key[0]=='scalar-bank')
    new = cache.sample_token((x, y))
    assert new is not first
    assert cache.get(old) == 'previous score'
    assert cache.get(('scalar-query', new, new)) is run_cache.MISSING
    assert cache.sample_token((x,)*128) is None
    assert run_cache.Cache(0,0).sample_token((x,)) is None


@pytest.mark.parametrize('storage', ['memory', 'disk'])
def test_scalar_results_preserve_exact_values_and_share_samples(tmp_path, storage, monkeypatch):
    from stash_ai.recognition.paged_references import pack, scope
    from tests.test_recognition_identity_merges import changed
    config = changed(setup(tmp_path), execution={'rebuild_storage': storage})
    rng = np.random.default_rng(515)
    samples = tuple(immutable(rng.normal(size=512)) for _ in range(20))
    queries = [immutable(rng.normal(size=512)) for _ in range(40)]
    expected = [_similarities(Group('first', samples, True), q) for q in queries]
    with run_cache.scope(config) as cache, scope(config):
        group = Group('second', pack(samples), True)
        assert [_similarities(group, q) for q in queries] == expected
        counts = Counter(k[0] for k in cache.entries)
        assert counts['scalar-bank'] == 1 + len(queries)
        assert counts['scalar-query'] == len(queries)
        assert cache.size < sum(v.nbytes for v in samples)*len(queries) // 4
        real = np.dot
        monkeypatch.setattr(np, 'dot', lambda *args: pytest.fail('compared retained content twice'))
        assert [_similarities(group, immutable(q)) for q in queries] == expected
        monkeypatch.setattr(np, 'dot', real)
        q = queries[0].copy()
        assert _similarities(group, q) == expected[0]
        q *= -1
        assert _similarities(group, q) != expected[0]
        group.samples = pack(tuple(immutable(-s) for s in samples))
        assert _similarities(group, queries[0]) != expected[0]
        assert cache.size <= cache.limit
