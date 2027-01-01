from collections import Counter

import numpy as np
import pytest

from stash_ai.recognition import run_cache, scoring
from stash_ai.recognition.clustering import Group
from stash_ai.recognition.paged_references import pack, scope
from tests.test_recognition_clustering import setup
from tests.test_recognition_identity_merges import changed
from tests.test_recognition_score_blocks import groups, immutable


@pytest.mark.parametrize('budget', [0, 2048, 2**20])
def test_paged_matrices_respect_subcap_without_changing_scores(tmp_path, budget):
    config = changed(setup(tmp_path), execution=dict(rebuild_storage='disk', rebuild_matrix_cache_bytes=budget))
    refs, query = groups(32)
    expected = [(group.identifier, mean, low) for group, mean, low in scoring.comparisons(refs, query)]
    with run_cache.scope(config) as cache, scope(config):
        paged = [Group(g.identifier, pack(g.samples), True) for g in refs]
        for _ in range(2):
            assert [(g.identifier, mean, low) for g, mean, low in scoring.comparisons(paged, query)] == expected
        stored = [k for k in cache.entries if k[0] == 'paged-matrix']
        assert bool(stored) == (budget == 2**20)
        assert cache.matrix_bytes == sum(cache.entries[k][1] for k in stored) <= budget
        cache.retain_numeric()
        assert not cache.matrices and not cache.matrix_bytes


def test_paged_and_in_memory_blocks_compete_in_one_matrix_lru():
    cache = run_cache.Cache(6000, 1600)
    cache.put(('matrix', 0), 0, 128)
    cache.put(('paged-matrix', 1), 1, 128)
    assert cache.get(('matrix', 0)) == 0
    cache.put(('paged-matrix', 2), 2, 128)
    assert cache.get(('paged-matrix', 1)) is run_cache.MISSING
    assert cache.get(('matrix', 0)) == 0
    cache.configure_working(1200, 6000)
    assert cache.matrix_bytes == cache.size == 640
    cache.clear()
    assert not cache.matrices and cache.matrix_bytes == 0


def test_exact_pair_tokens_survive_trial_boundary_and_preserve_order(tmp_path, monkeypatch):
    x, y = immutable([1,0]), immutable([0,1])
    banks = [(x,y), (x,), (y,x)]
    with run_cache.scope(setup(tmp_path)) as cache:
        expected = [run_cache.cross_scores(a,b) for a in banks for b in banks]
        cache.retain_numeric()
        counts = Counter(k[0] for k in cache.entries)
        assert counts['pair'] == 9 and counts['pair-bank'] == 3
        monkeypatch.setattr(np, 'dot', lambda *args: pytest.fail('duplicated view comparison'))
        assert [run_cache.cross_scores(tuple(map(immutable,a)),b) for a in banks for b in banks] == expected
