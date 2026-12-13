from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from stash_ai.recognition.hybrid_evidence import scores
from stash_ai.recognition.hybrid_query_index import QueryIndex, _exact
from stash_ai.recognition.hybrid_queries import choose


@pytest.mark.parametrize('width', [4, 512])
@pytest.mark.parametrize('length', [1, 7, 64, 129])
def test_broadcast_scores_preserve_scalar_proof_values(width, length):
    rng = np.random.default_rng(23)
    matrix = rng.normal(size=(length, width)).astype('float32')
    queries = rng.normal(size=(16, width)).astype('float64')
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    low, mean = _exact(queries, matrix)
    for i, face in enumerate(queries):
        assert scores(face[None], matrix) == dict(minimum=low[i], mean=mean[i])


@pytest.mark.parametrize('budget', [0, 64*1024**2])
def test_scored_order_preserves_rivals_births_floors_and_last_partial_group(budget):
    rng = np.random.default_rng(87)
    def unit(n):
        values = rng.normal(size=(n, 32)).astype('float32')
        return values / np.linalg.norm(values, axis=1)[:, None]
    banks = [(SimpleNamespace(person=str(i)), i, np.empty((0, 3)), unit(i % 5 + 1)) for i in range(71)]
    banks.append((SimpleNamespace(person='alias'), 71, banks[0][2], banks[0][3]))
    queries = list(enumerate(unit(33)))
    with closing(QueryIndex(banks, budget)) as index:
        assert index.score_rows == (16 if budget else 1)
        for floor in (-1., 0., .3):
            for row, face, candidates in index.scored(iter(queries), floor, {'3', '23'}):
                assert face is queries[row][1]
                def options(items):
                    return [(v['mean'], bank[0].person, v['minimum'] >= floor, bank[1]) for bank, v in items]
                expected = options(index._scalar(face, floor, {'3', '23'}))
                actual = options(candidates)
                assert actual == expected
                assert choose(actual, .025) == choose(expected, .025)


def test_empty_catalogue_streams_without_scores():
    with closing(QueryIndex([], 0)) as index:
        assert [list(c) for _, _, c in index.scored([('a', np.ones(2))], 0.)] == [[]]
