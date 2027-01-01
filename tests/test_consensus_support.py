from dataclasses import replace
from itertools import combinations

import pytest

from stash_ai.recognition.body_numeric import Reduction
from stash_ai.recognition.scene_consensus import Pair
from stash_ai.recognition.strict_cohorts import cohorts, corroborated
from tests.test_scene_consensus import config


STRONG = Pair(.40, .10, .20, .60, (10, 10))
SPARSE = Pair(.08, .02, .03, .12, (2, 3))


def plans(people, **kwargs):
    pairs = dict.fromkeys(combinations(people, 2), STRONG)
    for k, v in kwargs.items():
        pairs[tuple(k)] = v
    return pairs


def resolve(pairs, config):
    return list(cohorts(pairs, lambda a, b: pairs.get((a, b)), config))


def test_sparse_pair_can_only_confirm_existing_dense_graph(config):
    pairs = plans('abcdefgh', ab=SPARSE)
    ((people, links),) = resolve(pairs, config)
    assert people == tuple('abcdefgh')
    assert not links[0]['decisive']
    assert links[0]['sparse_support'] == dict(a=list('cdefgh'), b=list('cdefgh'))
    assert resolve(dict(reversed(list(pairs.items()))), config) == [(people, links)]
    assert not resolve(plans('abcdefg', ab=SPARSE), config)
    # Retain two neighbours on one side, even though the graph is still dense.
    for q in 'cdef':
        pairs['a', q] = replace(STRONG, mean=.11)
    assert not resolve(pairs, config)
    pairs = plans('abcdefgh', ab=SPARSE)
    for q in 'cdefgh':
        pairs['a', q] = replace(STRONG, support=(2, 4))
    assert not resolve(pairs, config)


@pytest.mark.parametrize('bad', [
    None, replace(SPARSE, mean=.01), replace(SPARSE, minimum=-.06), replace(SPARSE, tail=-.04),
    replace(SPARSE, peak=.09), replace(SPARSE, support=(1, 3)), replace(SPARSE, support=(2, 8)),
    replace(SPARSE, mean=float('nan'))])
def test_sparse_cannot_override_missing_or_contradictory_evidence(config, bad):
    assert not resolve(plans('abcdefgh', ab=bad), config)


class Evidence:
    def __init__(self, scores):
        self.scores = scores

    def compare(self, a, b):
        values = [(self.scores.get((x['id'], y['id']), .43), (i, j))
                  for i, x in enumerate(a) for j, y in enumerate(b)]
        low, where = min(values)
        return Reduction(sum(v for v, _ in values) / len(values), low, where)


@pytest.mark.parametrize('case', [
    'ok', 'two_in_row', 'two_in_column', 'two_in_matrix', 'two_pairs', 'weak_row',
    'capped', 'another_core', 'duplicate', 'weak_faces', 'withdrawal', 'short', 'below_limit'])
def test_single_minimum_rechecks_row_column_and_complement(config, case):
    config.data['sapiensid']['global_matching'].update(match_threshold=.11, cohesion_threshold=.02)
    people = 'abcdefg' if case == 'short' else 'abcdefgh'
    ((_, links),) = resolve(plans(people), config)
    bank = {}
    for p in people:
        refs = [dict(id=p+str(i)) for i in range(9)]
        bank[p] = dict(refs=refs, support=len(refs), cores=[refs])
    scores = {('a3', 'b5'): -.053}
    if case == 'two_in_row':
        scores['a3', 'b2'] = -.051
    if case == 'two_in_column':
        scores['a0', 'b5'] = -.051
    if case == 'two_in_matrix':
        scores['a4', 'b2'] = -.051
    if case == 'two_pairs':
        scores['c0', 'd4'] = -.052
    if case == 'weak_row':
        scores.update({('a3', 'b'+str(i)): .01 for i in range(9) if i != 5})
    if case == 'another_core':
        bank['b']['cores'].append(bank['b']['refs'][:1])
    if case == 'capped':
        bank['a']['support'] += 1
    if case == 'duplicate':
        bank['a']['refs'][-1] = bank['a']['refs'][0]
    if case == 'weak_faces':
        links[0]['mean'] = .20
    if case == 'withdrawal':
        links[0]['withdrawals'] = [('x','a')]
    if case == 'below_limit':
        scores['a3', 'b5'] = -.065
    assert corroborated(links, bank, Evidence(scores), config) is (case == 'ok')
    if case == 'ok':
        assert links[0]['isolated_body_minimum']['observations'] == ['a3', 'b5']
        assert links[0]['body']['minimum'] == -.053
