from itertools import permutations
from types import SimpleNamespace
import numpy as np
from stash_ai.recognition.frozen_subgroups import Edges
from stash_ai.recognition.view_diagnostics import distribution


def test_all_tied_proper_cliques_are_proposed_without_order_bias():
    graph = Edges(2**20)
    for a,b in ('ab','ac','bc','bd'):
        graph.add(a,b,.95)
    expected = {tuple(p) for p in ('ab','ac','bc','bd','abc')}
    for people in permutations('abcd'):
        assert set(graph.proposals(people,.9,0)) == expected
        assert graph.proposals(people,.9,.03) == ()


def test_distribution_does_not_trim_the_real_minimum():
    a = SimpleNamespace(examples=np.eye(2), support_count=2)
    b = SimpleNamespace(examples=np.array([[1.,0.],[.8,.6]]), support_count=2)
    r = distribution(a,b,.3,.2)
    assert r['violations']==1 and r['affected_witnesses']==[1,1]
    assert r['leave_weakest_out'][0]['minimum']==.8
    assert r['leave_weakest_out'][1]['minimum']==.6
    assert a.examples[1,0]==0
