from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from stash_ai.recognition.scene_consensus import Pair, measure
from stash_ai.recognition.strict_cohorts import cohorts, corroborated
from tests.test_scene_consensus import config
from tests.test_strict_cohorts import STRONG


def test_reciprocal_support_uses_only_independent_rows_and_both_directions():
    a = SimpleNamespace(samples=np.eye(3))
    b = SimpleNamespace(samples=np.asarray([[.4,.3,.2],[0.,0.,0.],[0.,0.,0.]]))
    all_rows = {'x':[0,1,2]}
    assert measure(a,b,all_rows,all_rows).reciprocal == 0.
    assert measure(b,a,all_rows,all_rows).reciprocal == 0.
    assert measure(a,b,all_rows,{'x':[0]}).reciprocal == pytest.approx(.3)


@pytest.mark.parametrize('block', ['none','support','reciprocal','neighbours','mean','floor','double'])
def test_distant_views_cannot_nominate_or_replace_body_proof(config,block):
    config.data['sapiensid']['global_matching'].update(match_threshold=.11,cohesion_threshold=.075,min_support=2)
    weak = Pair(.036,-.1,-.06,.31,(12,16),reciprocal=.15)
    changes = {'support':dict(support=(6,16)), 'reciprocal':dict(reciprocal=.09),
               'mean':dict(mean=.02), 'floor':dict(minimum=-.2)}
    people = 'abcd' if block=='neighbours' else 'abcde'
    pairs = dict.fromkeys(combinations(people,2), STRONG)
    pairs['a','b'] = replace(weak, **changes.get(block,{}))
    if block=='double':
        pairs['c','d'] = weak
    plans = list(cohorts(pairs, lambda a,b:pairs[a,b], config))
    assert bool(plans) == (block=='none')
    if not plans:
        return
    (_, links), = plans
    edge, = [l for l in links if l['needs_body']]
    assert not edge['decisive'] and edge['shared_neighbours']==3
    evidence = SimpleNamespace(compare=lambda a,b:(.32,.16))
    bank = {p:dict(refs=[p],cores=[[p]],support=6) for p in people}
    assert corroborated(links, bank, evidence, config)
    bank['a']['support']=1
    assert not corroborated(links, bank, evidence, config)
    del bank['a']
    assert not corroborated(links, bank, evidence, config)
