from itertools import combinations
from types import SimpleNamespace
import json

import numpy as np
import pytest

from stash_ai.recognition.auxiliary_ownership import review
from stash_ai.recognition.scene_consensus import Pair, direct_support
from stash_ai.recognition.strict_cohorts import cohorts
from tests.test_scene_consensus import config


def test_distinct_weak_crop_does_not_veto_or_inherit_the_face():
    for head, shoulder, score, hold in [(20,False,.10,True), (150,False,.10,False),
                                        (20,True,.10,False), (20,False,.3,False)]:
        points = [[-1,-1]] * 7
        points[1] = [head,40]
        if shoulder:
            points[5] = [50,70]
        row = dict(id='q',cue=7,geometry=json.dumps(dict(bounds=[0,0,200,100],keypoints=points)),
                   quality=json.dumps(dict(quality=dict(embedding_foreground='full',frame_size=[200,100],
                       border_edges=3,width=200,detected_people=1,keypoints=8))))
        decision = dict(reason='frozen_face_body_bank',status='accepted',person='a',role='auxiliary',
                        score=score,minimum=.01,threshold=.07)
        review([row],{'q':decision},dict(face_regions={7:[[140,30,170,60]]},
                                        unlinked_faces=[(7,'b',None)]),None)
        assert decision['person'] == (None if hold else 'a')
        if hold:
            assert decision['reason']=='disconnected_body_closeup'
            assert decision['previous_attempts'][0]['person']=='a'


def graph():
    strong = Pair(.24,-.01,.11,.44,(5,7))
    weak = Pair(.08,-.06,-.01,.21,(5,7))
    pairs = dict.fromkeys(combinations('abc',2),strong)
    pairs['a','d'] = Pair(.23,-.01,.08,.42,(6,2),((.24,(6,2)),))
    pairs['b','d'] = pairs['c','d'] = weak
    return pairs


def bank(values):
    return SimpleNamespace(samples=[np.array([v, np.sqrt(1-v*v)]) for v in values],
                           sample_ids=tuple(map(str,range(len(values)))))


@pytest.mark.parametrize('block', ['none','one_vote','rival','cross_scene','missing',
                                   'another_leaf','incomplete','less_support','duplicate','no_local'])
def test_local_extension_needs_two_direct_witnesses_per_query_and_a_dense_core(config,block):
    pairs = graph()
    groups = dict(a=bank([.7,.65,.1,.1,.1,.1]), b=bank([.2]*4), c=bank([.15]*4), d=bank([1.,1.]))
    if block == 'one_vote':
        groups['a'] = bank([.7]+[.1]*5)
    elif block == 'rival':
        groups['e'] = bank([.64])
    elif block == 'less_support':
        groups['b'] = bank([.2]*6)
    elif block == 'missing':
        pairs['c','d'] = None
    elif block == 'another_leaf':
        pairs['a','e'] = pairs['a','d']
    elif block == 'incomplete':
        pairs.pop(('b','c'))
    elif block == 'no_local':
        config.data['clustering']['same_scene_match_bonus'] = 0
    sources = {p:{'scan':list(range(len(g.samples)))} for p,g in groups.items()}
    if block == 'duplicate':
        sources['d'] = {'scan':[0]}
    elif block == 'cross_scene':
        sources['d'] = {'other':[0,1]}

    def verify(query,target,core):
        return direct_support(groups,sources,query,target,core,pairs[tuple(sorted((query,target)))],config)

    def evaluate(ordered):
        return list(cohorts(ordered,lambda a,b:pairs.get((a,b)),config,verify=verify))
    result = evaluate(pairs)
    assert result == evaluate(dict(reversed(list(pairs.items()))))
    if block != 'none':
        assert not result
    else:
        (people,links), = result
        assert people == tuple('abcd') and len(links)==6
        proof, = [l['direct_local_support'] for l in links if 'direct_local_support' in l]
        assert proof['target']=='a' and proof['source']=='d'
        assert len(proof['votes'])==2 and all(len(v['witnesses'])==2 for v in proof['votes'])


@pytest.mark.parametrize('block', ['none','outside','missing','weak_body','wrong_scan','weak_core','small'])
def test_smaller_local_bank_must_have_strong_body_support_and_direct_face_votes(config,block):
    from stash_ai.recognition.strict_cohorts import corroborated
    config.data['clustering']['view_ambiguity_margin']=.02
    config.data['sapiensid']['global_matching'].update(match_threshold=.15,cohesion_threshold=.1)
    groups=dict(a=bank([.7,.6]+[.15]*7), b=bank([.2]*10), c=bank([.15]*4),
                d=bank([1.]*(2 if block=='small' else 3)), e=bank([.64 if block=='outside' else .59]))
    sources={p:{'here':list(range(len(g.samples)))} for p,g in groups.items()}
    pair=Pair(.185,.03,.07,.5,(9,3),((.185,(9,3)),))
    proof=direct_support(groups,sources,'d','a','abc',pair,config)
    if block in ('outside','small'):
        assert proof is None
        return
    assert proof and proof['require_local_body']
    banks={p:dict(refs=[dict(scan='here')],cores=[[p]],support=5) for p in 'ad'}
    if block=='missing':
        del banks['a']
    if block=='wrong_scan':
        banks['d']['refs'][0]['scan']='other'
    link=dict(people=['a','d'],direct_local_support=proof,local_match=True)
    def compare(first,second):
        if block=='weak_body' or block=='weak_core' and first==['a']:
            return .4,.12
        return .4,.32
    assert corroborated([link],banks,SimpleNamespace(compare=compare),config) is (block=='none')
