from itertools import combinations

import pytest

from stash_ai.recognition.body_identity import policy
from stash_ai.recognition.database import FaceDatabase, encoded
from stash_ai.recognition.scene_consensus import Pair
from stash_ai.recognition.strict_cohorts import cohorts, corroborated, dense
from tests.test_recognition_body_identity import scene
from tests.test_scene_consensus import add, config


STRONG = Pair(.24,-.01,.11,.44,(5,7))
WEAK = Pair(.08,-.06,-.01,.21,(5,7))


def evaluate(pairs, config, missing=None):
    return [people for people,_ in cohorts(pairs,lambda a,b:pairs.get((a,b),missing),config)]


def test_redundant_support_checks_even_missing_edges(config):
    pairs = {k:STRONG for k in combinations('abcde',2) if k not in (('a','d'),('a','e'))}
    assert evaluate(pairs,config,WEAK) == [tuple('abcde')]
    assert evaluate(dict(reversed(list(pairs.items()))),config,WEAK) == [tuple('abcde')]
    for failure in (None,Pair(.02,-.01,.01,.25,(5,7)),Pair(.14,-.28,-.15,.42,(5,7))):
        assert not evaluate(pairs,config,failure)
    # A single physically disputed pair invalidates the entire component.
    pairs['a','e'] = None
    assert not evaluate(pairs,config,WEAK)


def test_no_bridge_or_transitive_chain(config):
    edges = list(combinations('abc',2)) + list(combinations('cde',2))
    graph = {p:{q for q in 'abcde' if (p,q) in edges or (q,p) in edges} for p in 'abcde'}
    assert not dense(graph,list('abcde'))
    for selection in (edges, [('a','b'),('b','c')], [('a','b'),('c','d'),('b','c')]):
        assert not evaluate(dict.fromkeys(selection,STRONG),config,WEAK)


def test_close_outside_competitor_and_single_outlier_veto(config):
    pairs = {('a','b'):STRONG,('a','c'):Pair(.236,-.14,-.11,.60,(5,5))}
    assert not evaluate(pairs,config)
    assert not evaluate({('a','c'):Pair(.17,.01,.011,.59,(4,4))},config)
    assert not evaluate({('a','c'):Pair(.121,.011,.012,.46,(4,4))},config)


def test_body_disagreement_refutes_face_consensus(config):
    class Reject:
        def compare(self, a, b):
            return .26,-.21
    bank = {p:dict(refs=[1],support=5) for p in 'ab'}
    assert not corroborated([dict(people='ab',local_match=True)],bank,Reject(),config)


@pytest.mark.parametrize('storage', ['memory','disk'])
def test_frozen_multi_scene_reconciliation_and_budget(config,storage):
    from stash_ai.recognition.paged_references import scope
    config.data['execution']['rebuild_storage'] = storage
    config.data['sapiensid']['global_matching'].update(match_threshold=.20,cohesion_threshold=.15)
    with FaceDatabase(config.database) as state, scope(config):
        db = state.connection
        items = []
        # Face agreement is decisive. Body references corroborate their means
        # but miss the ordinary body-only threshold. All scans are required.
        for i,owner in enumerate('abc',1):
            item,ids = scene(db, config, str(i), vectors=[[1,0] if i!=2 else [.15,.989]]*5)
            add(db,item,owner,range(5),1.)
            items.append(item)
            for identity in ids:
                db.execute("INSERT INTO body_members (observation,person,policy,role,status,proof) VALUES (?,?,?,'anchor','accepted',?)",
                           (identity,owner,policy(config),encoded(dict(reason='body_scene_core',reference_scope='global'))))
        db.commit()
        from stash_ai.recognition.scene_consensus import finalize
        assert not finalize(db,config,'scope','ns',{'1','2'},dict(decisions=[]))
        config.data['sapiensid']['global_matching']['match_threshold'] = .10
        db.execute('UPDATE body_members SET policy=?',(policy(config),))
        config.data['sapiensid']['execution']['max_candidate_pairs'] = 1
        assert not finalize(db,config,'scope','ns',{'1','2','3'},dict(decisions=[]))
        config.data['sapiensid']['execution']['max_candidate_pairs'] = 100
        decisions = finalize(db,config,'scope','ns',{'1','2','3'},dict(decisions=[]))
        assert len(decisions) == 1 and decisions[0]['people'] == list('abc')
        assert len(decisions[0]['strict_consensus']['links']) == 3
        assert all('body' in link for link in decisions[0]['strict_consensus']['links'])


def test_local_support_is_required_for_an_isolated_peak(config):
    from dataclasses import replace
    from stash_ai.recognition.strict_cohorts import strong
    from stash_ai.recognition.scene_consensus import local_match
    weak = Pair(.14,-.04,.01,.37,(2,20))
    assert not strong(replace(weak,peak=.48),config)
    assert not strong(replace(weak,local=((.18,(1,10)),)),config)
    assert strong(replace(weak,local=((.18,(2,10)),)),config)
    local = Pair(.14,-.01,.026,.29,(2,18),((.14,(2,18)),))
    assert local_match(local,config)
    assert not local_match(replace(local,local=((.11,(2,18)),)),config)
    assert not local_match(replace(local,peak=.20),config)
    assert not local_match(replace(local,tail=.012),config)


def test_one_borderline_non_edge_needs_every_body_core(config):
    config.data['sapiensid']['global_matching'].update(match_threshold=.11,cohesion_threshold=.075)
    from dataclasses import replace
    pairs = dict.fromkeys(combinations('abcd',2), STRONG)
    pairs['a','b'] = replace(WEAK,tail=-.06)
    ((people,links),) = cohorts(pairs,lambda a,b:pairs[a,b],config)
    assert people == tuple('abcd')
    assert [l['people'] for l in links if l['needs_body']] == [['a','b']]
    class Evidence:
        def compare(self, a, b):
            return (.28,.01) if 'conflict' in (a,b) else (.28,.18)
    evidence = Evidence()
    bank = {p:dict(refs=p,cores=[p],support=6) for p in people}
    assert corroborated(links,bank,evidence,config)
    assert not corroborated(links,{p:bank[p] for p in 'bcd'},evidence,config)
    bank['a']['cores'].append('conflict')
    assert not corroborated(links,bank,evidence,config)
    pairs['c','d'] = pairs['a','b']
    assert not evaluate(pairs,config)
    pairs['a','b'] = STRONG
    pairs['c','d'] = replace(WEAK,tail=-.06,mean=.02)
    assert not evaluate(pairs,config)
