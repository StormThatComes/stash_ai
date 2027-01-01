from dataclasses import replace

import pytest

from stash_ai.recognition.scene_consensus import Pair
from stash_ai.recognition.strict_cohorts import cohorts, corroborated, strong
from tests.test_scene_consensus import config


LOCAL = Pair(.14, .01, .07, .35, (3,24), ((.15,(3,16)),))
REMOTE = Pair(.16, .01, .03, .31, (3,3))


def plans(c, external=REMOTE, local=LOCAL, **extra):
    pairs = {('a','b'):local, ('a','c'):external}
    if extra:
        pairs['a','d'] = extra['other']
    return list(cohorts(pairs, lambda a,b:pairs.get((a,b)), c))


def test_compact_remote_link_cannot_join_local_cluster(config):
    assert strong(REMOTE,config)
    ((people, links),) = plans(config)
    assert people==('a','b')
    assert links[0]['local_challenge']['rival']=='c'
    assert not plans(config, other=REMOTE)
    assert not plans(config, replace(REMOTE,mean=.18))
    assert not plans(config, replace(REMOTE,peak=.36))
    assert not plans(config, replace(REMOTE,support=(3,8)))
    assert not plans(config, local=replace(LOCAL,tail=.04))


@pytest.mark.parametrize('block', ['none','unknown_scan','no_local','missing','weak','inherited'])
def test_local_match_requires_independent_body_evidence_across_all_original_cores(config, block):
    config.data['sapiensid']['global_matching'].update(match_threshold=.11,cohesion_threshold=.08,min_support=2)
    ((_,links),) = plans(config)
    if block!='unknown_scan':
        links[0]['local_challenge']['scan']='here'
    bank={p:dict(refs=[dict(scan='here'),dict(scan='here')],cores=[[p]],support=6) for p in 'ab'}
    if block=='no_local':
        bank['b']['refs'][1]['scan']='elsewhere'
    if block=='missing':
        del bank['a']
    if block=='inherited':
        bank['a']['cores'].append(['inherited'])

    class Evidence:
        def compare(self, a, b):
            return .30, .02 if block=='weak' or a==['inherited'] else .15

    assert bool(corroborated(links, bank, Evidence(), config)) == (block=='none')
