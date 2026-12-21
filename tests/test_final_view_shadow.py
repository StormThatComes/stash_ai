from benchmarks.final_views import review
from stash_ai.recognition.final_view_shadow import affected, reconcile
from tests.test_recognition_body_integration import seeded


def test_changing_external_rival_keeps_stable_endpoints_in_scope():
    before = {('a','b'):dict(rival='c'),('e','f'):dict(rival='g')}
    after = {**before, ('a','b'):dict(rival='d')}
    assert affected(before,after,{'c':'d'}) == {('a','b')}
    assert affected(after,before,{'d':'c'}) == {('a','b')}


def test_missing_edge_and_historical_veto_cannot_train():
    data = {('a','b'):dict(blockers=[]),('b','c'):dict(blockers=[])}
    assert len(reconcile(('a','c'),data,data,data))==3
    assert not reconcile(('a','b'),data,data,data)
    data['a','b']['missing_original_cores'] = [['missing'],[]]
    assert 'hybrid.original_source_gap' in reconcile(('a','b'),data,data,data)


def test_replay_preserves_database(tmp_path):
    cfg,_,_,_ = seeded(tmp_path)
    before = cfg.database.read_bytes()
    result = review(cfg)
    assert result['status']=='observed'
    assert all(t['complete'] for t in result['transactions'])
    assert cfg.database.read_bytes()==before


def test_shared_pair_inside_each_diamond_still_faces_omitted_vertices():
    from stash_ai.recognition.view_group_preview import evaluate
    from stash_ai.recognition.frozen_subgroups import Edges
    from itertools import combinations
    for vertices in ('abcd','wxyz'):
        graph = Edges(100000)
        for pair in combinations(vertices,2):
            if pair != tuple(vertices[2:]):
                graph.add(*pair,.9)
        def decide(group,complete,*,parent):
            rival = sorted(set(parent)-set(group))[0]
            return dict(nearest_rival=dict(rival=rival,gap=0),blocker='competing_view')
        rows = list(evaluate(vertices,graph,.8,decide))
        shared = [r for r in rows if r['kind']=='shared']
        assert len(shared)==1 and shared[0]['people']==tuple(vertices[:2])
        assert shared[0]['blocker']=='competing_view'
