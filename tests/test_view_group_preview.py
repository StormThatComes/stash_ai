from itertools import combinations
from stash_ai.recognition.frozen_subgroups import Edges
from stash_ai.recognition.view_group_preview import evaluate, variants


def test_overlapping_nines_have_an_eight_member_core_but_no_transitive_union():
    graph = Edges(1<<20)
    core = tuple(range(8))
    for p,q in combinations(range(10),2):
        if (p,q)!=(8,9):
            graph.add(p,q,.5)
    before = graph.scores.copy()
    def decide(group, complete, parent):
        assert complete and len(parent)==10
        return dict(nearest_rival=dict(rival=min(set(parent)-set(group)),gap=-.01), blocker='competing_view')
    rows = list(evaluate(list(range(10)),graph,.3,decide))
    assert {r['people'] for r in rows}=={core+(8,),core+(9,),core}
    assert [r['links'] for r in rows]==[8,8,8]
    assert rows[-1]['kind']=='shared' and all(r['blocker']=='competing_view' for r in rows)
    assert graph.scores==before
    assert not variants(range(10),graph,.3,limit=2)


def test_no_bridge_or_partial_graph():
    graph = Edges(1<<20)
    graph.add('a','b',.5)
    graph.add('b','c',.5)
    assert variants('acb',graph,.3)==[(('a','b'),'complete'),(('b','c'),'complete')]
    graph.available=False
    assert not variants('abc',graph,.3)


def test_preview_preserves_the_frozen_plan_and_all_outsiders(tmp_path, monkeypatch):
    from stash_ai.recognition.clustering import cluster_scene
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.global_views import consolidation_plan
    from tests.test_recognition_anchor_views import config_for
    from tests.test_recognition_clustering import scan
    from tests.test_recognition_global_views import views
    from tests.test_recognition_rebuild import changed
    from tests.test_recognition_subcomponents import vector

    config=changed(config_for(tmp_path),recognition={'match_threshold':.9,'ambiguity_margin':.1},
                   clustering={'view_match_threshold':.9,'view_ambiguity_margin':.1})
    with FaceDatabase(config.database) as db:
        strict=changed(config,recognition={'match_threshold':.99999,'ambiguity_margin':.000001})
        for scene,angle in enumerate((0,5,29),1):
            sid,_=scan(db,config,str(scene),[vector(angle)]*3)
            cluster_scene(db,sid,strict)
        frozen=views(db,config)
        expected=consolidation_plan(db.connection,frozen,config)
        rows=[]
        assert expected==consolidation_plan(db.connection,frozen,config,preview=rows.append)
        assert len(rows)==2
        assert all(r['rival'] and r['rival'] not in r['people'] and r['links']==1 for r in rows)
        assert all(r['blocker']=='competing_view' for r in rows)
        for i,(owner,) in enumerate(db.connection.execute('SELECT id FROM people').fetchall()):
            db.connection.execute('UPDATE people SET performer=? WHERE id=?',(str(i+1),owner))
        db.connection.commit()
    from stash_ai.recognition import goal_builder_catalogue
    from stash_ai.recognition.view_group_preview import preview
    monkeypatch.setattr(goal_builder_catalogue, 'namespace', lambda cfg: 'ns')
    catalogue = goal_builder_catalogue.Catalogue(config)
    result = preview(catalogue, {'1','2','3'})
    assert len(result)==2 and all(r['rival'] in {'1','2','3'} for r in result)
