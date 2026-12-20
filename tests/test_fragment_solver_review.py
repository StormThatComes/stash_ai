from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
from stash_ai.recognition.view_group_preview import variants
from stash_ai.recognition.frozen_subgroups import Edges
from stash_ai.recognition.view_review_details import coverage
from stash_ai.recognition.merge_goal_identity import continuity
from stash_ai.recognition.view_pair_cache import score, measure
from stash_ai.recognition.global_views import IdentityView
from stash_ai.recognition.clustering import Group
from tests.test_recognition_merge_identity_policy import member, goals, status
from tests.test_recognition_merge_report import seeded
from benchmarks.view_incremental import Memory, compare


def test_status_preserves_empty_and_three_independent_limits():
    graph = Edges(1024*1024)
    for pair in combinations(range(32),2):
        graph.add(*pair,.9)
    audit={}
    assert variants(range(32),graph,.5,audit=audit) and audit['status']=='complete'
    assert not variants(range(33),graph,.5,audit=audit) and audit['status']=='vertex_limit'
    graph.available=False
    assert not variants(range(3),graph,.5,audit=audit) and audit['status']=='memory_budget'
    assert coverage(128,128)['status']=='complete' and coverage(129,128)['omitted']==1
    assert coverage(8,8)['omitted']==0 and coverage(9,8)['status']=='truncated'


def test_identity_cue_loss_and_unassigned_cannot_improve_guarded_score():
    goal=goals([member('a',core=4,scenes=['one','one','two','two'])])
    def result(s):
        return status(goal,{f'a-{i}':x for i,x in enumerate(s)})
    split,partial = result('aabb'),result('aaab')
    assert continuity(split)<continuity(partial)
    assert partial['groups'][0]['cross_scene_pairs']==4
    assert partial['groups'][0]['cross_scene_retained']==2
    assert continuity(dict(partial,admissible=False))==continuity(dict(split,admissible=False))
    assert continuity(result(['a','a','a',None]))[1]==-1


def test_cache_changes_with_policy_witness_or_source(tmp_path):
    cfg,_=seeded(tmp_path)
    sample=np.array([1.,0.],dtype='<f4')
    group=Group('a',[sample],True,('x',))
    v=IdentityView(group,'neutral','x',('x',),1,(sample,))
    w=replace(v,group=replace(group,identifier='b'))
    counts=Counter()
    with measure(Memory(8192),counts,True,sha256()):
        score(v,w,cfg)
        score(v,w,cfg)
        score(v,replace(w,support=('b',)),cfg)
        score(v,replace(w,source_scenes=('other',)),cfg)
        config=replace(cfg,data={**cfg.data,'recognition':{**cfg.data['recognition'],'match_threshold':.8}})
        score(v,w,config)
    assert counts['hits']==1 and counts['pairs']==5


def test_comparison_has_no_catalogue_writes_and_no_false_cache_claim(tmp_path):
    cfg,_ = seeded(tmp_path,[[1.,0.],[.99,.14106736],[0.,1.]])
    previous=cfg.database.read_bytes()
    result=compare(cfg,repeats=1,budget=0)
    assert result['status']=='inconclusive'
    assert cfg.database.read_bytes()==previous


def test_review_retains_exact_omitted_count_for_ninth_event():
    import sqlite3
    from stash_ai.recognition.subcomponent_review import Review
    db=sqlite3.connect(':memory:')
    db.executescript("""
        CREATE TABLE identity_merges(source TEXT, target TEXT);
        CREATE TABLE candidates(id TEXT PRIMARY KEY, person TEXT, payload TEXT);
        INSERT INTO candidates VALUES ('1','a','{}');
    """)
    review=Review(db,{'a':'a'})
    for _ in range(9):
        review.note(dict(people=['a'],component_context='one'),'test')
    review.save()
    record=json.loads(db.execute('SELECT payload FROM candidates').fetchone()[0])
    assert len(record['final_view_review'])==8
    assert record['final_view_coverage']==coverage(9,8)
    db.close()


def test_review_drill_down_resolves_retained_pair(tmp_path):
    from stash_ai.recognition.view_review_details import load
    from stash_ai.recognition.database import FaceDatabase
    cfg,people=seeded(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db=state.connection
        witnesses=[db.execute('SELECT observation FROM members WHERE person=? LIMIT 1',(p,)).fetchone()[0] for p in people]
        run=[dict(reason='recheck_missing_frozen_pair',frozen_pair=dict(witnesses=witnesses[:2]))]
        db.execute("UPDATE candidates SET payload=json_set(payload,'$.final_view_review',json(?)) "
                   "WHERE id=(SELECT min(id) FROM candidates)",(json.dumps(run),))
        result=load(db,people,witnesses[:2],cfg)
        assert any('recheck_missing_frozen_pair' in r for r in result['history'])
        assert {r[0] for r in result['samples']}=={'Rival comparison','Original pair'}
        assert all(r[1] for r in result['samples'])


def test_dual_replay_equivalent_including_plan_and_assignment_digests(tmp_path):
    import math
    cfg,_ = seeded(tmp_path,[[math.cos(i*.2),math.sin(i*.2)] for i in range(4)],
        recognition=dict(match_threshold=.925,ambiguity_margin=.025),clustering=dict(view_match_threshold=.925))
    result=compare(cfg,repeats=1,budget=2**20)
    assert result['status']=='equivalent' and result['trials']['warm-0']['hits']>0
