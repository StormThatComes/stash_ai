"""Pose hints may recover supported queries, never train another look."""
import json
import pytest

from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.view_prototypes import query_pose_matches, pose_matches
from tests.test_recognition_anchor_views import config_for, A, X, C
from tests.test_recognition_clustering import scan
from tests.test_recognition_scene_context import candidates


@pytest.mark.parametrize('count,same_time,accepted', [(2,False,True),(1,False,False),(2,True,False)])
def test_boundary_recovery_requires_independent_queries(tmp_path,count,same_time,accepted):
    config=config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        first,_=scan(db,config,'1',[A]*3+[X]*3,count=6)
        second,_=scan(db,config,'2',[C]*count,count=count)
        for row in db.connection.execute('SELECT id,geometry FROM observations WHERE scan=?',(second,)).fetchall():
            g=json.loads(row['geometry']);g[8]=80+.16*62
            assert not pose_matches(g,'other') and query_pose_matches(g,'other',relaxed=True)
            db.connection.execute('UPDATE observations SET geometry=? WHERE id=?',(json.dumps(g),row['id']))
        if same_time:db.connection.execute('UPDATE observations SET seconds=0 WHERE scan=?',(second,))
        db.connection.commit()
        selected=[dict(scene='1',scan=first),dict(scene='2',scan=second)]
        rebuild_selected(db,selected,config)
        rows=candidates(db,second,config)
        assert all((r[0]=='accepted')==accepted for r in rows)
        if accepted:
            assert all(r[2]['reason']=='pose_uncertain_identity' and r[2]['reference_role']=='attachment' for r in rows)
            assert all(r[2]['pose_recovery']['minimum_query_support']==2 for r in rows)
        before=[(r[0],r[1]) for r in rows]
        db.connection.execute("DELETE FROM metadata WHERE key LIKE 'identity-rebuild:%' OR key LIKE 'identity-rebuild-cache:%'")
        db.connection.commit()
        rebuild_selected(db,selected,config)
        assert [(r[0],r[1]) for r in candidates(db,second,config)]==before


def test_confident_opposite_sides_and_invalid_geometry_do_not_use_fallback():
    g=[16,16,128,128,49,60,111,60,80+62*.3,84,56,108,104,108,.99]
    assert not query_pose_matches(g,'left',relaxed=True)
    assert not query_pose_matches('invalid','left',relaxed=True)
    assert not query_pose_matches(g,'other')


def test_strong_competing_anchor_still_vetoes_pose_fallback(tmp_path):
    import numpy as np
    from stash_ai.recognition.clustering import Group
    from stash_ai.recognition.global_views import IdentityView
    from stash_ai.recognition.historical_references import History, rank
    config=config_for(tmp_path)
    g=[16,16,128,128,49,60,111,60,80+.16*62,84,56,108,104,108,.99]
    row=dict(id='q',geometry=g,dimensions=4,embedding=np.asarray(C,dtype='<f4').tobytes())
    view=IdentityView(Group('owner',(X,),True),'other','x',('x','y','z'),3,(X,))
    owner=Group('owner',(A,X),True)
    bank=History((owner,),(view,),{},'test')
    assert rank([row],bank,config) is None
    assert rank([row],bank,config,relaxed_pose=True)[0]=='owner'
    # A raw rival cannot disappear just because its whole core is incoherent
    # with the query or has no supported appearance of its own.
    rival=Group('rival',(C,np.array([0.,0.,1.,0.])),True)
    bank.groups+=(rival,)
    assert rank([row],bank,config,relaxed_pose=True) is None


def test_external_root_is_inserted_and_recovered_queries_never_train(tmp_path):
    from stash_ai.recognition.historical_references import capture
    config=config_for(tmp_path)
    with FaceDatabase(config.database) as db:
        first,_=scan(db,config,'1',[A]*3+[X]*3,count=6)
        rebuild_selected(db,[dict(scene='1',scan=first)],config)
        second,_=scan(db,config,'2',[C]*2,count=2)
        for row in db.connection.execute('SELECT id,geometry FROM observations WHERE scan=?',(second,)).fetchall():
            g=json.loads(row['geometry']);g[8]=80+.16*62
            db.connection.execute('UPDATE observations SET geometry=? WHERE id=?',(json.dumps(g),row['id']))
        db.connection.commit()
        rebuild_selected(db,[dict(scene='2',scan=second)],config)
        rows=candidates(db,second,config)
        assert all(r[0]=='accepted' and r[2]['reason']=='pose_uncertain_identity' for r in rows)
        ids={r[0] for r in db.connection.execute('SELECT id FROM observations WHERE scan=?',(second,))}
        scope,namespace=db.connection.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
        history=capture(db.connection,[],config,scope,namespace,'test')
        assert all(not ids.intersection(v.support) for v in history.views)
        assert all(not ids.intersection(g.sample_ids) for g in history.groups)


@pytest.mark.parametrize('offset,side,opposite', [(-.11,'left','right'),(.11,'right','left')])
def test_neutral_boundary_preserves_yaw_direction(offset,side,opposite):
    g = [16,16,128,128,49,60,111,60,80+62*offset,84,56,108,104,108,.99]
    assert pose_matches(g, 'neutral') and pose_matches(g, side)
    assert not pose_matches(g, opposite)


@pytest.mark.parametrize('options, accepted', [
    ({}, True), ({'view_attach_min_support': 3}, False), ({'view_match_threshold': .94}, False),
])
def test_recovery_measurements_follow_the_terminal_replay(tmp_path, options, accepted):
    from stash_ai.recognition.assignment_explanation import face
    from stash_ai.recognition.clustering import matching_policy
    from stash_ai.recognition.identity_report import _assignment, _decisions
    from stash_ai.recognition.merge_solver_diagnostics import diagnostic_record, latest_decisions
    from stash_ai.recognition.merge_solver_tighten import route_parameters

    config = config_for(tmp_path, **options)
    with FaceDatabase(config.database) as state:
        db = state.connection
        first, _ = scan(state, config, '1', [A]*3 + [X]*3, count=6)
        second, _ = scan(state, config, '2', [C]*2, count=2)
        queries = set()
        for oid, raw in db.execute('SELECT id,geometry FROM observations WHERE scan=?', (second,)).fetchall():
            geometry = json.loads(raw)
            geometry[8] = 80 + .16*62
            db.execute('UPDATE observations SET geometry=? WHERE id=?', (json.dumps(geometry), oid))
            queries.add(oid)
        db.commit()
        rebuild_selected(state, [dict(scene='1', scan=first), dict(scene='2', scan=second)], config)
        feedback = latest_decisions(db, queries)
        assert len(feedback) == 2
        assert {r['status'] for r in feedback} == {'accepted' if accepted else 'withheld'}
        active = route_parameters(feedback)
        if not accepted:
            assert not active
            if 'view_attach_min_support' in options:
                for row in feedback:
                    assert row['reason'] == 'pose_uncertain_insufficient_support'
                    assert row['measurements']['minimum_query_support'] == 3
                    assert len(row['witnesses']) == 3
                diagnostics = diagnostic_record(config, feedback, {}, {}, [])
                assert diagnostics['active_parameters'] == {'clustering.view_attach_min_support': 2}
            return

        assert active['clustering.view_attach_min_support'] == active['clustering.view_match_threshold'] == 2
        assert 'clustering.cohesion_threshold' not in active and 'recognition.min_merge_support' not in active
        owner = feedback[0]['owner']
        decisions = _decisions(db, {'id': owner}, {owner}, matching_policy(config))
        for row in feedback:
            samples = decisions[row['observation']]
            step, = face(samples, _assignment(samples), {}, owner)['decisions']
            assert step['reason'] == row['reason'] == 'pose_uncertain_identity'
            metrics = row['measurements']
            for field, expected in (('score', .913973093), ('threshold', .824),
                                    ('cohesion_threshold', .8), ('required_margin', .12)):
                assert metrics[field] == step['metrics'][field] == pytest.approx(expected)
            assert len(row['witnesses']) == 3
            assert set(row['witnesses']) == {r['observation'] for r in step['references']}


def test_old_recovery_keeps_base_gates_and_competitors_separate():
    from stash_ai.recognition.assignment_explanation import terminal_face_evidence
    proof = dict(mode='strict', mean_score=.87, ranking_score=.95, threshold=.9,
                 cohesion_threshold=.8, rival_score=.71)
    payload = dict(reason='final_recovery_identity', final_recovery=proof, scores=[1., .99])
    _, _, metrics = terminal_face_evidence(payload)
    assert (metrics['score'], metrics['runner'], metrics['base_view_threshold']) == (.87, .71, .9)
    assert 'threshold' not in metrics and 'cohesion_threshold' not in metrics
    proof.update(match_gate_range=[.79, .83], cohesion_gate_range=[.74, .74])
    _, _, metrics = terminal_face_evidence(payload)
    assert metrics['threshold'] == '0.79 to 0.83 across this cohort'
    assert metrics['cohesion_threshold'] == .74


def test_seed_and_unrelated_probe_do_not_supply_match_scores():
    from stash_ai.recognition.assignment_explanation import terminal_face_evidence
    seed = dict(reason='candidate_group', face_comparison={'stage': 'seed', 'required_support': 3},
                scores=[.6, .59], hybrid_query={'score': 1.})
    assert terminal_face_evidence(seed)[2] == {'required_support': 3}


@pytest.mark.parametrize('mode, appearance, expected', [
    ('strict', False, {'recognition.match_threshold', 'clustering.cohesion_threshold', 'recognition.ambiguity_margin'}),
    ('view', True, {'recognition.match_threshold', 'clustering.cohesion_threshold', 'clustering.view_ambiguity_margin'}),
    ('view', False, {'recognition.match_threshold', 'clustering.view_match_threshold',
                     'clustering.view_cohesion_threshold', 'clustering.view_ambiguity_margin'}),
])
def test_recovery_credits_only_parameters_setting_the_cutoff(tmp_path, mode, appearance, expected):
    from stash_ai.recognition.pose_recovery import _comparison_parameters
    threshold = config_for(tmp_path).data['recognition']['match_threshold']
    config = config_for(tmp_path, view_match_threshold=threshold, view_ambiguity_margin=.2)
    proof = dict(mode=mode, strict_appearance=appearance, threshold=threshold, ambiguity_margin=.2)
    assert set(_comparison_parameters(proof, config)) == expected
