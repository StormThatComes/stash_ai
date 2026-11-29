from dataclasses import replace
from tests.test_recognition_merge_solver_exploration import auxiliary_goals
from stash_ai.recognition.config import plain, digest
from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.merge_solver import solve
from stash_ai.recognition.merge_solver_feedback import QueryFeedback
from stash_ai.recognition.hybrid_query_observer import observe_queries
from stash_ai.recognition.merge_goals import evaluate


def test_fair_budget_measures_both_sets_before_exhaustion(tmp_path):
    config,goals = auxiliary_goals(tmp_path,sets=2)
    observer = QueryFeedback(goals)
    original = observer.begin
    def limited(db,banks,settings,births):
        data = plain(settings.data);data['sapiensid']['execution']['max_candidate_pairs'] = 4
        return original(db,banks,replace(settings,data=data),births)
    observer.begin = limited
    with _open_readonly(config.database) as db, observe_queries(observer):
        evaluate(config,goals,db)
    hints = observer.finish(config)
    assert {q['set'] for q in hints['queries']} == {0,1}
    assert hints['comparisons'] <= 4 and hints['truncated']


def test_completed_feedback_has_configuration_provenance_and_active_gates(tmp_path):
    config,goals = auxiliary_goals(tmp_path)
    with _open_readonly(config.database) as db:
        report = solve(config,goals,db,maximum=3)
    baseline = report['simulation']['trials']['baseline']['solver_feedback']
    provenance = baseline['provenance']
    assert provenance['configuration_sha256'] == digest(plain(config.data))
    assert provenance['trial'] == 'baseline'
    assert 'sapiensid.matching.face_floor' in provenance['active_parameters']
    assert any(r['stage']=='hybrid_query.choice' for r in provenance['blocker_trace'])
    assert report['simulation']['trials']['trial-1']['solver_feedback']['provenance']['trial'] == 'trial-1'


def test_benchmark_uses_real_replay_and_deterministic_evidence(tmp_path):
    from benchmarks.benchmark_merge_solver import fixture,measure
    config,goals = fixture(tmp_path/'a','query')
    other,other_goals = fixture(tmp_path/'b','query')
    assert goals == other_goals
    result = measure(config,goals,3)
    assert result['first_solution'] and result['history'][0]['trial']=='baseline'
    assert result['milestones']['10']['completed']==3


def test_shared_face_context_reads_are_bounded_per_batch(tmp_path):
    import json
    from tests.test_recognition_identity_report import seed
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.decision_contexts import Packer
    from stash_ai.recognition.merge_solver_diagnostics import latest_decisions

    cfg, _, _ = seed(tmp_path, 257)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        rows = db.execute('SELECT id,payload FROM candidates ORDER BY id').fetchall()
        oids = []
        for row in rows:
            value = json.loads(row['payload'])
            value.update(same_scene_merge={'route': 'same_scene_merge'})
            db.execute('UPDATE candidates SET payload=? WHERE id=?', (json.dumps(value), row['id']))
            oids.append(value['observation'])
        expected = latest_decisions(db, oids)
        pack = Packer(db)
        for row in db.execute('SELECT id,payload FROM candidates').fetchall():
            db.execute('UPDATE candidates SET payload=? WHERE id=?', (pack(row['payload']), row['id']))

        for size, reads in ((1, 2), (100, 2), (257, 6)):
            statements = []
            db.set_trace_callback(statements.append)
            actual = latest_decisions(db, oids[:size])
            db.set_trace_callback(None)
            selected = set(oids[:size])
            assert actual == [r for r in expected if r['observation'] in selected]
            assert sum('FROM decision_contexts' in sql for sql in statements) == reads


def test_body_evidence_keeps_a_measured_negative_one_with_a_rival():
    from stash_ai.recognition.assignment_explanation import terminal_body_evidence
    metrics, refs = terminal_body_evidence(dict(score=.5, runner=-1., rival='other', view_score=.8,
        view_runner=-1., view_rival_observation='other-body', view_witnesses=['witness']))
    assert metrics['runner'] == metrics['view_runner'] == -1.
    assert {r['observation'] for r in refs} == {'witness', 'other-body'}
