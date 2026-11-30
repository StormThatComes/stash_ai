import json
import sqlite3
from contextlib import closing

import pytest

from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.solver_validation import validate_winner
from tests.test_recognition_offline_evaluation import fixture


def test_holdout_replays_one_winner_and_removes_only_private_cues(tmp_path):
    cfg, labels = fixture(tmp_path)
    with closing(_open_readonly(cfg.database)) as db:
        scope, namespace = db.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
    manifest = tmp_path/'holdout.json'
    manifest.write_text(json.dumps(dict(database=str(cfg.database), scenes=['1','2'],
        observations={oid:{'truth':label,'slices':['back','entangled']} for oid,label in labels.items()},
        series=[['1',0,0]])))
    goal = dict(scope=scope,namespace=namespace,selected_trial='trial1',best_result={'changes':[]})
    with closing(sqlite3.connect(':memory:')) as training:
        training.execute('CREATE TABLE scans(scope,namespace,scene)')
        events = []
        result = validate_winner(cfg,training,goal,manifest,progress=events.append)
        assert [e.split(' · ')[0] for e in events] == ['Holdout baseline', 'Holdout winner',
            'Holdout incremental face_first','Holdout incremental rear_first','Holdout omission 1/1']
        assert result['incremental']['face_first']['order'] == list(reversed(result['incremental']['rear_first']['order']))
        assert {row['mode'] for row in result['omissions']}=={'empty','rejected'}
        from stash_ai.recognition.solver_explanation import holdout_summary
        text = holdout_summary(result)
        assert 'back (9)' in text and 'entangled (9)' in text and '1:0-0 lost=' in text
        assert result['metrics']['winner/joint']['back']['observations']==9
        assert result['omissions'][0]['scored']==8
        assert result['omissions'][0]['excluded_labels']==1
        with closing(_open_readonly(cfg.database)) as source:
            assert not source.execute("SELECT 1 FROM observations WHERE rejected='validation_omission'").fetchone()
        training.execute('INSERT INTO scans VALUES (?,?,?)',(scope,namespace,'2'))
        with pytest.raises(ValueError,match='training snapshot'):
            validate_winner(cfg,training,goal,manifest)


def test_back_slice_counts_joins_to_frontal_partner():
    from stash_ai.recognition.solver_validation import _metrics
    labels = {'back':'A','face':'A','partner':'B'}
    tagged = {k:{'slices':['back'] if k=='back' else []} for k in labels}
    scores = _metrics(labels, tagged, dict.fromkeys(labels,('1',0)),
                      {k:{'accepted_identity':'mixed'} for k in labels})
    assert scores['back']['pairs_touching_slice'] == dict(true_pairs=1,joined_pairs=2,
        false_merge_pairs=1,recall=1.,precision=.5)


def test_same_database_holdout_excludes_raw_inputs_before_solver_replay(tmp_path):
    from stash_ai.recognition.replay_simulation import prepared_history
    from stash_ai.recognition.database import FaceDatabase
    from types import SimpleNamespace
    cfg, labels = fixture(tmp_path)
    with closing(_open_readonly(cfg.database)) as source:
        scope,namespace = source.execute('SELECT scope,namespace FROM scans LIMIT 1').fetchone()
        installation = FaceDatabase.installation.fget(SimpleNamespace(connection=source))
        held = {r[0] for r in source.execute("SELECT o.id FROM observations o JOIN scans s ON s.id=o.scan WHERE s.scene='2'")}
        plan = tmp_path/'holdout.json'
        plan.write_text(json.dumps(dict(scenes=['2'],observations={
            oid:{'truth':labels[oid],'slices':['back']} for oid in held})))
        with prepared_history(source,cfg,scope,namespace,installation,excluded_scenes=['2']) as training:
            assert {r[0] for r in training.execute('SELECT scene FROM scans')} == {'1'}
            assert not held & {r[0] for r in training.execute('SELECT id FROM observations')}
            result = validate_winner(cfg,training,dict(scope=scope,namespace=namespace,
                                     best_result={'changes':[]}),plan)
            assert result['metrics']['winner/joint']['back']['observations']==len(held)


def test_provisional_partner_relations_cannot_score_as_production_membership():
    from stash_ai.recognition.solver_validation import _metrics, _partition_delta
    labels = {'face':'A', 'back':'A', 'back_projection':'A', 'partner':'B'}
    samples = {k:{'slices':['entangled']} for k in labels}
    places = {k:('1', 0 if k=='face' else 1) for k in labels}
    triples = [('face', k, 'partner') for k in ('back','back_projection')]
    decisions = {k:dict(accepted_identity=None, identity='x', status='provisional') for k in labels}
    values = _metrics(labels, samples, places, decisions, partner_sets=triples)
    assert values['all']['coverage'] == 0
    assert values['provisional_only']['assigned'] == 4
    joined = {k:dict(accepted_identity='x', identity='x', status='accepted') for k in labels}
    scores = _metrics(labels, samples, places, joined, partner_sets=triples)['partners']
    assert (scores['target_pairs'], scores['recovered'], scores['partner_pairs'], scores['false_joins']) == (1,1,2,2)
    assert _partition_delta(decisions, joined, labels) == dict(lost_pairs=0, joined_pairs=6)


def test_single_physical_target_cannot_recover_itself():
    from stash_ai.recognition.solver_validation import partner_metrics
    ids = ['face', 'body', 'partner']
    labels = dict(zip(ids,['A','A','B']))
    decisions = {k:{'accepted_identity':v} for k,v in labels.items()}
    result = partner_metrics([ids],labels,dict.fromkeys(ids,('scene',3)),decisions,())
    assert result['target_pairs']==result['recovered']==0
    assert result['partner_pairs']==1


def test_turn_and_partner_recovery_give_one_vote_per_cue_and_performer():
    from stash_ai.recognition.sequence_validation import sequence_metrics
    labels,locations,samples,decisions = {},{},{},{}
    for cue in range(3):
        for truth in ('A','B'):
            oid=f'{truth}-{cue}'
            labels[oid],locations[oid]=truth,('1',cue)
            samples[oid]={'slices':['back','entangled'] if cue==1 else []}
            decisions[oid]={'accepted_identity':truth}
    def measure():
        return sequence_metrics(labels,samples,locations,decisions)
    initial=measure()
    assert initial['turns']==2 and initial['macro_turn_recovery']==1
    assert initial['crossings']==initial['both_recovered']==1
    decisions['B-1']['accepted_identity']='A'
    mixed=measure()
    assert mixed['macro_turn_recovery']==.5 and mixed['macro_crossing_recovery']==0
    assert mixed['id_switches']==2
    decisions['B-1']['accepted_identity']='X'
    assert measure()['both_recovered']==0 and measure()['foreign_id_crossings']==1
    decisions['B-1']['accepted_identity']=None
    assert measure()['both_recovered']==1 and measure()['abstained_crossings']==1
    distant = {k:(scene,cue*60) for k,(scene,cue) in locations.items()}
    sparse = sequence_metrics(labels,samples,distant,decisions)
    assert sparse['crossings']==0 and sparse['unscored_episodes']>0
    decisions['A-2']['accepted_identity']='B'
    assert measure()['both_recovered']==0


def test_track_threshold_is_independently_ranked_and_inherits_body_cohesion(tmp_path):
    from tests.test_recognition_body_global import configured
    from stash_ai.recognition.merge_report_policy import parameter,patched
    from stash_ai.recognition.merge_solver_tighten import TRACK,route_parameters,tier
    cfg = configured(tmp_path)
    local = cfg.data['sapiensid']['identities']
    assert local['track_similarity_threshold'] is None
    assert parameter(cfg.data,TRACK)==local['cohesion_threshold']
    tuned = patched(cfg,{TRACK:.4})
    assert tuned.data['sapiensid']['identities']['cohesion_threshold']==local['cohesion_threshold']
    accepted = dict(status='accepted',evidence_kind='person',reason='face_rooted_body_view')
    assert route_parameters([accepted])[TRACK]==1 and tier(TRACK)==4


def test_accepted_exclusion_keeps_measured_route_witnesses_and_margin(tmp_path):
    from tests.test_recognition_body_global import configured
    from stash_ai.recognition.merge_solver_diagnostics import diagnostic_record
    row = dict(observation='back',status='accepted',reason='face_rooted_body_view',owner='B',
               rival='A',witnesses=[('left','right','rear')],measurements={'score':.93,'runner':.87})
    [trace] = diagnostic_record(configured(tmp_path),[row],{},{},[],
        wrong={'back':dict(expected=None,constraint='exclusion')})['blocker_trace']
    assert trace['route']==row['reason'] and trace['rival']=='A' and trace['witnesses']==row['witnesses']
    assert abs(trace['margin']-.06)<1e-10


@pytest.mark.parametrize('verdict',['regressed','insufficient_coverage','no_coverage'])
def test_holdout_blocks_promotion_but_preserves_report(tmp_path,verdict):
    from stash_ai.recognition.merge_goal_output import export
    config,_ = fixture(tmp_path)
    result=dict(groups=[],namespace='test',best_result={'trial':'test'},holdout_required=True,holdout_validation={'verdict':{'status':verdict}})
    output,policy=tmp_path/'report.json',tmp_path/'winner.yml'
    export(config,result,output,policy)
    assert not policy.exists()
    assert json.loads(output.read_text())['yaml_withheld_reason']=='holdout_'+verdict


def test_holdout_requires_an_accepted_address_unless_another_measure_regresses():
    from stash_ai.recognition.solver_validation import HoldoutLabels, holdout_verdict

    labels = {'face': 'A', 'body': 'A'}
    samples = {oid: dict(truth='A', slices=[]) for oid in labels}
    population = HoldoutLabels(samples, labels, dict.fromkeys(labels, ('11', 0)), {}, labels, {}, {}, {}, [])

    def trial(face, body):
        return population.metrics(dict(face=dict(accepted_identity=face), body=dict(accepted_identity=body)))

    empty, one, split = trial(None, None), trial('x', None), trial('x', 'y')
    def status(base, winner, **kwargs):
        return holdout_verdict({'baseline/joint': base, 'winner/joint': winner}, **kwargs)['status']

    assert status(empty, empty) == 'insufficient_coverage'
    assert status(empty, one) == 'improved'
    assert status(one, empty) == 'regressed'
    assert split['physical']['assigned'] == 0 and status(split, split) == 'unchanged'
    damage = dict(baseline=dict(later_cues=0, other_scenes=[]), winner=dict(later_cues=1, other_scenes=[]))
    assert status(empty, empty, contamination=dict(episodes=[damage])) == 'regressed'


def test_holdout_penalizes_more_split_pairs_with_the_same_fragment_count():
    from stash_ai.recognition.evaluation import evaluate_identities
    from stash_ai.recognition.solver_validation import holdout_verdict

    def trial(boundary, prefix):
        physical = evaluate_identities([
            dict(observation=str(i), scene='1', truth='A', predicted=prefix + str(i < boundary))
            for i in range(10)])
        return dict(physical=physical, sequences={}, visible={}, partners={})

    def verdict(boundary):
        return holdout_verdict({'baseline/joint': trial(9, 'old'), 'winner/joint': trial(boundary, 'new')})
    assert verdict(5)['status'] == 'regressed'
    assert verdict(9)['status'] == 'unchanged'


def test_solver_rejects_winner_that_joins_separate_holdout_people(tmp_path):
    import math

    import yaml

    from stash_ai.recognition.cli import main
    from stash_ai.recognition.config import plain
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.scanning import scan_identity
    from tests.test_recognition_body_identity import scene
    from tests.test_recognition_body_integration import seeded

    # The three training scenes favor joining performers 900 and 901. The same
    # change on the two held-out scenes joins two separately labelled people.
    config, _, _, _ = seeded(tmp_path)
    config.source_path.write_text(yaml.safe_dump(plain(config.data)))
    visible = {}
    with FaceDatabase(config.database) as state:
        db = state.connection
        for scene_id, truth, vector in [('11', 'A', [1, 0]), ('12', 'B', [.88, math.sqrt(1-.88**2)])]:
            scan, _ = scene(db, config, scene_id, vectors=[vector] * 3)
            db.execute('UPDATE scans SET namespace=?, policy_sha=? WHERE id=?',
                       (namespace(config), scan_identity(config, namespace(config)), scan['scan']))
            db.execute('UPDATE body_observations SET geometry=? WHERE scan=?',
                       (json.dumps(dict(bounds=[0, 0, 100, 100], keypoints=[[50, 50]] * 17)), scan['scan']))
            visible[scene_id] = {str(cue): [dict(truth=truth, point=[50, 50], slices=['back'])] for cue in range(3)}
        db.commit()
    manifest, report, winner = (tmp_path / name for name in ('labels.json', 'report.json', 'winner.yml'))
    manifest.write_text(json.dumps(dict(scenes=list(visible), observations={}, visible_people=visible,
                                        series=[['11', 0, 0]])))
    assert main(['report-merge', '--solve', '--max-trials', '6', '--face-config', str(config.source_path),
                 '--faces-db', str(config.database), '--performer-set', '900,901', '--performer-set', '902',
                 '--solver-validation', str(manifest), '--output', str(report), '--yaml-output', str(winner),
                 '--progress-style', 'off']) == 0
    validation = json.loads(report.read_text())['holdout_validation']
    baseline, finalist = (validation['metrics'][key]['physical'] for key in ('baseline/joint', 'winner/joint'))
    assert (baseline['observations'], finalist['observations']) == (6, 6)
    assert (baseline['false_merge_pairs'], finalist['false_merge_pairs']) == (0, 9)
    assert finalist['slices']['back']['observations'] == 6
    assert all(row['metrics']['physical']['observations'] == 6 for row in validation['incremental'].values())
    assert all(row['scored'] == 5 for row in validation['omissions'])
    assert validation['verdict']['status'] == 'regressed'
    assert not winner.exists()


@pytest.mark.parametrize('inactive', ['retired_contract', 'disabled_body_identities'])
def test_holdout_refuses_explicit_body_outside_replay_contract(tmp_path, inactive):
    from stash_ai.recognition.database import FaceDatabase
    from stash_ai.recognition.solver_validation import resolve_holdout_labels
    from tests.test_recognition_body_identity import configuration, scene

    config = configuration(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        item, ids = scene(db, config)
        if inactive == 'retired_contract':
            db.execute("UPDATE body_observations SET contract='retired' WHERE id=?", (ids[0],))
        else:
            config.data['sapiensid']['identities']['enabled'] = False
        with pytest.raises(ValueError, match='Every truth label must address an observation'):
            resolve_holdout_labels(db, config, [dict(id=item['scan'], scene='1', total=3)],
                                   {ids[0]: dict(truth='A', slices=[])}, {})


def test_v5_holdout_with_only_visible_people_reports_missing_poses_without_migration(tmp_path):
    from stash_ai.recognition.database import APPLICATION_ID, SCHEMA_V5
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.scanning import scan_identity
    from tests.test_recognition_clustering import setup

    config = setup(tmp_path)
    ns = namespace(config)
    with closing(sqlite3.connect(config.database)) as db, db:
        db.executescript(SCHEMA_V5)
        db.execute(f'PRAGMA application_id={APPLICATION_ID}')
        db.execute('PRAGMA user_version=5')
        db.execute('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                   ('scan', 'scope', '1', ns, 'input', scan_identity(config, ns), '{}', '{}', 1, 1, 'complete'))
    before = config.database.read_bytes()
    manifest = tmp_path / 'labels.json'
    manifest.write_text(json.dumps(dict(scenes=['1'], observations={},
                                        visible_people={'1': {'0': [dict(truth='A', point=[20, 30])]}})))
    with closing(sqlite3.connect(':memory:')) as training:
        training.execute('CREATE TABLE scans(scope,namespace,scene)')
        result = validate_winner(config, training, dict(scope='scope', namespace=ns, best_result=dict(changes=[])),
                                 manifest)
    assert result['verdict']['status'] == 'insufficient_coverage'
    assert result['metrics']['winner/joint']['physical']['observations'] == 1
    assert result['detection']['expected_people'] == result['detection']['missing_poses'] == 1
    assert config.database.read_bytes() == before
