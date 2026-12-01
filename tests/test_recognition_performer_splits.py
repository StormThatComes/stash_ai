import json
import math

import pytest

from stash_ai.recognition.cli import main, parser
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.merge_goals import assess, objective, resolve, unmet_conditions
from stash_ai.recognition.merge_goal_index import GoalIndex
from tests.test_recognition_merge_report import seeded
from tests.test_recognition_observation_exclusions import linked_fixture


@pytest.mark.parametrize('value', ['0', 'abc', '900:', '900:a', '900:a,a', '900:a,b:', '900:a, b'])
def test_malformed_split_selector(value):
    with pytest.raises(SystemExit):
        parser().parse_args(['report-merge', '--split-performer', value])


def test_frozen_face_body_samples_and_aliases(tmp_path):
    cfg, faces, bodies, people = linked_fixture(tmp_path)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        db.execute('INSERT INTO identity_merges VALUES (?,?,?,?,?)', (people[1], people[0], 123., '{}', 'confirmed'))
        goals = resolve(db, cfg, [], split_performers=[('901', [faces[0], bodies[0][1]]), ('900', [])])
        goal, = goals['performer_splits']
        assert sorted(map(sorted,goal['samples'])) == sorted(sorted(pair) for pair in zip(faces, bodies[0]))
        assert set(faces + bodies[0]) <= GoalIndex(goals).outcome_ids
        with pytest.raises(ValueError, match='both merging and splitting'):
            resolve(db, cfg, [['900']], split_performers=[('901', [])])
        with pytest.raises(ValueError, match='different physical samples'):
            resolve(db, cfg, [], split_performers=[('900', [faces[0], bodies[0][0]])])
        with pytest.raises(ValueError, match='not a current member'):
            resolve(db, cfg, [], split_performers=[('900', [faces[0], bodies[1][0]])])

    observations = dict.fromkeys(faces + bodies[0], 'scene')
    joined = dict.fromkeys(observations, 'owner')
    split = joined | {faces[0]: 'other', bodies[0][0]: 'other'}
    winner = assess(goals, observations, joined, split)
    assert winner['fully_solved'] and not unmet_conditions(winner)
    for wrong in (joined, split | {bodies[0][0]: None}, split | {bodies[0][0]: 'owner'},
                  joined | {faces[2]: 'other', bodies[0][2]: 'other'}):
        result = assess(goals, observations, joined, wrong)
        assert not result['fully_solved'] and not result['admissible']
        assert objective(winner) > objective(result)
        assert unmet_conditions(result)[0]['reason'] == 'performer_split_unmet'


@pytest.mark.parametrize('labelled', [False, True])
def test_cli_search_repairs_mixed_performer_and_exports_evidence(tmp_path, labelled):
    # Both appearances have three identical views. Baseline joins the two
    # appearances at .9; the measured separation boundary lies above .95.
    cfg, people = seeded(tmp_path, vectors=[[1.,0,0,0],[.95,math.sqrt(1-.95**2),0,0]])
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        examples = [db.execute('SELECT observation FROM members WHERE person=? LIMIT 1', (p,)).fetchone()[0]
                    for p in people]
        db.execute('UPDATE members SET person=? WHERE person=?', (people[0],people[1]))
        db.commit()
    source = cfg.database.read_bytes()
    output = tmp_path / 'result.json'
    target = '900:' + ','.join(examples) if labelled else '900'
    yaml_output = tmp_path / 'winner.yml'
    execution = ['--solver-cpus', '4', '--solver-trials', '2'] if labelled else []
    assert main(['report-merge','--split-performer',target,'--solve','--max-trials','8', *execution,
                 '--yaml-output',str(yaml_output),
                 '--face-config',str(cfg.source_path),'--faces-db',str(cfg.database),
                 '--progress-style','off','--output',str(output)]) == 0
    report = json.loads(output.read_text())
    assert cfg.database.read_bytes() == source
    assert 'Split performer 900: satisfied, 2 owners' in yaml_output.read_text()
    assert report['performer_splits'][0]['sample_count'] == 6
    trials = report['simulation']['trials']
    assert not trials['baseline']['goal_result']['fully_solved']
    best = trials[report['selected_trial']]
    assert best['goal_result']['fully_solved']
    split, = best['goal_result']['performer_splits']
    assert (split['owners'],split['unresolved_samples']) == (2,0)
    assert any(trial.get('search_strategy') == 'split_performer_boundary' for trial in trials.values())


def test_split_goals_coexist_with_merges_and_count_collateral(tmp_path):
    from stash_ai.recognition.merge_solver_outside import ReplayBaseline

    cfg, people = seeded(tmp_path, vectors=[[1.,0,0,0]] * 5)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        ids = [[r[0] for r in db.execute('SELECT observation FROM members WHERE person=?', (p,))]
               for p in people]
        goals = resolve(db, cfg, [['900','901']], split_performers=[('902', []), ('903', [])])
    baseline = {oid: owner for group, owner in zip(ids, ['A','A','B','C','D']) for oid in group}
    initial = assess(goals, baseline, baseline, baseline)
    assert len(unmet_conditions(initial)) == 2
    limits = ReplayBaseline(GoalIndex(goals).observation_ids, {'new_outsider_observations': 0})
    limits.evaluate(initial, baseline, initial)
    good = baseline | {ids[2][0]: 'B2', ids[3][0]: 'C2'}
    status = assess(goals, baseline, baseline, good)
    limits.evaluate(status, good, initial)
    assert status['fully_solved'] and status['assignment_coverage']['goal_fragments'] == 0
    extra = good | {ids[3][1]: 'C3'}
    status = assess(goals, baseline, baseline, extra)
    limits.evaluate(status, extra, initial)
    assert status['assignment_coverage']['goal_fragments'] == 1
    contaminated = good | {ids[2][0]: 'D'}
    status = assess(goals, baseline, baseline, contaminated)
    impact = limits.evaluate(status, contaminated, initial)
    assert not status['fully_solved'] and impact['new_outsider_observations'] == len(ids[4])
    assert status['performer_splits'][0]['outsider_observations'] == len(ids[4])
    failed_merge = good | dict.fromkeys(ids[1], 'A2')
    assert not assess(goals, baseline, baseline, failed_merge)['fully_solved']
