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
        namespace, = db.execute('SELECT namespace FROM people LIMIT 1').fetchone()
        db.executemany('INSERT INTO people VALUES (?,?,?,?,?,?)', [
            (key, 'scope', namespace, 10, performer, key)
            for key, performer in [('left', '1000'), ('right', '1001'), ('unpublished', None)]])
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

    assert goals['split_existing_performers'].get('left') == '1000'
    assert not {people[0], people[1], 'unpublished'}.intersection(goals['split_existing_performers'])
    observations = dict.fromkeys(faces + bodies[0], 'scene')
    retained = dict.fromkeys(observations, people[0])
    joined = dict.fromkeys(observations, 'left')
    split = joined | {faces[0]: 'right', bodies[0][0]: 'right'}
    winner = assess(goals, observations, retained, split)
    assert winner['fully_solved'] and not unmet_conditions(winner)
    assert assess(goals, observations, retained, split | {bodies[0][0]: None})['fully_solved']
    for wrong in (joined, joined | {faces[0]: None}, split | {bodies[0][0]: 'left'},
                  split | {faces[2]: 'unpublished', bodies[0][2]: 'unpublished'}):
        result = assess(goals, observations, retained, wrong)
        assert not result['fully_solved'] and not result['admissible']
        assert objective(winner) > objective(result)
        assert unmet_conditions(result)[0]['reason'] == 'performer_split_unmet'


@pytest.mark.parametrize('policy', ['identity', 'strict'])
def test_withheld_examples_have_the_same_weight_as_other_samples(policy):
    from stash_ai.recognition.merge_solver_outside import ReplayBaseline
    from stash_ai.recognition.merge_solver_ranking import TrialScore

    ids = [f'obs-{i}' for i in range(59)]
    a, b, other = ids[:3]
    goal = dict(performer_id='47983', identity_id='old', samples=[[oid] for oid in ids], examples=[a, b])
    existing = {'A': '100', 'B': '101', 'B2': '101', 'C': '102'}
    goals = dict(groups=[], goal_policy=dict(name=policy), performer_splits=[goal], split_existing_performers=existing)
    retained = dict.fromkeys(ids, 'old') | {'outside': 'A'}
    replay = ReplayBaseline(set(ids), {'new_outsider_observations': 0})
    baseline = assess(goals, retained, retained, retained)
    replay.evaluate(baseline, retained, baseline)
    assert baseline['performer_splits'][0]['remaining_source_observations'] == 59

    def evaluate(predicted):
        result = assess(goals, retained, retained, predicted)
        outside = replay.evaluate(result, predicted, baseline)
        score = TrialScore.measure(result, outside, {}, ())
        return result, score.winner_key(0)

    assigned = dict.fromkeys(ids, 'A') | {b: 'B', 'outside': 'A', other: 'C'}
    complete, best = evaluate(assigned)
    assert complete['fully_solved'] and complete['assignment_coverage']['goal_fragments'] == 0
    named, named_key = evaluate(assigned | {b: None})
    unnamed, unnamed_key = evaluate(assigned | {other: None})
    all_held, all_held_key = evaluate(dict.fromkeys(ids) | {'outside': 'A'})
    assert named['fully_solved'] and unnamed['fully_solved'] and all_held['fully_solved']
    assert best > named_key == unnamed_key > all_held_key
    for changes in ({a: 'B2'}, {other: 'new'}, {other: 'old'}, {'outside': 'old'}):
        invalid, _ = evaluate(assigned | changes)
        assert not invalid['fully_solved'] and not invalid['admissible']
    missing = assess(goals, {oid: 'scene' for oid in ids if oid != other}, retained, assigned)
    assert not missing['fully_solved'] and missing['performer_splits'][0]['missing_samples'] == 1


def test_single_remaining_sample_can_be_withheld(tmp_path):
    from stash_ai.recognition.performer_splits import proposal_pairs

    cfg, people = seeded(tmp_path, count=1)
    with FaceDatabase(cfg.database) as state:
        goals = resolve(state.connection, cfg, [], split_performers=[('900', [])])
    sample, = goals['performer_splits'][0]['samples']
    assert not list(proposal_pairs(goals))
    assert assess(goals, {sample[0]: 'scene'}, {sample[0]: people[0]}, {sample[0]: None})['fully_solved']


@pytest.mark.parametrize('labelled', [False, True])
def test_cli_search_dissolves_mixed_performer_into_existing_owners(tmp_path, labelled):
    # The mixed performer owns one sample from each of two established people.
    # A loose baseline joins both appearances. A measured tighter gate separates them.
    vectors = [[1., 0, 0, 0], [.95, math.sqrt(1-.95**2), 0, 0]]
    cfg, people = seeded(tmp_path, vectors=vectors)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        db.execute("INSERT INTO people SELECT 'mixed',scope,namespace,10,'902','mixed' FROM people LIMIT 1")
        examples = [db.execute('SELECT observation FROM members WHERE person=? LIMIT 1', (p,)).fetchone()[0]
                    for p in people]
        db.executemany("UPDATE members SET person='mixed' WHERE observation=?", [(oid,) for oid in examples])
        db.commit()
    source = cfg.database.read_bytes()
    output = tmp_path / 'result.json'
    target = '902:' + ','.join(examples) if labelled else '902'
    yaml_output = tmp_path / 'winner.yml'
    execution = ['--solver-cpus', '4', '--solver-trials', '2'] if labelled else []
    assert main(['report-merge','--split-performer',target,'--solve','--max-trials','8', *execution,
                 '--yaml-output',str(yaml_output),
                 '--face-config',str(cfg.source_path),'--faces-db',str(cfg.database),
                 '--progress-style','off','--output',str(output)]) == 0
    report = json.loads(output.read_text())
    assert cfg.database.read_bytes() == source
    assert 'Split performer 902: satisfied' in yaml_output.read_text()
    assert report['performer_splits'][0]['sample_count'] == 2
    assert 'split_existing_performers' not in report
    trials = report['simulation']['trials']
    split, = trials[report['selected_trial']]['goal_result']['performer_splits']
    assert split['satisfied'] and split['remaining_source_observations'] == split['unresolved_samples'] == 0
    assert set(split['resulting_identities']) <= set(people)
    if labelled:
        assert not trials['baseline']['goal_result']['fully_solved']
        assert set(split['destination_performers'].values()) == {'900', '901'}
        assert any(trial.get('search_strategy') == 'split_performer_boundary' for trial in trials.values())


def test_split_goals_coexist_with_merges_and_count_collateral(tmp_path):
    from stash_ai.recognition.merge_solver_outside import ReplayBaseline

    cfg, people = seeded(tmp_path, vectors=[[1.,0,0,0]] * 6)
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        ids = [[r[0] for r in db.execute('SELECT observation FROM members WHERE person=?', (p,))]
               for p in people]
        goals = resolve(db, cfg, [['900','901']], split_performers=[('902', []), ('903', [])])
    baseline = {oid: owner for group, owner in zip(ids, people) for oid in group}
    initial = assess(goals, baseline, baseline, baseline)
    limits = ReplayBaseline(GoalIndex(goals).observation_ids, {'new_outsider_observations': 0})
    limits.evaluate(initial, baseline, initial)
    good = baseline | dict.fromkeys(ids[1], people[0]) | dict.fromkeys(ids[2] + ids[3], people[4])
    status = assess(goals, baseline, baseline, good)
    impact = limits.evaluate(status, good, initial)
    assert status['fully_solved'] and impact['new_outsider_observations'] == 0
    # New attachments from an unrelated performer still count against the outside limit.
    moved = good | {ids[5][0]: people[4]}
    status = assess(goals, baseline, baseline, moved)
    assert limits.evaluate(status, moved, initial)['new_outsider_observations'] == 1
    assert not status['admissible']
    # Restoring a recipient's original observation after a bad baseline is allowed.
    original = baseline | {ids[5][0]: people[4]}
    status = assess(goals, original, original, moved)
    assert limits.evaluate(status, moved, initial, retained=original)['new_outsider_observations'] == 0
    assert status['fully_solved']
    # A different dissolution target is ineligible as a recipient even if it originally existed.
    swapped = assess(goals, baseline, baseline, good | {ids[2][0]: people[3]})
    assert all(not row['satisfied'] for row in swapped['performer_splits'])
    contaminated = good | {ids[4][0]: people[0]}
    status = assess(goals, baseline, baseline, contaminated)
    impact = limits.evaluate(status, contaminated, initial)
    assert not status['admissible'] and impact['new_outsider_observations'] == 1
    failed_merge = good | dict.fromkeys(ids[1], people[1])
    status = assess(goals, baseline, baseline, failed_merge)
    assert {r['reason'] for r in unmet_conditions(status)} == {'incomplete_identity_set'}
