"""Goal-first previews are scheduling evidence. Only full replays publish results."""

import pytest

from benchmarks.benchmark_merge_solver import fixture
from stash_ai.recognition.cli import parser
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.merge_goals import assess, resolve
from stash_ai.recognition.merge_solver import solve
from stash_ai.recognition.offline_evaluation import _selection
from stash_ai.recognition.solver_goal_panel import select


def add_empty_scenes(db, total):
    for i in range(1 + db.execute('SELECT COUNT(*) FROM scans').fetchone()[0], total + 1):
        db.execute("""INSERT INTO scans SELECT ?,scope,?,namespace,input_sha,policy_sha,manifest,coverage,
                      0,0,'complete' FROM scans LIMIT 1""", (f'scan-{i}', str(i)))
    db.commit()


@pytest.mark.parametrize('parallel', [False, True])
def test_resume_preserves_deferred_order_and_only_full_trials_can_win(tmp_path, parallel):
    config, goals = fixture(tmp_path / 'fixture', 'missing_body')
    with FaceDatabase(config.database) as state:
        add_empty_scenes(state.connection, 20)
    options = dict(goal_first=True, checkpoint=tmp_path / 'journal.json', maximum=8,
                   targeted_trials=0, feasibility_trials=0)
    if parallel:
        options['execution'] = dict(cpus=2, trials=2, scheduling='async', memory_bytes=8*1024**3)

    def interrupt(name, stage, _):
        if name == 'trial-1' and stage == 'complete':
            raise KeyboardInterrupt

    with _open_readonly(config.database) as db:
        initial = solve(config, goals, db, progress=interrupt, **options)
        assert initial['interrupted']
        from dataclasses import replace
        from stash_ai.recognition.config import plain
        for key in ('initial_scenes', 'maximum_scenes', 'defer_window'):
            data = plain(config.data)
            data['execution']['solver_' + key] += 1
            with pytest.raises(ValueError, match='incompatible'):
                solve(replace(config, data=data), goals, db, resume=True, **options)
        resumed = solve(config, goals, db, resume=True, **options)
        repeated = solve(config, goals, db, resume=True, **options)
        with pytest.raises(ValueError, match='incompatible'):
            solve(config, goals, db, resume=True, **dict(options, goal_first=False))
    assert resumed['simulation']['trials'] == repeated['simulation']['trials']
    search = repeated['search']
    screen = search['goal_first']
    assert screen['deferred'] >= screen['revisited'] >= 1
    assert screen['local_replays'] == 0 and screen['restored_scores'] >= 2
    assert len(screen['scenes']) == 2 and len(repeated['simulation']['selection']) == 20
    assert search['attempted'] <= options['maximum']
    trials = repeated['simulation']['trials']
    assert repeated['selected_trial'] in trials and 'goal-first' not in trials
    assert any(t.get('goal_first_dispatch') == 'revisited' for t in trials.values())


def test_split_panel_cannot_certify_source_disappearance(tmp_path):
    from tests.test_recognition_merge_report import seeded

    config, people = seeded(tmp_path, vectors=[[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]])
    with FaceDatabase(config.database) as state:
        db = state.connection
        add_empty_scenes(db, 20)
        addresses = [[oid for oid, in db.execute('SELECT observation FROM members WHERE person=?', (p,))]
                     for p in people]
        examples = [rows[0] for rows in addresses[:2]]
        db.executemany('UPDATE members SET person=? WHERE observation=?',
                       [(people[2], oid) for oid in examples + addresses[3]])
        db.commit()
        goals = resolve(db, config, [], split_performers=[('902', examples)])
        _, scans = _selection(db, config, None, goals['scope'])
        retained = dict(db.execute('SELECT observation,person FROM members'))
        baseline = assess(goals, retained, retained, retained)
        panel = select(db, config, goals, scans, [], baseline, maximum=3)
    assert len(panel.scans) == 3 and set(examples) <= panel.observations
    # Both examples reached distinct eligible performers. Only the full evaluation
    # sees the source survive in an omitted scene.
    predicted = {oid: None for oid in retained}
    predicted.update(zip(examples, people[:2]))
    off_panel = next(oid for oid in retained if oid not in panel.observations and retained[oid] == people[2])
    predicted[off_panel] = people[2]
    local = {oid: predicted[oid] for oid in panel.observations}
    assert panel.scores(local) > panel.scores({oid: retained[oid] for oid in panel.observations})
    assert not assess(goals, retained, retained, predicted)['fully_solved']


def test_large_panel_uses_full_replay_and_flag_requires_solve(tmp_path):
    with pytest.raises(SystemExit):
        parser().parse_args(['report-merge', '--solver-goal-first', '--performer-set', '900,901'])
    config, goals = fixture(tmp_path, 'face')
    with _open_readonly(config.database) as db:
        result = solve(config, goals, db, maximum=4, goal_first=True)
    screen = result['search']['goal_first']
    assert screen['bypass'] == 'insufficient_or_large_panel'
    assert screen['local_replays'] == screen['deferred'] == 0


def test_cli_confirms_named_split_on_full_training_selection(tmp_path):
    import json
    from math import sqrt
    from stash_ai.recognition.cli import main
    from tests.test_recognition_merge_report import seeded

    config, owners = seeded(tmp_path, vectors=[[1,0,0,0], [.95,sqrt(1-.95**2),0,0]])
    with FaceDatabase(config.database) as state:
        db = state.connection
        add_empty_scenes(db, 20)
        db.execute("INSERT INTO people SELECT 'mixed',scope,namespace,10,'902','mixed' FROM people LIMIT 1")
        examples = [db.execute('SELECT observation FROM members WHERE person=? LIMIT 1', (p,)).fetchone()[0]
                    for p in owners]
        db.executemany("UPDATE members SET person='mixed' WHERE observation=?", [(oid,) for oid in examples])
        db.commit()
    before = config.database.read_bytes()
    output, yaml = tmp_path / 'report.json', tmp_path / 'winner.yml'
    assert main(['report-merge', '--solve', '--solver-goal-first', '--split-performer', '902:' + ','.join(examples),
                 '--face-config', str(config.source_path), '--faces-db', str(config.database),
                 '--output', str(output), '--yaml-output', str(yaml), '--max-trials', '8', '--progress-style', 'off']) == 0
    report = json.loads(output.read_text())
    assert len(report['simulation']['selection']) == 20
    assert report['search']['goal_first']['local_replays'] >= 2
    selected = report['simulation']['trials'][report['selected_trial']]
    split, = selected['goal_result']['performer_splits']
    assert split['satisfied'] and set(split['destination_performers'].values()) == {'900', '901'}
    assert 'Split performer 902: satisfied' in yaml.read_text()
    assert before == config.database.read_bytes()


def test_local_resource_failure_falls_back_to_full_replays(tmp_path, monkeypatch):
    from stash_ai.recognition.resource_errors import ResourceLimit
    from stash_ai.recognition.solver_goal_first import GoalFirst
    config, goals = fixture(tmp_path, 'face')
    with FaceDatabase(config.database) as state:
        add_empty_scenes(state.connection, 10)
    def limited(*_):
        raise ResourceLimit('Panel exceeds its scratch budget')
    monkeypatch.setattr(GoalFirst, '_evaluate', limited)
    with _open_readonly(config.database) as db:
        result = solve(config, goals, db, maximum=8, goal_first=True)
    assert result['search']['goal_first']['bypass'] == 'local_resource_limit'
    assert result['best_result']['fully_solved'] and result['search']['failed_trials'] == 0
