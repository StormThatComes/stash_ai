import json

import pytest

from stash_ai.recognition.cli import parser
from stash_ai.recognition.complete_cast import assess, freeze
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.merge_goals import execute, resolve
from tests.test_recognition_merge_report import seeded


def arguments(*options):
    return parser().parse_args(['report-merge', '--performer-set', '900', *options])


def test_intervals_are_inclusive_canonical_and_require_complete_scans(tmp_path):
    cfg, _ = seeded(tmp_path)
    ranges = arguments('--complete-cast-scenes', '002, 1-2', '--complete-cast-scenes', '1').complete_cast_scenes
    with _open_readonly(cfg.database) as db:
        caps = freeze(db, cfg, 'scope', ranges)
        assert [(row['scene'],row['maximum']) for row in caps] == [('1',1),('2',1)]
        with pytest.raises(ValueError, match='scene 3'):
            freeze(db, cfg, 'scope', [(1, 10**30)])
    with FaceDatabase(cfg.database) as state:
        state.connection.execute("UPDATE scans SET status='partial' WHERE scene='2'")
        state.connection.commit()
    with _open_readonly(cfg.database) as db, pytest.raises(ValueError, match='scene 2'):
        freeze(db, cfg, 'scope', [(1, 2)])


@pytest.mark.parametrize('bad', ['0', '32,', '5-3', '1,,3', '-5'])
def test_bad_intervals_fail_at_parse_time(bad):
    with pytest.raises(SystemExit):
        arguments('--complete-cast-scenes=' + bad)


def test_checks_are_per_scene_and_per_owner():
    scenes = dict(face='32', body='32', other='32', indirect='51', free='51', outside='65')
    retained = dict(face='A', body='A', other='B', indirect='C', free=None, outside=None)
    limits = [dict(scene='32', maximum=2), dict(scene='51', maximum=1), dict(scene='55', maximum=0)]
    def check(predictions):
        status = dict(admissible=True, fully_solved=True)
        assess(limits, status, scenes, retained, predictions)
        return status
    joined = dict(retained, face='X', body='X', other='X', outside='Y')
    assert check(joined)['fully_solved']
    lost = check(dict(joined, other=None))
    assert not lost['admissible'] and lost['complete_cast'][0]['unrepresented'] == 1
    extra = check(dict(joined, free='Y'))
    assert not extra['fully_solved']
    assert [r['actual'] for r in extra['complete_cast']] == [1, 2, 0]


@pytest.mark.parametrize('mode', ['diff', 'full'])
def test_ineligible_baseline_never_written_or_restored_as_winner(tmp_path, mode):
    cfg, _ = seeded(tmp_path)
    with FaceDatabase(cfg.database) as state:
        state.connection.execute("DELETE FROM members WHERE observation IN (SELECT o.id FROM observations o "
                                 "JOIN scans s ON s.id=o.scan WHERE s.scene='2')")
        state.connection.commit()
    checkpoint, winner = tmp_path/'resume.json', tmp_path/'winner.yml'
    for i, resume in enumerate([[], ['--resume']]):
        report = tmp_path / f'report-{i}.json'
        args = arguments('--complete-cast-scenes', '2', '--solve', '--max-trials', '1',
                         '--progress-style', 'off', '--checkpoint', str(checkpoint),
                         '--yaml-output', str(winner), '--yaml-mode', mode, '--output', str(report), *resume)
        assert execute(args, cfg) == 2
        data = json.loads(report.read_bytes())
        assert data['complete_cast_scenes'][0]['maximum'] == 0
        assert data['status'] == 'complete_cast_blocked'
        assert data['selected_trial'] is data['best_result'] is data['recommendation'] is None
        assert data['complete_cast_violations'][0]['actual'] == 1
        assert data['simulation']['trials']['baseline']['goal_result']['cast_satisfied'] is False
        assert not winner.exists() and not data['yaml_exported']
    args.complete_cast_scenes = [(1, 2)]
    args.output = tmp_path / 'changed.json'
    with pytest.raises(ValueError, match='incompatible'):
        execute(args, cfg)


@pytest.mark.parametrize('trial_workers', [1, 2])
def test_search_can_recover_from_a_blocked_baseline(tmp_path, trial_workers):
    from tests.test_recognition_merge_solver_exploration import auxiliary_goals
    from stash_ai.recognition.merge_solver import solve
    from stash_ai.recognition.merge_solver_checkpoint import winner_file

    cfg, _ = auxiliary_goals(tmp_path)
    winner = tmp_path/'winner.yml'
    with _open_readonly(cfg.database) as db:
        goals = resolve(db, cfg, [['900','901']], complete_cast_scenes=[(2, 2)])
        result = solve(cfg, goals, db, maximum=2, feasibility_trials=0, targeted_trials=0,
                       execution=dict(cpus=4, trials=trial_workers),
                       winner_writer=winner_file(winner))
    assert not result['simulation']['trials']['baseline']['goal_result']['cast_satisfied']
    assert result['best_result']['fully_solved'] and result['selected_trial'] == 'trial-1'
    assert winner.exists()


def test_freeze_body_only_unpublished_and_provisional_members(tmp_path):
    from tests.test_recognition_body_integration import seeded as body_fixture
    cfg, _, observations, people = body_fixture(tmp_path, vectors=[[1, 0]])
    with FaceDatabase(cfg.database) as state:
        db = state.connection
        db.execute('UPDATE people SET performer=NULL WHERE id=?', (people[0],))
        db.commit()
        assert freeze(db, cfg, 'scope', [(1, 1)])[0]['maximum'] == 1
        db.executemany("UPDATE body_members SET status='provisional' WHERE observation=?",
                       ((oid,) for oid in observations[0]))
        assert freeze(db, cfg, 'scope', [(1, 1)])[0]['maximum'] == 0
