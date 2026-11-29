import json
from dataclasses import replace
import pytest

from benchmarks.benchmark_merge_solver import fixture
from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.merge_solver import solve
from stash_ai.recognition.merge_report_policy import patched
from stash_ai.recognition.merge_goals import evaluate


@pytest.mark.parametrize('scheduling', ['batch', 'async'])
@pytest.mark.parametrize('sampler', ['heuristic', 'tpe'])
def test_parallel_replay_resume_and_winner_verification(tmp_path, scheduling, sampler, capfd):
    from stash_ai.recognition.work_locations import work_root
    config, goals = fixture(tmp_path/'input', 'disjoint')
    checkpoint = tmp_path/'checkpoint.json'
    execution = dict(cpus=4, trials=2, scheduling=scheduling, profile=True, memory_bytes=128*1024**3)
    original = config.database.read_bytes()
    def interrupt(name, stage, item):
        if name == 'trial-2' and stage == 'complete':
            raise KeyboardInterrupt
    with _open_readonly(config.database) as db:
        first = solve(config, goals, db, maximum=8, execution=execution, sampler=sampler,
            checkpoint=checkpoint, progress=interrupt)
        assert first['interrupted']
        assert not list(work_root(config).glob('recognition-scratch-*'))
        resumed = solve(config, goals, db, maximum=8, execution=execution, sampler=sampler,
            checkpoint=checkpoint, resume=True)
        repeated = solve(config, goals, db, maximum=8, execution=execution, sampler=sampler,
            checkpoint=checkpoint, resume=True)
        assert repeated['simulation']['trials'] == resumed['simulation']['trials']
        assert repeated['search']['restored_trials'] == len(resumed['simulation']['trials'])
        patch = {r['parameter']:r['proposed'] for r in resumed['best_result']['changes']}
        verification = evaluate(patched(config, patch), goals, db)
        assert verification['trials']['baseline']['goal_result']['fully_solved']
    assert not list(work_root(config).glob('recognition-scratch-*'))
    assert 'WinError 32' not in capfd.readouterr().err
    trials = resumed['simulation']['trials']
    assert len(trials) <= 8
    assert len({t["worker"]["worker_pid"] for n,t in trials.items() if n != "baseline"}) >= 2
    assert len({json.dumps(t.get('yaml_patch', {}), sort_keys=True) for t in trials.values()}) == len(trials)
    document = json.loads(checkpoint.read_text())
    assert all(t['status'] == 'completed' for t in document['tasks'].values())
    events = document['schedule']
    active = peak = 0
    for event in events:
        active += 1 if event['kind'] == 'dispatch' else -1
        peak = max(peak, active)
    assert peak == 2 and active == 0
    assert config.database.read_bytes() == original


def test_parallel_cli_and_joint_memory_limit(tmp_path):
    from stash_ai.recognition.cli import parser
    args = ['report-merge', '--performer-set', '900,901', '--solve',
            '--solver-cpus', '16', '--solver-trials', '4', '--solver-memory-mb', '98304']
    parsed = parser().parse_args(args)
    assert parsed.solver_cpus == 16 and parsed.solver_trials == 4
    with pytest.raises(SystemExit):
        parser().parse_args(args + ['--solver-cpus', '17'])


@pytest.mark.parametrize('slots', [1, 8])
def test_fixed_seed_resume_reconstructs_trial_patches_and_winner(tmp_path, slots, monkeypatch):
    import os
    # Resource admission is normally machine dependent. Exercise both scheduler
    # widths on CI hosts using the small synthetic replay fixture.
    monkeypatch.setattr(os, 'process_cpu_count', lambda: 16, raising=False)
    config, goals = fixture(tmp_path/'inputs', 'disjoint')
    options = dict(maximum=10, seed=17, execution=dict(cpus=16, trials=slots, scheduling='batch',
                                                        memory_bytes=128*1024**3))

    def interrupt(name, stage, item):
        if name == 'trial-2' and stage == 'complete':
            raise KeyboardInterrupt

    with _open_readonly(config.database) as db:
        uninterrupted = solve(config, goals, db, **options)
        path = tmp_path/'resume.json'
        stopped = solve(config, goals, db, checkpoint=path, progress=interrupt, **options)
        assert stopped['interrupted']
        resumed = solve(config, goals, db, checkpoint=path, resume=True, **options)
    def schedule(run):
        return [(name, trial.get('yaml_patch', {})) for name, trial in run['simulation']['trials'].items()]
    assert schedule(resumed) == schedule(uninterrupted)
    assert resumed['selected_trial'] == uninterrupted['selected_trial']
