from pathlib import Path

from stash_ai.recognition.config import load, plain
from stash_ai.recognition.solver_execution import plan, scope
from stash_ai.recognition.compute import Compute
from stash_ai.recognition.trial_evaluation import settings_for_replay


ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def test_profiles_preserve_models_matching_and_input_contracts():
    from stash_ai.recognition.models import namespace
    from stash_ai.recognition.scanning import scan_identity
    from stash_ai.recognition.person_signal import contract as person_contract
    from stash_ai.recognition.body_observations import contract as body_contract

    run = load(ROOT / 'facial_recognition.yml')
    solver = load(ROOT / 'facial_recognition_solver.yml')
    run_data, solver_data = plain(run.data), plain(solver.data)
    assert run_data['sapiensid']['execution']['witness_cache_bytes'] == 16 << 20
    assert solver_data['sapiensid']['execution']['witness_cache_bytes'] == 64 << 20
    # Only the per-trial resource limits may differ, including inside execution.
    for data in (run_data, solver_data):
        for key in ('rebuild_workers', 'rebuild_nomination_device', 'rebuild_memory_bytes',
                    'rebuild_cache_bytes', 'rebuild_matrix_cache_bytes', 'rebuild_queue_bytes'):
            data['execution'].pop(key)
        data['clustering'].pop('max_reference_bytes')
        for key in ('reference_bytes', 'witness_cache_bytes', 'plan_bytes'):
            data['sapiensid']['execution'].pop(key)
    assert run_data == solver_data
    assert namespace(run) == namespace(solver)
    assert scan_identity(run, namespace(run)) == scan_identity(solver, namespace(solver))
    assert person_contract(run) == person_contract(solver)
    assert body_contract(run) == body_contract(solver)
    assert run.database == solver.database
    assert run.model_dir == solver.model_dir


def test_shipped_solver_profile_admits_eight_trials_without_shrinking_working_memory(monkeypatch):
    monkeypatch.setattr('stash_ai.recognition.solver_execution.os.process_cpu_count', lambda: 24, raising=False)
    config = load(ROOT / 'facial_recognition_solver.yml')
    # No source-size discount: validate the worst-case configured reference limits.
    runtime = plan(config, dict(cpus=16, trials=8, memory_bytes=64 * GIB))
    assert runtime.trials == runtime.requested_trials == 8
    assert runtime.rebuild_memory_bytes == config.data['execution']['rebuild_memory_bytes'] == 5 * GIB
    assert runtime.trial_bytes * runtime.trials == 59 * GIB
    assert runtime.memory_bytes - runtime.trial_bytes * runtime.trials == 5 * GIB
    replay = settings_for_replay(config, runtime)
    assert replay.data['execution']['rebuild_storage'] == 'disk'
    assert replay.data['execution']['rebuild_cohort_backend'] == 'threads'
    assert replay.data['execution']['rebuild_nomination_device'] == 'cpu'
    assert replay.data['execution']['rebuild_prefetch_scenes'] is True
    with scope(runtime):
        pool = Compute(replay)
        assert pool.workers == 1 and pool.native_threads == 1


def test_witness_cache_fits_available_working_memory():
    from dataclasses import replace
    from stash_ai.recognition.body_global_search import Search
    from stash_ai.recognition.run_cache import scope as run_cache
    config = load(ROOT / 'facial_recognition_solver.yml')
    data = plain(config.data)
    data['execution']['rebuild_memory_bytes'] = 32 << 20
    config = replace(config, data=data)
    with run_cache(config) as budget:
        budget.reserve('other work', 8 << 20)
        with Search(None, config, {}) as search:
            assert 0 < search.evidence.cache_bytes < 16 << 20
            assert search.stats['witness_cache_bytes'] == search.evidence.cache_bytes
            assert budget.reserved_size <= budget.working
