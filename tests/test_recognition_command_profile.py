"""Portable, bounded profiles from the production CLI and spawned solver."""
from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace

import pytest

from stash_ai.recognition import command_profile as profile
from stash_ai.recognition.cli import main, parser
from stash_ai.recognition.profiling import pipeline_bind, pipeline_timing


class Probe:
    def __init__(self):
        self.samples = 0

    def read(self):
        self.samples += 1
        return {'rss_bytes': self.samples * 10}, {'write_bytes': 3}


def test_inclusive_measurements_worker_merge_and_bounded_size(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(profile, 'perf_counter', lambda: clock[0])
    capture = profile.Capture(Probe())
    with capture.recording('Command'):
        for duration in (1, 3):
            with capture.stage('repeat', boundary=True):
                clock[0] += duration
        with ThreadPoolExecutor(1) as pool:
            def nested():
                with pipeline_timing('decode'):
                    raise ValueError('frame')
            with pytest.raises(ValueError):
                pool.submit(pipeline_bind(nested)).result()
        for i in range(10_000):
            with capture.stage(f'stage-{i}'):
                pass
    row = capture.stages['repeat'].document()
    assert (row['calls'], row['min_s'], row['mean_s'], row['max_s'], row['total_s']) == (2, 1, 2, 3, 4)
    assert row['usage']['write_bytes'] == 6
    assert row['peak']['rss_bytes'] >= 50
    assert capture.stages['thread/decode'].errors == 1
    assert capture.stages['other'].calls > 9000
    capture.merge_worker(capture.stages)
    capture.merge_worker(capture.stages)
    assert capture.workers['repeat'].document()['mean_s'] == 2
    assert capture.workers['repeat'].document()['calls'] == 4
    both = [{k: v.document() for k, v in rows.items()} for rows in (capture.stages, capture.workers)]
    assert len(json.dumps(both, indent=2).encode()) < 1_000_000


def test_recognition_cli_exports_real_measurements_and_thread_timings(tmp_path, monkeypatch):
    from tests.test_recognition_run import setup
    config, _, services, _ = setup(tmp_path, monkeypatch)
    output = tmp_path / 'recognition-profile.json'
    args = ['run', '--scene-id', '1', '--face-config', str(config.source_path), '--progress-style', 'off']
    assert main([*args, '--profile-json', str(output)], services=services) == 0
    result = json.loads(output.read_text())
    assert result['outcome'] == 'completed'
    stages = result['stages']
    assert stages['face_detection']['calls'] == 3
    assert stages['thread/frame_materialize']['calls'] == 3
    assert stages['Command']['peak']['rss_bytes'] > 0
    assert stages['Command']['peak']['database_file_bytes'] > 0
    assert stages['Recognition VTT']['peak']['rss_bytes'] > 0
    assert stages['Recognition VTT']['usage']['write_bytes'] >= 0
    assert 'http://' not in output.read_text()
    assert str(tmp_path) not in output.read_text()
    assert output.stat().st_size < 1_000_000
    with pytest.raises(FileExistsError):
        main([*args, '--profile-json', str(output)], services=services)


@pytest.mark.parametrize('trial_workers', [1, 2])
def test_solver_cli_includes_completed_trials_and_output_publication(tmp_path, trial_workers):
    from benchmarks.benchmark_merge_solver import fixture
    from stash_ai.recognition.config_export import migrate
    config, _ = fixture(tmp_path / 'input', 'disjoint')
    policy = tmp_path / 'policy.yml'
    migrate(config, policy)
    output, result = tmp_path / 'profile.json', tmp_path / 'solver.json'
    checkpoint = tmp_path / 'journal'
    args = ['report-merge', '--solve', '--performer-set', '900,901', '--max-trials', '4', '--face-config', str(policy),
            '--progress-style', 'off', '--profile-json', str(output), '--checkpoint', str(checkpoint),
            '--output', str(result)]
    if trial_workers > 1:
        args += ['--solver-cpus', '4', '--solver-trials', str(trial_workers), '--solver-memory-mb', '98304']
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report['outcome'] == 'completed'
    assert report['stages']['Serialize and publish report']['calls'] == 1
    assert report['stages']['Rebuild selected identities']['calls'] >= 1
    workers = report['solver_worker_stages']
    if trial_workers > 1:
        assert workers['Worker trial']['calls'] >= 2
        assert workers['Rebuild selected identities']['calls'] == workers['Worker trial']['calls']
        assert workers['Rebuild selected identities']['peak']['rss_bytes'] > 0
    else:
        assert not workers
    assert report['solver_execution']['trials'] == trial_workers
    assert output.stat().st_size < 1_000_000
    assert '_worker_stage_profile' not in result.read_text()
    for path in checkpoint.with_name('journal.trials').glob('*.json'):
        assert '_worker_stage_profile' not in path.read_text()
    if trial_workers > 1:
        resumed = tmp_path / 'resumed-profile.json'
        args[args.index('--profile-json') + 1] = str(resumed)
        args[args.index('--output') + 1] = str(tmp_path / 'resumed-result.json')
        assert main([*args, '--resume']) == 0
        assert json.loads(resumed.read_text())['solver_worker_stages'] == {}


@pytest.mark.parametrize('failure, status', [(KeyboardInterrupt, 'interrupted'), (RuntimeError, 'failed')])
def test_partial_file_preserves_primary_error(tmp_path, failure, status):
    from stash_ai.recognition.config import load
    config = load(database=tmp_path / 'faces.sqlite3')
    args = SimpleNamespace(command='run', profile_json=tmp_path/'profile.json')
    def fail():
        with pipeline_timing('work'):
            raise failure('private context')
    with pytest.raises(failure, match='private context'):
        profile.execute(args, config, fail)
    document = json.loads(args.profile_json.read_text())
    assert document['outcome'] == status
    assert document['stages']['work']['errors'] == 1
    assert 'private context' not in args.profile_json.read_text()


def test_output_conflicts_and_solver_scope(tmp_path):
    from stash_ai.recognition.config import load
    config = load(database=tmp_path / 'new.sqlite3')
    args = SimpleNamespace(profile_json=config.database, checkpoint=None)
    with pytest.raises(ValueError, match='separate'):
        profile.destination(args, config)
    args.checkpoint = tmp_path / 'journal.json'
    args.profile_json = tmp_path / 'journal.json.best.yml'
    with pytest.raises(ValueError, match='separate'):
        profile.destination(args, config)
    with pytest.raises(SystemExit):
        parser().parse_args(['report-merge', '--performer-set', '1,2', '--profile-json', 'p.json'])


def test_periodic_sampler_records_peak_inside_stage(monkeypatch):
    from threading import Event, get_ident
    owner = get_ident()
    measuring, observed = Event(), Event()
    class TransientProbe:
        def read(self):
            if get_ident() != owner and measuring.is_set():
                observed.set()
                return {'rss_bytes': 400}, {}
            return {'rss_bytes': 100}, {}
    monkeypatch.setattr(profile, 'SAMPLE_SECONDS', .01)
    capture = profile.Capture(TransientProbe())
    with capture.recording('Command'), capture.stage('inference'):
        measuring.set()
        assert observed.wait(timeout=5)
    assert capture.stages['inference'].document()['peak']['rss_bytes'] == 400


def test_unavailable_sensor_keeps_times_and_sealed_capture_ignores_late_tasks():
    class Unavailable:
        def read(self):
            raise OSError('counter unavailable')
    capture = profile.Capture(Unavailable())
    with capture.recording('Command'), capture.stage('work', boundary=True):
        pass
    assert capture.stages['Profile resource sampling'].errors >= 2
    assert capture.stages['work'].calls == 1
    assert 'peak' not in capture.stages['work'].document()
    before = capture.stages['Profile resource sampling'].calls
    with capture.stage('late', boundary=True):
        pass
    assert 'late' not in capture.stages
    assert capture.stages['Profile resource sampling'].calls == before


@pytest.mark.parametrize('linux', [False, True])
def test_parent_and_worker_io_survives_exit_and_pid_reuse(tmp_path, linux):
    from stash_ai.recognition.profile_resources import ResourceProbe
    probe = ResourceProbe(tmp_path/'db', None)
    probe.psutil = SimpleNamespace(LINUX=linux)
    root, child, replacement = (200, 1), (250, 2), (250, 3)
    def reads(rows):
        counters = {pid: {'read_bytes': value} for pid, value in rows}
        return probe.counter_delta(counters).get('read_bytes')
    assert reads([(root, 50)]) is None
    assert reads([(root, 52), (child, 20)]) == 22
    # Linux rolls a waited-for child's bytes into its parent's /proc/PID/io.
    assert reads([(root, 75 if linux else 55)]) == 3
    assert reads([(root, 76 if linux else 56), (replacement, 4)]) == 5


def test_gpu_samples_keep_process_device_and_missing_values_separate():
    from stash_ai.recognition.profile_resources import NvidiaMemory
    from stash_ai.recognition.windows_gpu_memory import dedicated_usage
    rows = [SimpleNamespace(pid=17, usedGpuMemory=128), SimpleNamespace(pid=18, usedGpuMemory=512)]
    nvml = SimpleNamespace(nvmlDeviceGetCount=lambda: 1, nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetMemoryInfo=lambda i: SimpleNamespace(used=4096),
        nvmlDeviceGetComputeRunningProcesses=lambda i: rows, NVMLError=OSError)
    probe = NvidiaMemory(nvml)
    assert probe.read({17}) == {'nvml_device_used_bytes': 4096, 'nvml_compute_process_bytes': 128}
    for unknown in (None, 2**64 - 1):
        rows[0].usedGpuMemory = unknown
        assert probe.read({17}) == {'nvml_device_used_bytes': 4096}
    def item(name, value, status=0):
        return SimpleNamespace(name=name, value=SimpleNamespace(large=value, status=status))
    assert dedicated_usage([item('pid_17_luid_a', 128), item('pid_17_luid_b', 64),
                            item('pid_18_luid_a', 512)], {17}) == 192
    assert dedicated_usage([item('pid_17_luid_a', 0, status=5)], {17}) is None


def test_private_scratch_probe_uses_real_file_lengths(tmp_path):
    from stash_ai.recognition.profile_resources import scratch_file_bytes
    (tmp_path / 'replay').mkdir()
    (tmp_path / 'replay' / 'database').write_bytes(b'x' * 8192)
    (tmp_path / 'vectors').write_bytes(b'x' * 1024)
    assert scratch_file_bytes(tmp_path) == 9216

def test_run_diagnostics_export_aggregates_without_private_context(tmp_path, monkeypatch):
    from tests.test_recognition_run import setup
    from stash_ai.recognition.run_diagnostics import _reasons

    config, _, services, _ = setup(tmp_path, monkeypatch)
    with config.source_path.open('a') as source:
        source.write('execution: {profile_rebuild: true}\n')
    path = tmp_path / 'run.json'
    assert main(['run', '--scene-id', '1', '--face-config', str(config.source_path),
                 '--progress-style', 'off', '--profile-json', str(path)], services=services) == 0
    data = json.loads(path.read_text())
    run = data['run_diagnostics']
    assert run['counts']['scenes_scanned'] == 1
    assert run['review_run'].startswith('r') and len(run['review_run']) == 21
    assert len(run['config_sha256']) == len(run['recognition_source_sha256']) == 64
    assert run['rebuild_profile']['sql'] and run['rebuild_profile']['sql_fetch']
    assert run['rebuild_profile']['environment']['sqlite']
    assert _reasons({'private-name': 2, 'http://example': 1, 'face_pose': 3}) == {'other': 3, 'face_pose': 3}
    known = dict(person_face_association_unavailable=1, person_pixels=2, person_keypoints=3,
                 person_overlap=4, face_kim_blur_unavailable=5, face_detection_score=6,
                 face_texture_sharpness=7, person_edge_width_px=8, face_blurred=9)
    assert _reasons(known) == known
    assert str(tmp_path) not in path.read_text() and 'http://' not in path.read_text()
    assert any(name.startswith('pixel_wait/') and 'p95_upper_s' in row for name, row in data['stages'].items())
    assert path.stat().st_size < 1_000_000


def test_bounded_pixel_percentiles_merge_and_leave_unrelated_stages_unchanged(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(profile, 'perf_counter', lambda: clock[0])
    combined = profile.Capture(Probe())
    for start in (0, 10):
        capture = profile.Capture(Probe())
        for i in range(start, start+10):
            with capture.stage('pixel_wait/body_prepare'):
                clock[0] += (i+1) / 1000
        combined.merge_worker(capture.stages)
    stage = combined.workers['pixel_wait/body_prepare']
    row = stage.document()
    assert .010 <= row['p50_upper_s'] <= .01046
    assert .019 <= row['p95_upper_s'] <= .01987
    assert stage.pixel_times.total() == 20
    with capture.stage('unrelated'):
        clock[0] += 1.
    assert 'p50_upper_s' not in capture.stages['unrelated'].document()
