"""Live recognition progress is separate from durable evidence checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from dataclasses import replace
from io import StringIO
import json
import sys
from threading import current_thread
from types import SimpleNamespace

import pytest
from tqdm import tqdm

from stash_ai.recognition.config import plain
from stash_ai.recognition.database import FaceDatabase
from stash_ai.recognition.media import SpriteInput
from stash_ai.recognition.progress import WorkProgress
from stash_ai.recognition.run import execute
from stash_ai.recognition.scanning import scan_scene
from stash_ai.runtime.console import ConsolePresenter
from stash_ai.runtime.report import RunReport
from tests.helpers.recognition import Backend, MediaClient
from tests.test_recognition_run import setup


class Terminal(StringIO):
    def isatty(self):
        return True


def args(*ids, style='auto'):
    return SimpleNamespace(scene_id=list(ids), all_scenes=False, progress_style=style)


@pytest.mark.parametrize('worker', [False, True])
def test_onnx_preload_keeps_messages_above_live_recognition_rows(monkeypatch, worker):
    from stash_ai.backends.onnx_session import _execution_providers
    from stash_ai.recognition.progress import RunProgress
    from stash_ai.runtime.console import present
    from tests.test_console_layout import visible_rows

    stream = Terminal()

    class Stdout(Terminal):
        def write(self, text):
            return stream.write(text)

    monkeypatch.setattr(sys, 'stdout', Stdout())
    monkeypatch.setattr(sys, 'stderr', stream)
    monkeypatch.setenv('COLUMNS', '120')
    monkeypatch.setitem(sys.modules, 'torch', None)
    report = RunReport(write=tqdm.write)
    notice = 'Skip loading CUDA and cuDNN DLLs since torch is imported.'
    disk = 'free 138.30 GiB · cap 10240.00 GiB'

    def preload():
        print(notice)
        # A periodic refresh can run between two prints from the library.
        owner.update(stage='load model')
        owner.call(owner._render)
        print('DLL diagnostic')
        if worker:
            raise OSError('DLL failed')

    ort = SimpleNamespace(get_available_providers=lambda: ['CUDAExecutionProvider'], preload_dlls=preload)
    with present(report, 'auto', status_position=2) as owner:
        RunProgress(report)
        with owner.phase('Recognition VTT'), WorkProgress(report, 'Recognition scenes', 28), WorkProgress(
                report, 'VTT scene 30', 289, unit='frame', transient=True):
            owner.update(stage='detect and embed VTT faces', disk=disk)
            owner.call(owner._render)
            if worker:
                # Portrait inference can run on a worker with no console context.
                with ThreadPoolExecutor(1) as pool, pytest.raises(OSError, match='DLL failed'):
                    pool.submit(Context().run, _execution_providers, ort, SimpleNamespace(device='cuda')).result()
            else:
                _execution_providers(ort, SimpleNamespace(device='cuda'))
            lines = visible_rows(owner.call(stream.getvalue), 120)
            assert notice not in stream.getvalue()
            assert lines[:2] == ['Phase: Recognition VTT', 'DLL diagnostic']
            assert lines[2].startswith('Recognition scenes: 0/28')
            assert lines[3].startswith('VTT scene 30: 0/289')
            assert lines[4:6] == ['Status: Recognition VTT', 'Stage: load model']
            assert lines[-1] == 'DISK: ' + disk
            assert sum('10240.00 GiB' in line for line in lines) == 1
        owner.finish_rendering()
    assert visible_rows(stream.getvalue(), 120) == ['Phase: Recognition VTT', 'DLL diagnostic',
                                                    'Phase: Recognition VTT complete']


def test_status_row_can_follow_two_work_rows_without_empty_buffer_rows():
    owner = ConsolePresenter(lambda _: None, stream=Terminal(), status_position=2).start()
    try:
        owner.call(owner._render)
        assert abs(owner._status.pos) == 2
    finally:
        owner.close()


@pytest.mark.parametrize('log_vram', [True, False])
def test_terminal_has_scene_frame_publication_and_performer_bars_with_one_owner(tmp_path, monkeypatch, capsys, log_vram):
    import stash_ai.recognition.progress as ui
    config, _, services, _ = setup(tmp_path, monkeypatch)
    data = plain(config.data)
    data['execution']['log_vram'] = log_vram
    config = replace(config, data=data)
    def memory_snapshot(self):
        assert log_vram, 'disabled VRAM diagnostics must not query memory'
        return {'torch': None, 'process_bytes': None}
    monkeypatch.setattr('stash_ai.recognition.gpu_memory.GpuMemory.snapshot', memory_snapshot)
    stream, bars, owners = Terminal(), [], set()
    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            owners.add(current_thread().name)
            super().__init__(*args, **kwargs)
            bars.append(self)
        def update(self, count=1):
            owners.add(current_thread().name)
            return super().update(count)
        def close(self):
            owners.add(current_thread().name)
            return super().close()
    monkeypatch.setattr(ui, 'tqdm', Bar)
    monkeypatch.setattr('sys.stderr', stream)
    assert execute(args('1', '2'), config, services=services) == 0
    rows = {bar.desc: bar for bar in bars}
    assert rows['Recognition scenes'].n == rows['Recognition scenes'].total == 2
    assert rows['Publish recognition'].n == rows['Publish recognition'].total == 2
    assert rows['Names and portraits'].n == rows['Names and portraits'].total == 1
    for scene in ('1', '2'):
        assert rows['VTT scene ' + scene].n == rows['VTT scene ' + scene].total == 3
        assert rows['VTT scene ' + scene].initial == 0
    assert owners == {'stash-console'}
    assert all(bar.disable for bar in bars), 'rows must be closed when execution finishes'
    output = capsys.readouterr().out
    lines = output.splitlines()
    assert sum(line.startswith('Recognition success:') for line in lines) == 1
    # Phase diagnostics are intentional output around the existing summary.
    # All other ordinary log lines remain suppressed in compact terminal mode.
    assert all(line.startswith(('Recognition success:', 'VRAM ', '  ')) for line in lines)
    if log_vram:
        assert len(lines) in (3, 4, 5)
        assert lines[0] == 'VRAM measurement unavailable for this process.'
        assert lines[1].startswith('Recognition success:')
    else:
        assert 2 <= len(lines) <= 4 and lines[0].startswith('Recognition success:')
    assert 'Face references scene' not in output and 'Performer names starter' not in output
    assert stream.getvalue().count('Phase: Recognition VTT') == 2
    assert stream.getvalue().count('Phase: Recognition metadata') == 2


def test_run_reports_card_occupancy_when_process_vram_is_unknown(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from stash_ai.recognition import gpu_memory
    config, _, services, _ = setup(tmp_path, monkeypatch)
    devices = {'0': dict(used_bytes=12800 << 20, total_bytes=16 << 30)}
    monkeypatch.setattr(gpu_memory, 'driver_reader', lambda _: nullcontext(lambda: (devices, None)))
    monkeypatch.setattr(gpu_memory, 'torch_memory', lambda: None)
    assert execute(args('1'), config, services=services) == 0
    output = capsys.readouterr().out
    assert 'VRAM sampled peak GPU 0 12.50 GiB · process n/a' in output
    assert 'VRAM measurement unavailable' not in output
    with FaceDatabase(config.database) as state:
        summary = json.loads(state.connection.execute('SELECT summary FROM runs').fetchone()[0])
        assert summary['gpu_memory']['latest']['final:after_release']['devices'] == devices


def test_frame_updates_precede_checkpoint_and_resume_excludes_failed_frame(tmp_path, monkeypatch):
    config, _, _, _ = setup(tmp_path, monkeypatch)
    data = plain(config.data)
    data['execution']['checkpoint_cues'] = 100
    config = replace(config, data=data)
    client, events, checkpoints = MediaClient(), [], []
    with FaceDatabase(config.database) as db, SpriteInput(client, client.scene, config) as source:
        def live(**values):
            cursor = db.connection.execute('SELECT cursor FROM scans').fetchone()[0]
            events.append((values, cursor))
        with pytest.raises(RuntimeError, match='synthetic'):
            scan_scene(db, 'scope', client.scene, config, 'ns', source, lambda: Backend(fail_at=2),
                       progress=lambda **v: checkpoints.append(v), frame_progress=live)
        assert [(e['completed'], cursor) for e, cursor in events] == [(0, 0), (1, 0)]
        assert checkpoints == [{'scanned': 1, 'total': 3, 'scene': '1'}]
        assert db.connection.execute('SELECT cursor,status FROM scans').fetchone()[:] == (1, 'partial')
        events.clear()
        model = Backend()
        scan_scene(db, 'scope', client.scene, config, 'ns', source, lambda: model, frame_progress=live)
        assert [e['completed'] for e, _ in events] == [1, 2, 3]
        assert model.calls == 2
        events.clear()
        scan_scene(db, 'scope', client.scene, config, 'ns', source,
                   lambda: pytest.fail('cached scans must not load models'), frame_progress=live)
        assert events == [({'completed': 3, 'total': 3, 'reused': True}, 3)]


def test_resumed_eta_uses_only_new_frames_and_rendering_is_throttled(monkeypatch):
    import stash_ai.recognition.progress as ui
    clock = [10.]
    monkeypatch.setattr(ui, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    report = RunReport()
    report.console = ConsolePresenter(lambda _: None, stream=StringIO())
    with WorkProgress(report, 'VTT scene 1', 100, initial=90, unit='frame', key='frames', transient=True) as work:
        assert report.console.state['frames'] == '90/100'
        assert report.console.state['frames_eta'] == 'warming up'
        work.set_completed(91)
        assert report.console.state['frames'] == '90/100'
        clock[0] = 12.
        work.set_completed(92)
        assert report.console.state['frames_rate'] == '1.00 frame/s'
        assert report.console.state['frames_eta'] == '00:08'
    assert 'frames' not in report.console.state


@pytest.mark.parametrize('style', ['auto', 'compact', 'off', 'verbose'])
def test_styles_preserve_summary_and_history_without_default_yaml_spam(tmp_path, monkeypatch, capsys, style):
    config, _, services, _ = setup(tmp_path, monkeypatch)
    assert execute(args('1', '2', style=style), config, services=services) == 0
    output = capsys.readouterr()
    assert 'Recognition success:' in output.out
    assert ('Performer names starter' in output.out) == (style == 'verbose')
    assert ('Face references global' in output.out) == (style == 'verbose')
    assert 'VTT scene' not in output.err
    if style == 'off':
        assert output.err == ''
    elif style == 'verbose':
        assert 'Recognition scenes: inspected 2/2 scene' in output.err
    else:
        assert 'Recognition scenes: inspected' not in output.err
        assert 'Phase: Recognition VTT complete [3/9]' in output.err
    with FaceDatabase(config.database) as db:
        starter = json.loads(db.connection.execute("SELECT data FROM progress WHERE phase='name_starter'").fetchone()[0])
        assert starter['yaml']


def test_failed_input_advances_inspected_scenes_and_groups_repeated_errors(tmp_path, monkeypatch, capsys):
    config, _, services, _ = setup(tmp_path, monkeypatch)
    def unavailable(*args):
        raise ValueError('synthetic unavailable VTT')
    services.source = unavailable
    assert execute(args('1', '2', '3'), config, services=services) == 1
    output = capsys.readouterr()
    assert output.out.count('ERROR recognition scan:') == 1
    assert 'Recognition partial:' in output.out and 'scenes_failed=3' in output.out
    assert 'Phase: Recognition identity rebuild skipped (no eligible scenes)' in output.err
    assert 'Phase: Recognition Stash publication skipped (no eligible scenes)' in output.err
    assert 'Phase: Recognition VTT partial' in output.err


def test_interruption_closes_live_rows_without_claiming_unfinished_scene(tmp_path, monkeypatch):
    import stash_ai.recognition.progress as ui
    config, client, services, models = setup(tmp_path, monkeypatch)
    bars = []
    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            bars.append(self)
    original = services.backend
    def interrupted(*args):
        model = original(*args)
        embed = model.embed
        def infer(*values):
            if model.calls == 1:
                raise KeyboardInterrupt()
            return embed(*values)
        model.embed = infer
        return model
    services.backend = interrupted
    monkeypatch.setattr(ui, 'tqdm', Bar)
    monkeypatch.setattr('sys.stderr', Terminal())
    with pytest.raises(KeyboardInterrupt):
        execute(args('1', '2'), config, services=services)
    rows = {bar.desc: bar for bar in bars}
    assert rows['Recognition scenes'].n == 0 and rows['VTT scene 1'].n == 1
    assert all(bar.disable for bar in bars)
    assert client.closed and all(model.closed for model in models)
    with FaceDatabase(config.database) as db:
        assert db.connection.execute('SELECT status FROM runs').fetchone()[0] == 'interrupted'
        assert db.connection.execute('SELECT cursor FROM scans').fetchone()[0] == 1


@pytest.mark.parametrize('portraits,metadata,total', [(False, True, 9), (False, False, 7),
                                                      (True, True, 4), (True, False, 3)])
def test_run_phase_plan_matches_mode_and_resets_phase_liveness(portraits, metadata, total):
    from stash_ai.recognition.progress import RunProgress
    from stash_ai.runtime.console import present
    report = RunReport(write=lambda _: None)
    with present(report, 'off'):
        ui = RunProgress(report, portraits=portraits, metadata=metadata)
        assert len(ui.plan) == total
        for index, name in enumerate(ui.plan, 1):
            with ui.phase(name):
                assert report.console.state['phase_step'] == f'{index}/{total}'
                assert report.console.snapshot()['last_progress_age'] is None
                # Simulate a previous phase's completed unit, also with UI off.
                report.console.completed = 1.
        ui.finish()
        assert set(report.console.phase_outcomes.values()) == {'complete'}


def test_redirected_heartbeat_reports_busy_work_at_bounded_intervals(monkeypatch):
    import stash_ai.runtime.console as console
    import stash_ai.recognition.progress as progress_ui
    from stash_ai.recognition.progress import RunProgress
    clock, stream = [0.], StringIO()
    monkeypatch.setattr(console, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(progress_ui, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    report = RunReport(write=lambda _: None)
    report.console = ConsolePresenter(report.write, stream=stream)
    ui = RunProgress(report)
    with ui.phase('Recognition selection'):
        with WorkProgress(report, 'Read recognition scene IDs', None) as progress:
            clock[0] = 59.
            progress.advance()
            report.console._render()
            assert 'Still working:' not in stream.getvalue()
            clock[0] = 60.
            progress.advance()
            report.console._render()
            report.console._render()
            line, = [s for s in stream.getvalue().splitlines() if s.startswith('Still working:')]
            assert '[1/9] Recognition selection' in line
            assert 'Read recognition scene IDs: 2/?' in line
            assert 'ETA=unknown' in line and 'last completed=0s ago' in line
            assert 'rate=' in line and 'phase_step=' not in line
            clock[0] = 120.
            progress.advance()
            report.console._render()
    assert stream.getvalue().count('Still working:') == 2
    assert 'inspected' not in stream.getvalue()


@pytest.mark.parametrize('width', [60, 79, 119])
def test_recognition_terminal_status_keeps_phase_and_step_without_duplicate_metrics(width):
    from stash_ai.recognition.progress import status_lines
    fields = dict(phase_step='4/9', section='Consolidate global appearance views',
                  stage='Check frozen component competition', work='2/5', work_eta='01:00',
                  work_rate='1.00 component/s', work_label='Apply frozen identity components',
                  work_counts='failed=0', reference_stage='retained', references='1/128 MiB',
                  cpu_workers='2/4', cpu_queue='100/1000 B')
    row = dict(phase='Recognition identity rebuild', elapsed=42., last_progress_age=1., values=fields)
    before = dict(fields)
    text = '\n'.join(status_lines(row, fields, width))
    assert 'Status: [4/9] Recognition identity rebuild' in text
    assert 'Stage: Consolidate global appearance views' in text
    assert 'work=' not in text and 'work_eta=' not in text and 'work_rate=' not in text
    assert 'reference' not in text and 'cpu_queue' not in text
    assert 'cpu_workers=2/4' in text
    assert all(len(line) <= width for line in text.splitlines())
    detailed = '\n'.join(status_lines(row, fields, width, verbose=True))
    assert 'reference' in detailed and 'cpu_queue' in detailed
    assert fields == before


def test_failed_rebuild_skips_publication_with_accurate_reason(capsys):
    from stash_ai.recognition.progress import RunProgress
    from stash_ai.runtime.console import present
    report = RunReport(write=lambda _: None)
    with present(report, 'auto'):
        ui = RunProgress(report)
        with pytest.raises(RuntimeError):
            with ui.phase('Recognition identity rebuild'):
                raise RuntimeError('replay failed')
        with ui.phase('Recognition performer selection'):
            pass
        assert report.console.skipped_reasons['Recognition Stash publication'] == 'identity rebuild failed'
    assert 'Recognition identity rebuild failed [4/9]' in capsys.readouterr().err


def test_handled_names_preflight_error_marks_phase_partial(tmp_path, monkeypatch, capsys):
    config, _, services, _ = setup(tmp_path, monkeypatch)
    def failed(*args):
        raise RuntimeError('names preflight failed')
    services.metadata_plan = failed
    assert execute(args('1'), config, services=services) == 1
    output = capsys.readouterr()
    assert 'Phase: Recognition names preflight partial [7/9]' in output.err
    assert 'Phase: Recognition names preflight complete' not in output.err
    assert 'metadata_failed=1' in output.out


def test_command_outcome_after_final_release(tmp_path, monkeypatch, capsys):
    from stash_ai.recognition.gpu_memory import GpuMemory
    config, _, services, _ = setup(tmp_path, monkeypatch)
    release = GpuMemory.release
    def fail_final(self, stage, callbacks, **options):
        release(self, stage, callbacks, **options)
        if stage == 'final':
            raise RuntimeError('release failure')
    monkeypatch.setattr(GpuMemory, 'release', fail_final)
    with pytest.raises(RuntimeError, match='release failure'):
        execute(args('1'), config, services=services)
    output = capsys.readouterr().out
    assert 'Recognition success:' not in output
    assert any(line.startswith('Recognition failed:') for line in output.splitlines()[-4:])
    with FaceDatabase(config.database) as state:
        assert state.connection.execute('SELECT status FROM runs').fetchone()[0] == 'failed'


def test_sapiens_progress_counts_only_missing_cues(monkeypatch):
    from contextlib import nullcontext
    from stash_ai.recognition.config import defaults
    from stash_ai.recognition.person_collection import PersonCollector
    from stash_ai.recognition.progress import observe_updates

    class Source:
        def frames(self, start):
            return ((i, SimpleNamespace(start=i), nullcontext()) for i in range(start, 5))

    class Database:
        def execute(self, query, arguments):
            return [(1,), (3,)] if 'SELECT DISTINCT o.cue' in query else []

    data = defaults()
    data['sapiensid']['enabled'] = True
    data['sapiensid']['collection']['enabled'] = False
    data['sapiensid']['storage']['retain_person_crops'] = False
    collector = PersonCollector(SimpleNamespace(data=data), None)
    monkeypatch.setattr(collector, '_load', lambda: None)
    collected, rows = [], []
    monkeypatch.setattr(collector, 'collect_records', lambda db, scan, i, *a, **kw: collected.append(i))
    with observe_updates(lambda kind, value: rows.append(value) if kind == 'work' else None):
        collector.enrich(Database(), 'scan', Source())
    assert collected == [1, 3]
    assert rows[-1]['completed'] == rows[-1]['total'] == 2
