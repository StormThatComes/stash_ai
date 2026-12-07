from types import SimpleNamespace

from stash_ai.recognition import live_resources as live


def test_disk_panel_reuses_volume_snapshot_without_traversal(tmp_path, monkeypatch):
    config = SimpleNamespace(database=tmp_path/'faces.db', data={'execution': {'disk_total_bytes': 5*2**30}})
    budget = SimpleNamespace(volumes={7: dict(used=2**30, requested=4*2**30, reserved=2*2**30, free=4*2**30)})
    view = live.ConsoleResources(config, budget=budget)
    monkeypatch.setattr(live.shutil, 'disk_usage', lambda *_: (_ for _ in ()).throw(AssertionError('extra filesystem query')))
    text = view.disk(10)
    assert 'used 1.00 GiB' in text and 'held 2.00 GiB' in text and 'free 4.00 GiB' in text
    budget.volumes = {}
    assert view.disk(11) == text


def test_process_sampler_measures_cpu_cores_without_summing_shared_memory(monkeypatch):
    now, cpu = [10.], [1.]
    monkeypatch.setattr(live, 'time', SimpleNamespace(monotonic=lambda: now[0], process_time=lambda: cpu[0]))
    monkeypatch.setattr(live, 'process_rss', lambda: 2**30)
    meter = live.ProcessMeter()
    assert meter.sample()['cores'] is None
    now[0] += 2
    cpu[0] += 6
    budget = SimpleNamespace(used=1024, limit=2048, free=4096)
    with live.monitor(meter), live.scratch_usage(budget):
        row = meter.sample()
    assert row['cores'] == 3 and row['rss'] == 2**30 and row['scratch_reserved'] == 1024
    assert meter.scratch is None


def test_mixed_scene_counter_keeps_cache_hits_out_of_inference_rate():
    from stash_ai.recognition.progress import WorkProgress
    from stash_ai.runtime.console import present
    from stash_ai.runtime.report import RunReport
    report = RunReport(write=lambda _: None)
    with present(report, 'compact'):
        with WorkProgress(report, 'Scenes', 10, estimate=False) as scenes:
            scenes.set_completed(1, force=True, reused=1)
            assert report.console.state['scenes'] == '1/10'
            assert 'scenes_eta' not in report.console.state and 'scenes_rate' not in report.console.state


def test_live_vram_changes_within_one_phase_and_retains_sampled_peaks(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from queue import Queue
    from stash_ai.recognition import gpu_memory
    from stash_ai.recognition.progress import heartbeat_line, status_lines
    from tests.test_recognition_gpu_memory import monitor

    gpu, saved, _ = monitor(monkeypatch)
    view = live.ConsoleResources(SimpleNamespace(database=tmp_path/'faces.db', data={'execution': {}}))
    view.gpu = gpu
    samples = iter([(4, 2), (12, None), (6, 3)])
    ticks, resume = Queue(), Queue()

    def read():
        used, process = next(samples)
        devices = {'0': dict(used_bytes=used << 30, total_bytes=16 << 30)}
        if used == 6:
            devices['1'] = dict(used_bytes=9 << 30, total_bytes=12 << 30)
        return devices, process << 30 if process is not None else None

    def wait_for_tick(interval):
        # The sampler waits only after publishing a complete reading.
        ticks.put(interval)
        return resume.get(timeout=5)

    monkeypatch.setattr(gpu_memory, 'driver_reader', lambda _: nullcontext(read))
    monkeypatch.setattr(gpu_memory, 'torch_memory', lambda: None)
    monkeypatch.setattr(gpu.stop_requested, 'wait', wait_for_tick)
    row = dict(phase='Recognition VTT', elapsed=30., last_progress_age=0., values={})
    with gpu.sampling():
        try:
            assert ticks.get(timeout=2) == gpu_memory.LIVE_SAMPLE_SECONDS
            gpu.record('vtt', 'before')
            assert 'GPU 0 4.00/16.00 GiB (25%) · process 2.00 GiB' in view.fields()['vram']
            resume.put(False)
            ticks.get(timeout=2)
            fields = view.fields()
            usage = 'GPU 0 12.00/16.00 GiB (75%) · process n/a'
            assert usage in fields['vram']
            for verbose in (False, True):
                assert any(line.startswith('VRAM: ' + usage) for line in status_lines(row, fields, 60, verbose=verbose))
            assert usage in heartbeat_line(row, fields)
            resume.put(False)
            ticks.get(timeout=2)
            fields = view.fields()
            for verbose in (False, True):
                lines = status_lines(row, fields, 60, verbose=verbose)
                assert 'VRAM: GPU 0 6.00/16.00 GiB (38%)' in lines
                assert 'VRAM: GPU 1 9.00/12.00 GiB (75%)' in lines
                assert any(line.startswith('VRAM: process 3.00 GiB') for line in lines)
            assert len(saved) == 1
        finally:
            resume.put(True)
        gpu.record('final', 'after_release')
    summary = saved[-1][2]
    assert summary['sampled_device_peak_bytes'] == {'0': 12 << 30, '1': 9 << 30}
    assert summary['sampled_peak_bytes']['process_bytes'] == 3 << 30
    assert summary['latest']['final:after_release']['devices']['0']['used_bytes'] == 6 << 30
    assert 'GPU 0 12.00 GiB · GPU 1 9.00 GiB · process 3.00 GiB' in gpu.peak_line()
