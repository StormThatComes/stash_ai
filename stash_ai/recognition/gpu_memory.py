"""Phase-owned GPU cleanup and bounded, best-effort memory diagnostics."""
from contextlib import ExitStack, contextmanager
import gc
import shutil
import sys
from time import monotonic
from threading import Event, Lock, Thread

from stash_ai.runtime.cleanup import cleanup
from stash_ai.runtime import shutdown
from .live_resources import gib
from .nvidia_memory import driver_reader
from .profiling import pipeline_stage


LIVE_SAMPLE_SECONDS = 2.


def torch_memory():
    # Cached/CPU runs must not import PyTorch or initialize a CUDA context.
    torch = sys.modules.get('torch')
    cuda = getattr(torch, 'cuda', None)
    if cuda is None or not cuda.is_initialized():
        return None
    device = cuda.current_device()
    return dict(device=device, allocated_bytes=cuda.memory_allocated(device),
                reserved_bytes=cuda.memory_reserved(device))


def device_lines(devices):
    parts = []
    for index, device in devices.items():
        used, total = device['used_bytes'], device['total_bytes']
        parts.append(f'GPU {index} {used / 2**30:.2f}/{gib(total)} ({used / total:.0%})')
    return parts


def reclaim():
    """After models/leases are gone, return unused PyTorch blocks to CUDA."""
    shutdown.require_idle()
    gc.collect()
    torch = sys.modules.get('torch')
    cuda = getattr(torch, 'cuda', None)
    if cuda is not None and cuda.is_initialized():
        cuda.empty_cache()


class GpuMemory:
    def __init__(self, config, report, database, run):
        self.enabled = config.data['execution']['log_vram']
        self.report, self.database, self.run = report, database, run
        self.executable = None
        self.gpu_run = config.data['models']['device'] != 'cpu'
        if self.enabled and self.gpu_run:
            try:
                self.executable = shutil.which('nvidia-smi')
            except OSError:
                pass
        self.samples = 0
        self.latest = {}
        self.peaks = {}
        self.device_peaks = {}
        self.reported_unavailable = False
        self.batch_sizes = {}
        self.batch_lock = Lock()
        self.sample_lock = Lock()
        self.sample_thread = None
        self.stop_requested = Event()
        self.sampled_at = None
        self.current = dict(devices={}, process_bytes=None, torch=None)
        self.closed = False
        self.sampled_batches = {}
        self.sampled_scene = None
        self.scene_sample_at = float('-inf')

    def batch_change(self, kind, previous, maximum, retry):
        with self.batch_lock:
            row = self.batch_sizes.setdefault(kind, dict(retries=0))
            row['maximum'] = maximum
            if retry:
                row.update(previous=previous, reduced_to=maximum, retries=row['retries']+1)

    def batch_line(self):
        with self.batch_lock:
            return ', '.join(f"{kind} {v['previous']}→{v['reduced_to']} · effective {v['maximum']} · {v['retries']} retries"
                             for kind, v in sorted(self.batch_sizes.items()) if v['retries'])

    def _torch_sample(self):
        if self.gpu_run:
            try:
                return torch_memory()
            except Exception:
                pass
        return None

    def _remember_peaks(self, values):
        measured = {'process_bytes': values['process_bytes']}
        tensor = values['torch']
        if tensor is not None:
            measured.update(allocated_bytes=tensor['allocated_bytes'], reserved_bytes=tensor['reserved_bytes'])
        for name, value in measured.items():
            if value is not None:
                self.peaks[name] = max(self.peaks.get(name, 0), value)
        for index, device in values.get('devices', {}).items():
            self.device_peaks[index] = max(self.device_peaks.get(index, 0), device['used_bytes'])

    def _sample_loop(self):
        with ExitStack() as stack:
            try:
                read = stack.enter_context(driver_reader(self.executable))
            except Exception:
                # The allocator can still be sampled when the driver cannot be opened.
                read = lambda: ({}, None)
            while not self.closed:
                try:
                    devices, process = read()
                except Exception:
                    devices, process = {}, None
                values = dict(devices=devices, process_bytes=process, torch=self._torch_sample())
                with self.sample_lock:
                    if self.closed:
                        return
                    self.current = values
                    self.sampled_at = monotonic()
                    self._remember_peaks(values)
                if self.stop_requested.wait(LIVE_SAMPLE_SECONDS):
                    return

    @contextmanager
    def sampling(self):
        if self.enabled and self.gpu_run:
            self.sample_thread = Thread(target=self._sample_loop, name='recognition-vram', daemon=True)
            try:
                self.sample_thread.start()
            except (OSError, RuntimeError):
                self.sample_thread = None
        try:
            yield self
        finally:
            self.stop_sampling()

    def stop_sampling(self):
        if self.stop_requested.is_set():
            return
        self.stop_requested.set()
        if self.sample_thread:
            self.sample_thread.join(timeout=2.25)
        with self.sample_lock:
            self.closed = True

    def live_display(self):
        if not self.enabled or not self.gpu_run:
            return ''
        with self.sample_lock:
            if self.sampled_at is None:
                if self.sample_thread and self.sample_thread.is_alive():
                    return 'waiting for first sample'
                return 'measurement unavailable'
            values, sampled = self.current, self.sampled_at
            peak = self.peaks.get('process_bytes')
        devices = device_lines(values['devices']) or ['GPU n/a']
        parts = [f"process {gib(values['process_bytes'])}",
                 f"torch reserved {gib((values['torch'] or {}).get('reserved_bytes'))}"]
        if peak is not None:
            parts.append(f'process peak {gib(peak)}')
        parts.append(f'sample {max(0., monotonic()-sampled):.0f}s ago')
        details = ' · '.join(parts)
        return ('\n' if len(devices) > 1 else ' · ').join([*devices, details])

    def snapshot(self):
        with self.sample_lock:
            values = dict(self.current)
            if self.sampled_at is not None:
                values['process_sample_age_seconds'] = max(0., monotonic()-self.sampled_at)
        # Capture allocator changes immediately before/after model release.
        values['torch'] = self._torch_sample()
        return values

    def record(self, stage, point, *, scene=None):
        if self.enabled:
            self.report.optional('recognition_vram', self._record, stage, point, scene)

    def _record(self, stage, point, scene):
        if stage in ('faces', 'scene') and scene is None:
            if point == 'before_release':
                last, _ = self.sampled_batches.get(stage, (float('-inf'), False))
                now = monotonic()
                keep = now-last >= 10
                self.sampled_batches[stage] = (now if keep else last, keep)
            if not self.sampled_batches.get(stage, (0, False))[1]:
                return
        if scene is not None and scene != self.sampled_scene:
            now = monotonic()
            if now - self.scene_sample_at < 10:
                return
            self.sampled_scene, self.scene_sample_at = scene, now
        if stage == 'final' and point in ('after_release', 'release_deferred'):
            self.stop_sampling()
        values = self.snapshot()
        self.samples += 1
        key = stage + ':' + point
        # Keep only the last scene for each boundary in long runs.
        self.latest[key] = dict(values, scene=scene)
        with self.sample_lock:
            self._remember_peaks(values)
        # Observability must never commit a caller's tentative evidence writes.
        # The next boundary/final summary will persist the latest measurements.
        connection = getattr(self.database, 'connection', None)
        if not getattr(connection, 'in_transaction', False):
            self.database.progress(self.run, 'gpu_memory', self.summary())
        def size(value):
            return 'unavailable' if value is None else f'{value / 1048576:.1f} MiB'
        tensor = values['torch'] or {}
        line = (f'VRAM {stage} {point}' + (f' scene={scene}' if scene is not None else '') +
                f": process={size(values['process_bytes'])}"
                f" torch_allocated={size(tensor.get('allocated_bytes'))}"
                f" torch_reserved={size(tensor.get('reserved_bytes'))}")
        devices = values.get('devices', {})
        if self.report.verbose:
            self.report.detail(' · '.join([line, *device_lines(devices)]))
        elif (not devices and values['process_bytes'] is None and not tensor and not self.reported_unavailable
              and ('process_sample_age_seconds' in values or not self.sample_thread or not self.sample_thread.is_alive())):
            self.reported_unavailable = True
            self.report.write('VRAM measurement unavailable for this process.')

    def summary(self):
        with self.sample_lock:
            return dict(samples=self.samples, sampled_peak_bytes=dict(self.peaks),
                        sampled_device_peak_bytes=dict(self.device_peaks), latest=dict(self.latest))

    def peak_line(self):
        with self.sample_lock:
            if not (self.peaks or self.device_peaks):
                return ''
            parts = [f'GPU {index} {gib(used)}' for index, used in self.device_peaks.items()]
            parts += [f"process {gib(self.peaks.get('process_bytes'))}",
                      f"torch reserved {gib(self.peaks.get('reserved_bytes'))}"]
        return 'VRAM sampled peak ' + ' · '.join(parts)

    @contextmanager
    def phase(self, stage):
        self.record(stage, 'before')
        try:
            yield
        finally:
            self.record(stage, 'after')

    @pipeline_stage('model_release')
    def release(self, stage, callbacks, *, scene=None, stop=()):
        self.record(stage, 'before_release', scene=scene)
        try:
            # Never free resources retained by quarantined workers. The final
            # cleanup uses the same deferred-release mechanism as LazyBackend.
            actions = [(name, lambda action=action: shutdown.release(
                getattr(action, '__self__', action), action)) for name, action in callbacks]
            cleanup([*stop, *actions, ('reclaim unused GPU memory', self.reclaim)], report=self.report)
        finally:
            self.record(stage, 'release_deferred' if shutdown.busy() else 'after_release', scene=scene)

    def reclaim(self):
        shutdown.release(self, reclaim)
