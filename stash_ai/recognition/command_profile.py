"""Bounded aggregate profile shared by recognition run and the merge solver."""
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from math import ceil
import os
from pathlib import Path
import platform
from threading import Event, Lock, Thread, get_ident
from time import perf_counter

from .profiling import file_profile
from .profile_resources import resources

SAMPLE_SECONDS = 1.0
MAX_STAGES = 256
# Pixel tasks alone get a bounded histogram. Sixteen buckets per doubling
# keep the upper bound within 4.5% for intervals above one microsecond.
_PIXEL_SECONDS = tuple(1e-6 * 2**(i/16) for i in range(513))


@dataclass
class Stage:
    calls: int = 0
    errors: int = 0
    seconds: float = 0.
    minimum: float = float('inf')
    maximum: float = 0.
    samples: int = 0
    peaks: dict = field(default_factory=dict)
    usage: Counter = field(default_factory=Counter)
    pixel_times: Counter = field(default_factory=Counter)

    def finish(self, seconds, failed):
        self.calls += 1
        self.errors += int(failed)
        self.seconds += seconds
        self.minimum = min(self.minimum, seconds)
        self.maximum = max(self.maximum, seconds)

    def observe(self, gauges):
        self.samples += 1
        for key, value in gauges.items():
            self.peaks[key] = max(self.peaks.get(key, 0), value)

    def merge(self, other):
        self.calls += other.calls
        self.errors += other.errors
        self.seconds += other.seconds
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)
        self.samples += other.samples
        for key, value in other.peaks.items():
            self.peaks[key] = max(self.peaks.get(key, 0), value)
        self.usage.update(other.usage)
        self.pixel_times.update(other.pixel_times)

    def percentile_upper(self, percentile):
        rank = (self.calls * percentile + 99) // 100
        for index, count in sorted(self.pixel_times.items()):
            rank -= count
            if rank <= 0:
                upper = _PIXEL_SECONDS[index] if index < len(_PIXEL_SECONDS) else self.maximum
                return ceil(min(upper, self.maximum) * 1e6) / 1e6

    def document(self):
        row = dict(calls=self.calls, errors=self.errors, total_s=round(self.seconds, 6))
        if self.calls:
            row.update(min_s=round(self.minimum, 6), mean_s=round(self.seconds / self.calls, 6),
                       max_s=round(self.maximum, 6))
        if self.peaks:
            row.update(resource_samples=self.samples, peak=self.peaks)
        if self.usage:
            row['usage'] = {key: round(value, 6) for key, value in self.usage.items()}
        if self.pixel_times and self.pixel_times.total() == self.calls:
            row.update(p50_upper_s=self.percentile_upper(50), p95_upper_s=self.percentile_upper(95))
        return row


class Capture:
    def __init__(self, probe):
        self.probe = probe
        self.owner = get_ident()
        self.lock, self.probe_lock = Lock(), Lock()
        self.stages, self.workers = defaultdict(Stage), defaultdict(Stage)
        self.active, self.boundaries = Counter(), Counter()
        self.closed = False
        self.solver_execution = None
        self.inference_profile = None
        self.run_diagnostics = None
        self.sapiens_pose = None
        self.review = None

    @staticmethod
    def key(table, name):
        if len(name) > 96 or (name not in table and len(table) >= MAX_STAGES - 1):
            return 'other'
        return name

    def sample(self):
        # The caller owns probe_lock. Frame timers can run during the OS query.
        with self.lock:
            if self.closed:
                return {}
            active = tuple(self.active)
            boundaries = tuple(self.boundaries)
        started = perf_counter()
        failed = False
        try:
            gauges, delta = self.probe.read()
        except Exception:
            # Optional platform counters can disappear while a driver or worker exits.
            failed = True
            gauges, delta = {}, {}
        with self.lock:
            if self.review is not None:
                self.review.sample(gauges,active,failed)
            self.stages['Profile resource sampling'].finish(perf_counter() - started, failed)
            for name in active:
                if gauges:
                    self.stages[name].observe(gauges)
            for name in boundaries:
                self.stages[name].usage.update(delta)
            pose = self.sapiens_pose
            if pose is not None:
                pose.observe(gauges)
        return gauges

    def gauge(self, name, value):
        with self.lock:
            if self.closed:
                return
            for key in self.active:
                peaks = self.stages[key].peaks
                peaks[name] = max(value, peaks.get(name, 0))

    @contextmanager
    def stage(self, name, *, boundary=False):
        if get_ident() != self.owner:
            name = 'thread/' + name
        guard = self.probe_lock if boundary else nullcontext()
        with guard:
            gauges = self.sample() if boundary else None
            with self.lock:
                row = None
                if not self.closed:
                    key = self.key(self.stages, name)
                    row = self.stages[key]
                    self.active[key] += 1
                    if boundary:
                        self.boundaries[key] += 1
                        row.observe(gauges)
        if row is None:
            yield
            return
        started = perf_counter()
        failed = False
        try:
            yield
        except (StopIteration, StopAsyncIteration):
            raise
        except BaseException:
            failed = True
            raise
        finally:
            elapsed = perf_counter() - started
            with guard:
                if boundary:
                    self.sample()
                with self.lock:
                    if not self.closed:
                        row.finish(elapsed, failed)
                        if self.review is not None:
                            self.review.finish(key,elapsed,failed)
                        if key.startswith(('pixel_wait/', 'pixel_work/', 'thread/pixel_work/', 'thread/pixel_wait/')):
                            row.pixel_times[bisect_left(_PIXEL_SECONDS, elapsed)] += 1
                    self.active[key] -= 1
                    if not self.active[key]:
                        del self.active[key]
                    if boundary:
                        self.boundaries[key] -= 1
                        if not self.boundaries[key]:
                            del self.boundaries[key]

    def merge_worker(self, stages):
        for name, row in stages.items():
            key = self.key(self.workers, name)
            self.workers[key].merge(row)

    @contextmanager
    def recording(self, name):
        stop = Event()
        def poll():
            while not stop.wait(SAMPLE_SECONDS):
                with self.probe_lock:
                    self.sample()
        thread = Thread(target=poll, name='recognition-profile', daemon=True)
        thread.start()
        token = file_profile.set(self)
        try:
            with self.stage(name, boundary=True):
                yield self
        finally:
            stop.set()
            thread.join()
            with self.probe_lock, self.lock:
                self.closed = True
            file_profile.reset(token)


@contextmanager
def collect(config, name, *, include_scratch=True):
    with resources(config.database, include_scratch=include_scratch) as probe:
        with Capture(probe).recording(name) as capture:
            yield capture


def worker(function, task):
    with collect(task.config, 'Worker trial', include_scratch=False) as capture:
        try:
            result = function(task)
        except BaseException as error:
            error.worker_stage_profile = capture.stages
            raise
    result['_worker_stage_profile'] = capture.stages
    return result


def destination(args, config):
    from .work_locations import validate_outputs
    path = args.profile_json.expanduser().resolve()
    validate_outputs(config, (path,))
    checkpoint = getattr(args, 'checkpoint', None)
    others = [config.source_path, config.database, config.names_path, getattr(args, 'solver_validation', None),
              getattr(args, 'output', None),
              getattr(args, 'yaml_output', None), checkpoint]
    others.extend(Path(str(config.database) + suffix) for suffix in ('-wal', '-shm', '-journal'))
    if checkpoint and not getattr(args, 'yaml_output', None):
        others.append(checkpoint.with_name(checkpoint.name + '.best.yml'))
    reserved = {path, Path(str(path) + '.lock')}
    if any(Path(other).expanduser().resolve() in reserved for other in others if other):
        raise ValueError('--profile-json requires a new file separate from inputs and other outputs.')
    return path


def execute(args, config, action):
    from stash_ai.reports.io import ReservedJsonReport
    from stash_ai.runtime.cleanup import cleanup
    code = None
    status = 'failed'
    with ReservedJsonReport(destination(args, config)) as output:
        capture = None
        try:
            with collect(config, 'Command') as capture:
                code = action()
            status = 'completed' if code == 0 else 'interrupted' if code == 130 else 'incomplete'
            return code
        except KeyboardInterrupt:
            status = 'interrupted'
            raise
        finally:
            if capture is not None:
                document = dict(format=1, command=args.command, outcome=status, exit_code=code,
                    platform=platform.system(), python=platform.python_version(), sample_interval_s=SAMPLE_SECONDS,
                    logical_cpus=os.cpu_count(),
                    timing_scope='Inclusive host wall seconds. Nested stages and concurrent workers can overlap.',
                    resource_scope='Sampled process tree. CPU and I/O deltas cover major phases. '
                        'NVML device usage includes other processes. Unavailable measurements are omitted.',
                    execution={key: config.data['execution'][key] for key in
                               ('rebuild_workers', 'rebuild_native_threads', 'rebuild_storage', 'scan_cpu_workers')},
                    stages={name: row.document() for name, row in capture.stages.items()},
                    solver_worker_stages={name: row.document() for name, row in capture.workers.items()})
                if capture.run_diagnostics is not None:
                    document['run_diagnostics'] = capture.run_diagnostics
                if capture.inference_profile is not None:
                    document['inference_profile'] = capture.inference_profile
                    if 'sapiens_pose' in capture.inference_profile:
                        from .sapiens_pose_profile import settings
                        capture.inference_profile['sapiens_pose']['settings'] = settings(config)
                if capture.solver_execution is not None:
                    document['solver_execution'] = capture.solver_execution
                cleanup([partial(output.publish, document)])
