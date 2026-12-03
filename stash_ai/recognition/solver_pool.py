"""Bounded spawned trials; only the caller applies results and writes journals."""
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import AbstractContextManager, nullcontext
from queue import Empty
from .profiling import file_profile, file_stage
import multiprocessing
import signal
import time

_cancel = None
_updates = None
_context = None
_reuse = None
_delta_directory = None


def initialize(event, updates=None, context=None, images=None, slots=None, delta_directory=None, cpu_state=None):
    global _cancel, _updates, _context, _reuse, _delta_directory
    _delta_directory = delta_directory
    from .solver_cpu_loans import initialize as cpu_initialize
    cpu_initialize(cpu_state)
    import os
    if root := os.environ.get('RECOGNITION_WORK_ROOT'):
        from .work_locations import set_sqlite_work
        set_sqlite_work(root)
    if _reuse is not None:_reuse.close()
    from .solver_worker_reuse import Reuse
    from multiprocessing.util import Finalize
    _reuse=Reuse()
    Finalize(_reuse,_reuse.close,exitpriority=10)
    from stash_ai.runtime.cancellation import Cancellation
    # Ctrl-C belongs to the coordinator; children receive cooperative cancellation.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _cancel = Cancellation()
    _cancel.event = event
    _updates = updates
    from .solver_images import worker
    worker(images)
    _context = context
    if slots is not None:
        from .solver_slot_index import open_maps
        db, observations, baseline = open_maps(slots)
        Finalize(_reuse, db.close, exitpriority=9)
        _context = dict(context, observations=observations, baseline_predictions=baseline)
    if updates is not None:
        # Best-effort telemetry must never delay worker shutdown on a full pipe.
        updates.cancel_join_thread()


def work(request):
    from stash_ai.runtime.cancellation import use
    from .solver_trial import evaluate, Task, restore
    from .solver_progress import LiveProgress
    telemetry = LiveProgress(request.name, _updates) if _updates is not None else nullcontext(None)
    with use(_cancel), telemetry as progress:
        if isinstance(request, Task):
            if progress:
                progress.starting('Restore trial inputs')
            request = restore(request, _context)
        if progress:
            progress.starting('Prepare worker cache')
        reused = _reuse.prepare(request) if _reuse is not None else False
        try:
            from .solver_cpu_loans import active
            from .solver_delta_transport import worker_target
            settings = request.config.data['execution']
            target = (worker_target(_delta_directory, min(settings['replay_snapshot_bytes'], settings['rebuild_scratch_bytes']))
                      if _delta_directory is not None else nullcontext())
            with active(), target:
                result = evaluate(request, progress=progress)
            result['worker_cache_reused'] = reused
            return result
        finally:
            if _reuse is not None:
                _reuse.completed()


def profiled_work(task):
    from .command_profile import worker
    return worker(work, task)


class Trials(AbstractContextManager):
    def __init__(self, execution, factory, context, journal=None, progress=None):
        self.execution, self.factory, self.context, self.journal = execution, factory, context, journal
        from weakref import WeakValueDictionary
        self.open_deltas = WeakValueDictionary()
        self.pending, self.ready = OrderedDict(), {}
        self.progress, self.last_progress = progress, 0.
        self.history = list(journal.document.get('schedule', ())) if journal else []
        self.cursor = 0
        self.executor = None
        context_mp = multiprocessing.get_context('spawn')
        self.event = context_mp.Event()
        self.telemetry = progress is not None and getattr(progress, 'telemetry_enabled', True)
        self.updates = context_mp.Queue(maxsize=execution.trials * 4) if self.telemetry else None
        self.snapshots, self.dispatched = {}, {}
        self.process_samples = OrderedDict()
        self.wait_reason = ''
        self.retired = 0
        self.started = time.monotonic()
        self.peak = 0
        from pathlib import Path
        from .solver_shared import Arrays
        self.shared_directory = str(Path(context['seed_path']).parent/'numerical')
        from tempfile import TemporaryDirectory
        self.delta_workspace = TemporaryDirectory(prefix='prediction-deltas-', dir=Path(context['seed_path']).parent)
        self.delta_directory = Path(self.delta_workspace.name)
        self.cpu_state = context_mp.Array('i', (execution.cpus - execution.trials, 0, 0))
        self.shared_bytes = min(execution.memory_bytes // 16, 1024**3)
        if not Arrays.prepare(self.shared_directory):
            self.shared_directory = None
            self.shared_bytes = 0

    def __enter__(self):
        return self

    def event_record(self, kind, name):
        if self.journal:
            self.journal.schedule(kind, name)

    def dispatch(self, name, settings, *, restored=False):
        with self.journal.events.group() if self.journal else nullcontext():
            self._dispatch(name, settings, restored=restored)

    def _dispatch(self, name, settings, *, restored=False):
        from .trial_evaluation import settings_for_replay
        settings = settings_for_replay(settings, self.execution)
        if name in self.pending:
            raise ValueError('Duplicate pending trial.')
        if self.progress:
            self.progress(name, 'start', None)
        future = None
        completed = self.journal and name in self.journal.records
        if self.journal:
            status = self.journal.document.get('tasks', {}).get(name, {}).get('status', 'completed') if completed else 'queued'
            self.journal.task(name, settings, status)
        cached = self.journal.raw_result(name, settings) if self.journal else None
        if cached is not None:
            self.ready[name] = dict(cached, recovered_evaluation=True)
        if not completed and cached is None:
            from dataclasses import replace
            from .solver_trial import split
            request = replace(self.factory(name, settings, self.context),
                shared_directory=self.shared_directory, shared_bytes=self.shared_bytes)
            context, task = split(request)
            if self.executor is None:
                from .solver_images import current
                from .solver_slot_index import build
                images = current()
                slots = None
                from .solver_slot_index import Slots
                if isinstance(context['observations'], Slots):
                    slots = images.directory / 'observations.sqlite'
                elif images is not None and context.get('baseline_predictions') is not None:
                    slots = build(images, context['observations'], context['baseline_predictions'])
                if slots is not None:
                    context = {key: value for key, value in context.items()
                               if key not in ('observations', 'baseline_predictions')}
                self.executor = ProcessPoolExecutor(max_workers=self.execution.trials,
                    mp_context=multiprocessing.get_context('spawn'), initializer=initialize,
                    initargs=(self.event, self.updates, context, images, slots, self.delta_directory, self.cpu_state))
            future = self.executor.submit(profiled_work if file_profile.get() is not None else work, task)
        self.pending[name] = settings, future
        self.dispatched[name] = time.monotonic()
        self.peak = max(self.peak, len(self.pending))
        if self.journal and not completed:
            self.journal.task(name, settings, 'running' if future else 'queued')
        if not restored:
            self.event_record('dispatch', name)

    def harvest(self, *, stopping=False):
        if not stopping:
            self.drain_updates()
        for name, (settings, future) in self.pending.items():
            if future is not None and future.done() and name not in self.ready:
                try:
                    result = future.result()
                except BaseException as error:
                    if stages := getattr(error, 'worker_stage_profile', None):
                        file_profile.get().merge_worker(stages)
                        del error.worker_stage_profile
                    if stopping:
                        continue
                    raise
                if stages := result.pop('_worker_stage_profile', None):
                    file_profile.get().merge_worker(stages)
                self.ready[name] = result
                if self.journal:
                    self.journal.save_raw_result(name, settings, result, delta_directory=self.delta_directory)
                if self.telemetry and not stopping:
                    first = next(iter(self.pending))
                    waiting = first if self.execution.scheduling == 'batch' and first != name else None
                    elapsed = result.get('elapsed_seconds', time.monotonic()-self.dispatched[name])
                    state = 'failed' if result.get('failed') else 'finished'
                    detail = f"evaluation={state} elapsed={elapsed:.1f}s awaiting_application"
                    if waiting:
                        detail += f' waiting_for={waiting}'
                    self.progress(name, 'ready', dict(text=detail,
                        compact='ready · waiting for ' + waiting if waiting else 'ready · awaiting application'))
        if not stopping:
            self.report_status()

    def unpack(self, result, *, remove=False):
        from .solver_delta_transport import Delta
        delta = result.get('prediction_delta')
        if not isinstance(delta, Delta):
            return result
        directory = self.journal.directory if delta.journal else self.delta_directory
        from .solver_delta_transport import DiskChanges
        values = delta.read(directory, indexed=True)
        if isinstance(values, DiskChanges):
            self.open_deltas[id(values)] = values
        if remove and not delta.journal:
            (self.delta_directory/delta.filename).unlink()
        return dict(result, prediction_delta=values)

    def drain_updates(self):
        if self.updates is None:
            return
        # Bounded drain: a busy producer cannot starve scheduling/cancellation.
        for _ in range(self.execution.trials * 4):
            try:
                name, snapshot = self.updates.get_nowait()
            except Empty:
                break
            if snapshot.get('resources') and snapshot.get('pid') is not None:
                pid = snapshot['pid']
                self.process_samples[pid] = (snapshot.get('reported', snapshot['updated']), snapshot['resources'])
                self.process_samples.move_to_end(pid)
                while len(self.process_samples) > self.execution.trials:
                    self.process_samples.popitem(last=False)
            if name in self.pending and name not in self.ready:
                self.snapshots[name] = snapshot

    def report_status(self):
        now = time.monotonic()
        if not self.telemetry or not self.pending or now - self.last_progress < 5:
            return
        from .solver_progress import worker_text
        self.last_progress = now
        ready = {n for n, (_, f) in self.pending.items() if n in self.ready or f is None}
        running = set(self.pending).intersection(self.snapshots) - ready
        waiting = next(iter(self.pending)) if self.execution.scheduling == 'batch' else 'any completed trial'
        idle = max(0, self.execution.trials - len(self.pending))
        occupied = f'Pool {len(running)} running · {len(self.pending)-len(running)-len(ready)} starting · {len(ready)} ready'
        if idle and self.wait_reason:
            occupied += f' · {idle} idle: {self.wait_reason}'
        self.progress('workers', 'pool', dict(compact=occupied, process_samples=dict(self.process_samples), text=(
            f'running={len(running)} queued/starting={len(self.pending)-len(running)-len(ready)} '
            f'ready={len(ready)} retired={self.retired} limit={self.execution.trials} '
            f'elapsed={now-self.started:.0f}s scheduling={self.execution.scheduling} waiting_for={waiting}')))
        for name in self.pending:
            if name in ready:
                text = 'result ready; awaiting application'
            elif name in running:
                text = worker_text(self.snapshots[name], now)
            else:
                text = f'queued/starting elapsed={now-self.dispatched[name]:.0f}s; worker start not yet observed'
            brief = 'queued / starting'
            if name in ready:
                brief = ('ready · waiting for ' + waiting if self.execution.scheduling == 'batch'
                         and name != waiting else 'ready · awaiting application')
            self.progress(name, 'status', dict(text=text, compact=brief,
                          snapshot=self.snapshots.get(name) if name in running else None))

    def retire(self, name, *, restored=False):
        settings, future = self.pending[name]
        while future is not None and not future.done():
            self.harvest()
            with file_stage('Wait for trial workers'):
                wait((future,), timeout=.2)
        self.harvest()
        if not restored:
            self.event_record('retire', name)
        del self.pending[name]
        self.snapshots.pop(name, None)
        self.dispatched.pop(name, None)
        self.retired += 1
        return name, settings

    def entries(self, source):
        source = iter(source)
        # Reconstruct exactly the original dispatch/retirement order, including
        # async completion order. Unfinished requests are evaluated again.
        for event in self.history:
            if event['kind'] == 'dispatch':
                proposal = next(source)
                # Drain barriers do not dispatch a task. During reconstruction
                # the intervening retire events may already have been applied.
                while proposal is None:
                    proposal = next(source)
                name, settings = proposal
                if name != event['name']:
                    raise ValueError('Checkpoint dispatch reconstruction diverged.')
                self.dispatch(name, settings, restored=True)
            elif event['kind'] == 'retire':
                yield self.retire(event['name'], restored=True)
            else:
                raise ValueError('Invalid checkpoint schedule event.')
        exhausted = False
        while self.pending or not exhausted:
            independent = getattr(self.factory, 'independent', False)
            if not exhausted:
                # Completed later trials no longer occupy CPU. Keep their
                # results bounded and preserve canonical batch retirement.
                capacity = self.execution.trials
                if independent:
                    self.harvest()
                    capacity += min(self.execution.trials, sum(n in self.ready for n in self.pending))
                while not exhausted and len(self.pending) < capacity:
                    try:
                        proposal = next(source)
                        if proposal is None:
                            if not self.pending:
                                raise ValueError('Solver requested results without pending trials.')
                            self.wait_reason = 'search needs pending results'
                            break
                        self.wait_reason = ''
                        name, settings = proposal
                    except StopIteration:
                        exhausted = True
                        self.wait_reason = 'no further proposals'
                        break
                    self.dispatch(name, settings)
            if not self.pending:
                break
            name = next(iter(self.pending))
            if self.execution.scheduling == 'async':
                while True:
                    self.harvest()
                    available = [n for n, (_, f) in self.pending.items() if f is None or f.done()]
                    if available:
                        name = available[0]
                        break
                    with file_stage('Wait for trial workers'):
                        wait([f for _, f in self.pending.values()], timeout=.2, return_when=FIRST_COMPLETED)
            elif independent and self.pending[name][1] is not None and not self.pending[name][1].done():
                active = [future for _, future in self.pending.values() if future is not None and not future.done()]
                if active:
                    with file_stage('Wait for trial workers'):
                        wait(active, timeout=.2, return_when=FIRST_COMPLETED)
                    if not self.pending[name][1].done() and not self.wait_reason and not exhausted:
                        continue
            yield self.retire(name)

    def __exit__(self, *error):
        try:
            try:
                # Persist completed-but-not-yet-applied results before cancelling.
                self.harvest(stopping=bool(error[0]))
            finally:
                self.event.set()
                for name, (settings, future) in self.pending.items():
                    if future:
                        future.cancel()
                    if self.journal:
                        self.journal.task(name, settings, 'interrupted')
                if self.executor and self.telemetry and self.pending:
                    self.progress('workers', 'pool', dict(text='cancelling pending trials; waiting for worker shutdown'))
        finally:
            try:
                if self.executor:
                    from .solver_shutdown import shutdown
                    shutdown(self.executor, stopping=bool(error[0] or self.pending))
            finally:
                if self.updates is not None:
                    self.updates.close()
                    self.updates.join_thread()
                for delta in list(self.open_deltas.values()):
                    delta.close()
                self.delta_workspace.cleanup()
