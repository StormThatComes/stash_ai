"""Solver-wide admission limits, independent of recognition policy/YAML."""
from .resource_errors import ResourceLimit
from stash_ai.byte_units import mb_to_bytes
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
import os
from .available_memory import available as available_memory

_active = ContextVar('solver_execution', default=None)


@dataclass(frozen=True)
class Execution:
    cpus: int
    trials: int
    inner_workers: int
    memory_bytes: int
    trial_bytes: int
    profile: bool = False
    scheduling: str = 'batch'
    shared_input_bytes: int = 0
    available_memory_bytes: int | None = None
    memory_admission: str = 'explicit'
    requested_cpus: int | None = None
    requested_trials: int = 1
    available_cpus: int | None = None
    rebuild_memory_bytes: int | None = None
    configured_rebuild_memory_bytes: int | None = None

    def document(self):
        return asdict(self)

    def signature(self):
        result = self.document()
        result.pop('available_memory_bytes')
        for key in ('requested_cpus', 'requested_trials', 'available_cpus', 'configured_rebuild_memory_bytes'):
            result.pop(key)  # Diagnostics; only the effective plan affects replay.
        if self.memory_admission.startswith('automatic'):
            result.pop('memory_bytes')
            result['memory_admission'] = 'automatic'
        return result


def plan(config, options=None, *, source=None, scope=None, namespace=None):
    options = dict(options or {})
    allowed = {'cpus', 'trials', 'memory_bytes', 'profile', 'scheduling'}
    if options.keys() - allowed:
        raise ValueError('Unknown solver execution option.')
    available = max(1, getattr(os, 'process_cpu_count', os.cpu_count)() or 1)
    requested = options.get('cpus', min(16, available))
    requested_trials = trials = options.get('trials', 1)
    for name, value, high in (('cpus', requested, 16), ('trials', trials, 16)):
        if type(value) is not int or not 1 <= value <= high:
            raise ValueError(f'Solver {name} must be an integer in 1..{high}.')
    cpus = min(requested, available)
    settings = config.data['execution']
    # Trial history and inner replay pages now share one live working budget.
    # Keep conservative extra headroom for reference/plan/native allocations
    # not comprehensively covered by reservations. This is not an OS RSS cap.
    person = config.data['sapiensid']['execution']
    shared = 0
    face_bound = config.data['clustering']['max_reference_bytes']
    body_bound = person['reference_bytes']
    if source is not None:
        rows = 0
        if source.execute('PRAGMA user_version').fetchone()[0] >= 10:
            from .solver_scan_sizes import scoped
            shared, rows = scoped(source, scope, namespace)
        else:
            for table in ('observations', 'body_observations'):
                if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    amount, count = source.execute(f'SELECT COALESCE(SUM(COALESCE(length(embedding),0)+length(quality)+length(geometry)),0),COUNT(*) '
                        f'FROM {table} WHERE scan IN (SELECT id FROM scans WHERE scope=? AND namespace=?)', (scope, namespace)).fetchone()
                    shared += amount; rows += count
            if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='person_evidence'").fetchone():
                amount, count = source.execute('SELECT COALESCE(SUM(COALESCE(length(embedding),0)+length(metadata)),0),COUNT(*) '
                    'FROM person_evidence WHERE observation IN (SELECT o.id FROM observations o JOIN scans s ON s.id=o.scan '
                    'WHERE s.scope=? AND s.namespace=?)', (scope, namespace)).fetchone()
                shared += amount; rows += count
        # Bound materialized vectors, metadata and Python wrappers conservatively.
        evidence_bound = 16*shared + 4096*rows + 4*1024**2
        face_bound = min(face_bound, evidence_bound)
        body_bound = min(body_bound, evidence_bound)
    overhead = face_bound + body_bound + person['plan_bytes'] + settings['rebuild_queue_bytes']
    configured_rebuild = settings['rebuild_memory_bytes']
    trial_bytes = configured_rebuild + overhead
    available_ram = available_memory() if 'memory_bytes' not in options else None
    automatic = 'memory_bytes' not in options
    memory = options.get('memory_bytes', max(1, available_ram*4//5) if available_ram is not None else trial_bytes*trials)
    if type(memory) is not int or memory < 1:
        raise ValueError('Solver memory_bytes must be a positive integer.')
    # A configured maximum is not a minimum demand per trial. Share the global
    # budget, then enforce the effective cap in each worker (and the baseline).
    # One MiB is the configuration schema floor, not a guarantee the input fits:
    # a too-large replay still fails with a typed, detailed resource error.
    minimum_rebuild = min(configured_rebuild, 1024**2)
    rebuild = configured_rebuild
    if not (automatic and trials == 1):
        rebuild = min(configured_rebuild, max(minimum_rebuild, memory // trials - overhead))
    trial_bytes = rebuild + overhead
    memory_trials = max(1 if automatic else 0, memory // trial_bytes)
    admitted = min(trials, cpus, memory_trials)
    if admitted < requested_trials:
        reasons = []
        if cpus < requested_trials:
            reasons.append(f'CPU: budget={requested}, available={available}, effective={cpus}; '
                           f'at least {requested_trials} CPUs are required (one per trial)')
        if memory_trials < requested_trials:
            origin = (f'automatic: 80% of {available_ram / 1024**3:.2f} GiB available'
                      if automatic and available_ram is not None else 'explicit')
            reasons.append(f'RAM: budget={memory / 1024**3:.2f} GiB ({origin}), '
                           f'budget_bytes={memory}, '
                           f'per_trial={trial_bytes / 1024**3:.2f} GiB, '
                           f'required={trial_bytes * requested_trials / 1024**3:.2f} GiB '
                           f'({trial_bytes * requested_trials} bytes); permits {memory_trials} trials '
                           f'with minimum working budget={minimum_rebuild} bytes (not measured RSS)')
        raise ValueError(f'Cannot start {requested_trials} simultaneous solver trials: '
                         f'resources admit only {admitted}. ' + '; '.join(reasons) + '. '
                         'Adjust --solver-trials, --solver-cpus or --solver-memory-mb '
                         'to fit the available resources.')
    admission = ('automatic_serial_ceiling_exceeds_available' if memory < trial_bytes else 'automatic_available_memory') if automatic and available_ram is not None else ('automatic_memory_unavailable' if automatic else 'explicit')
    profile = options.get('profile', False)
    scheduling = options.get('scheduling', 'batch')
    if type(profile) is not bool or scheduling not in ('batch', 'async'):
        raise ValueError('Solver profile must be boolean; scheduling must be batch or async.')
    # Reserve one coordinator CPU inside each trial's allocation when possible.
    inner = max(1, cpus // trials - 1)
    return Execution(cpus, trials, inner, memory, trial_bytes, profile, scheduling, shared, available_ram, admission,
                     requested, requested_trials, available, rebuild, configured_rebuild)


def cli_options(args):
    """Keep the legacy serial execution unless a solver option was requested."""
    cpus = getattr(args, 'solver_cpus', None)
    trials = getattr(args, 'solver_trials', 1)
    memory = getattr(args, 'solver_memory_mb', None)
    profile = getattr(args, 'profile_solver', False)
    scheduling = getattr(args, 'solver_scheduling', 'batch')
    if cpus is None and trials == 1 and memory is None and not profile and scheduling == 'batch':
        return None
    options = dict(trials=trials, profile=profile, scheduling=scheduling)
    if cpus is not None:options['cpus'] = cpus
    if memory is not None:options['memory_bytes'] = mb_to_bytes(memory, name='--solver-memory-mb', minimum=1 / 1024**2)
    return options


def request_text(options, *, maximum):
    """Available before opening or copying the report snapshot."""
    settings = options or {}
    trials = settings.get('trials', 1)
    memory = settings.get('memory_bytes')
    detail = (f"cpus={settings.get('cpus', 'auto' if options is not None else 'configured_rebuild')} "
              f"trials={trials} scheduling={settings.get('scheduling', 'batch') if options is not None else 'serial'} "
              f"memory_gib={memory / 1024**3 if memory is not None else 'auto'} max_trials={maximum}; "
              'preparing report inputs; effective admission follows; baseline runs alone before candidate trials')
    if trials == 1:
        detail += '; use --solver-trials N for simultaneous candidate trials'
    return detail


def plan_text(execution, *, maximum):
    if execution is None:
        return (f'trials=1 scheduling=serial max_trials={maximum}; baseline runs alone before candidate trials; '
                'use --solver-trials N for simultaneous candidate trials')
    memory_limit = max(1, execution.memory_bytes // execution.trial_bytes)
    limits = []
    if execution.trials < execution.requested_trials:
        if execution.cpus == execution.trials:limits.append('cpu')
        if memory_limit == execution.trials:limits.append('memory')
    detail = (f'cpus={execution.cpus} trials={execution.trials} requested_trials={execution.requested_trials} '
              f'inner_workers={execution.inner_workers} scheduling={execution.scheduling} '
              f'memory_admission={execution.memory_admission} '
              f'memory_budget_gib={execution.memory_bytes / 1024**3:.2f} '
              f'trial_memory_gib={execution.trial_bytes / 1024**3:.2f} '
              f'rebuild_memory_gib={(execution.rebuild_memory_bytes or 0) / 1024**3:.2f} '
              f'configured_rebuild_memory_gib={(execution.configured_rebuild_memory_bytes or 0) / 1024**3:.2f} '
              f'limited_by={",".join(limits) or "none"} max_trials={maximum}; '
              'baseline runs alone before candidate trials; trial memory is admission accounting, not measured RSS')
    if execution.requested_trials == 1:
        detail += '; use --solver-trials N for simultaneous candidate trials'
    return detail


def current():
    return _active.get()


@contextmanager
def scope(value):
    token = _active.set(value)
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api='blas') if value is not None else nullcontext():
            yield value
    finally:
        _active.reset(token)


def exclusive_phase():
    """Give the only running evaluation the CPU allocation, keeping per-trial RAM."""
    runtime = current()
    if runtime is None:
        return nullcontext()
    return scope(replace(runtime, trials=1, inner_workers=max(1, runtime.cpus - 1)))


def chunks(items, cost, *, target, maximum):
    """Bounded cost-balanced jobs; an oversized item must use a serial path."""
    batch, used = [], 0
    for item in items:
        amount = cost(item)
        if type(amount) is not int or amount < 0 or amount > maximum:
            raise ResourceLimit('Work item exceeds the admitted job budget.')
        if batch and used + amount > min(target, maximum):
            yield batch
            batch, used = [], 0
        batch.append(item)
        used += amount
    if batch:
        yield batch
