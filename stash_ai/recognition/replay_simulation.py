"""Full production retuning on a consistent, read-only retained VTT snapshot."""
from .resource_errors import ResourceLimit
from collections import Counter, defaultdict
from contextlib import closing, nullcontext, contextmanager
from types import SimpleNamespace
import time
import sqlite3
import tempfile
from contextvars import ContextVar

_prepared_sources = ContextVar('recognition_prepared_sources', default=())

from .config import plain
from .database import FaceDatabase, encoded
from .evaluation_scenarios import copy_history
from .fragmentation_report import _open_readonly
from .models import namespace
from .offline_evaluation import _create_private_schema, _ram, _selection
from .rebuild import rebuild_selected
from .scanning import scan_identity
from .person_signal import coverage, same_contract
from .profiling import file_stage


def impact(before, after):
    """Linear partition comparison, independent of UUID spelling; no truth claim."""
    common = before.keys() & after.keys()
    cells, left, right = Counter(), Counter(), Counter()
    for key in common:
        a, b = before[key], after[key]
        if a is not None and b is not None:
            cells[a, b] += 1
            left[a] += 1
            right[b] += 1
    def pairs(counts):
        return sum(n*(n-1)//2 for n in counts.values())
    shared = pairs(cells)
    return dict(common_observations=len(common),
        newly_joined_pairs=pairs(right)-shared, split_pairs=pairs(left)-shared,
        coverage_gained=sum(before[k] is None and after[k] is not None for k in common),
        coverage_lost=sum(before[k] is not None and after[k] is None for k in common),
        assigned=sum(p is not None for p in after.values()),
        identities=len(set(after.values())-{None}))


@contextmanager
def prepared_history(db, config, scope, ns, installation, *, excluded_scenes=()):
    """One disk-backed immutable seed; each experiment still gets fresh RAM."""
    if not excluded_scenes and any(source is db and key == (scope, ns, installation) for source, key in _prepared_sources.get()):
        yield db
        return
    from .scratch_space import scope as scratch_scope, directory as owned_directory
    from .disk_budget import reserve_file
    from pathlib import Path
    with scratch_scope(config) as work_budget, owned_directory(prefix='recognition-replay-') as directory:
        with closing(sqlite3.connect(directory+'/seed.sqlite3')) as seed:
            seed.execute('PRAGMA cache_size=-2048')
            page_size = seed.execute('PRAGMA page_size').fetchone()[0]
            seed_path = Path(directory)/'seed.sqlite3'
            cap = min(work_budget.limit, config.data['execution']['replay_snapshot_bytes'])
            with reserve_file(seed_path, cap) as grant:
                if grant < 65536:
                    raise ResourceLimit(f'Insufficient space for the replay snapshot at {seed_path}: {grant} bytes.')
                seed.execute(f"PRAGMA max_page_count={grant//page_size}")
                try:
                    _create_private_schema(seed)
                    seed.execute('INSERT INTO metadata VALUES (?,?)', ('installation', installation))
                    from .snapshot_import import bulk
                    with bulk(seed):
                        hidden = [dict(scene=scene) for scene in excluded_scenes]
                        copy_history(db, seed, hidden, scope, ns, commit=False, pack_revisions=True)
                    from .snapshot_vectors import install as expose_vectors
                    expose_vectors(seed)
                    statistics = dict(embedding_bytes=sum(seed.execute(
                        f'SELECT COALESCE(SUM(length(embedding)),0) FROM {table}').fetchone()[0]
                        for table in ('observations','person_evidence','body_observations')))
                    seed.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('replay-input-statistics', encoded(statistics)))
                    seed.commit()
                    size = seed.execute('PRAGMA page_count').fetchone()[0]*seed.execute('PRAGMA page_size').fetchone()[0]
                except sqlite3.OperationalError as error:
                    if getattr(error, 'sqlite_errorcode', None) == sqlite3.SQLITE_FULL:
                        raise ResourceLimit(f'Retained snapshot exceeds the admitted {grant} bytes at {seed_path}.',
                            limit=grant) from error
                    raise
                if size > config.data['execution']['replay_snapshot_bytes']:
                    raise ResourceLimit(f'Retained snapshot exceeds the admitted {grant} bytes at {seed_path}.')
            work_budget.set(str(seed_path), size)
            seed.execute('PRAGMA query_only=ON')
            token = _prepared_sources.set((*_prepared_sources.get(), (seed, (scope, ns, installation))))
            try:
                from .replay_signature import immutable_scope
                from .replay_scan_inputs import snapshot_hashes
                with immutable_scope(seed, snapshot_hashes(db, seed)):
                    yield seed
            finally:
                _prepared_sources.reset(token)
                work_budget.set(str(seed_path), 0)


def replay(config, variants, **kwargs):
    from .run_cache import scope
    with scope(config):
        return _replay(config,variants,**kwargs)


@contextmanager
def prepared_replay(db, config, scope, ns, installation, reuse_history, progress, solver=False):
    from contextlib import ExitStack
    from .solver_progress import heartbeat
    with ExitStack() as stack:
        with file_stage('Prepare immutable replay inputs', boundary=True), heartbeat('initialization', progress, 'Prepare immutable replay inputs'):
            seed = stack.enter_context(prepared_history(db, config, scope, ns, installation)) if reuse_history else None
        if solver:
            from .solver_images import session
            stack.enter_context(session(seed, config.data['execution']['replay_snapshot_bytes']))
        yield seed


def _replay(config, variants, *, scenes=None, scope=None, source=None, consume=None, variant_stream=None, inspect_trial=None,
            progress=None, allow_partial_selection=False, reuse_history=True, restore_trial=None, record_trial=None,
            prepared_selection=None, trial_error=None, lifecycle=None, parallel_request=None, parallel_accept=None, journal=None,
            compact_trial_reports=False, followup_variants=None, trial_context=None, input_control=None, prepare_private_trial=None):
    """Stream one trial at a time; retain only baseline and compact summaries.

    Existing bindings/history seed each independent trial. Production rebuild
    recomputes selected assignments; no candidate is seeded from another trial.
    A consumer can reduce predictions without retaining N copies of the corpus.
    Serial callers may generate followup_variants from their record_trial results.
    These use the same baseline, snapshot and contract checks as initial variants.
    """
    def finish_trial(name, item):
        if lifecycle is not None:
            lifecycle.finish(name, item)
        if progress:
            progress(name, 'failed' if item.get('failed') else 'complete', item)

    if (trial_context or prepare_private_trial) and (parallel_request or restore_trial or variant_stream):
        raise ValueError('Stage interventions require fresh serial trials.')
    ns = namespace(config)
    for name, variant in variants.items():
        if not isinstance(name, str) or not name or name == 'baseline':
            raise ValueError('Simulation names must be nonempty and distinct from baseline.')
        if namespace(variant) != ns or scan_identity(variant, ns) != scan_identity(config, ns) or not same_contract(config,variant):
            raise ValueError('Simulation variants must preserve model, person and VTT scan contracts.')
    with (closing(_open_readonly(config.database)) if source is None else nullcontext(source)) as db:
        inputs = {}
        if prepared_selection is None:
            scope, scans = _selection(db, config, scenes, scope, allow_partial=allow_partial_selection, diagnostics=inputs)
        else:
            scope, scans, inputs = prepared_selection
        installation = FaceDatabase.installation.fget(SimpleNamespace(connection=db))
        result = dict(format=1, kind='recognition_replay_simulation', source_read_only=True,
            source='retained_vtt_embeddings', scope=scope, selection=[s['scene'] for s in scans],
            starting_state='frozen_retained_history_and_bindings', input_selection=inputs, trials={},
            limitations=['Partition changes are not false-merge or accuracy estimates without explicit truth.',
                'Results apply to this retained snapshot and joint selection, not future media or other import orders.',
                'Runtime excludes model inference and media loading; each trial uses fresh RAM databases.'])
        if not inputs['complete_scope']:
            result['limitations'].append('Excluded scenes were not replayed. Recommendations cover only selection; '
                'a run including excluded or recollected scenes requires revalidation.')
        if compact_trial_reports:
            result['trial_report_encoding'] = 'baseline-identities-delta-v1'
        if not scans:
            result['stop_reason'] = 'no_compatible_scans'
            return result
        baseline = None
        comparisons = None
        wall_started = time.perf_counter()
        from itertools import chain
        stream = variant_stream() if variant_stream is not None else variants.items()
        if followup_variants is not None:
            stream = chain(stream, followup_variants())
        seen_names = {'baseline'}
        preparation_started = time.perf_counter()
        from contextlib import ExitStack
        from .solver_images import current as images
        from .solver_slot_index import coordinator, apply_baseline, Slots
        with prepared_replay(db, config, scope, ns, installation, reuse_history, progress, solver=variant_stream is not None) as seed, ExitStack() as maps:
            if variant_stream is not None and images() is not None:
                observations, retained = maps.enter_context(coordinator(images(), seed, config, scans))
            else:
                observations = {r['id']: r['scene'] for r in db.execute(
                    'SELECT o.id,s.scene FROM observations o JOIN scans s ON s.id=o.scan '
                    'WHERE o.scan IN (SELECT value FROM json_each(?))', (encoded([s['id'] for s in scans]),))}
                from .body_reports import observations as body_observations, members as body_members, report as body_report
                observations.update(body_observations(db,config,[s['id'] for s in scans]))
                retained = dict.fromkeys(observations)
                retained.update((r[0], r[1]) for r in db.execute('SELECT observation,person FROM members') if r[0] in observations)
                retained.update((k,v) for k,v in body_members(db,config).items() if k in observations)
            from .solver_execution import current as solver_execution, exclusive_phase
            from .solver_pool import Trials
            runtime = solver_execution()
            if runtime and runtime.profile:
                result['performance'] = dict(input_preparation_seconds=time.perf_counter()-preparation_started,
                                             consume_seconds=0.,journal_seconds=0.)
            context = dict(seed_path=seed.execute('PRAGMA database_list').fetchone()[2],
                installation=installation, scans=scans, observations=observations) if parallel_request else None
            manager = Trials(runtime, parallel_request, context, journal, progress) if parallel_request else nullcontext(None)
            try:
                with manager as pool:
                    yield_entries = pool.entries(stream) if pool else stream
                    result['execution'] = runtime.document() if runtime else None
                    if progress and not inputs['complete_scope']:
                        progress('inputs', f"partial scope: {inputs['selected_scene_count']}/{inputs['latest_scene_count']} "
                                 'compatible complete scenes; excluded scenes will be listed in the report', None)
                    if input_control is not None:
                        # Optionally keep the unrepaired input as the immutable comparison
                        # for sparse deltas, including deltas from the repaired baseline.
                        from .trial_evaluation import evaluate, settings_for_replay
                        from .solver_progress import heartbeat
                        settings, capture, restore_control = input_control
                        with exclusive_phase(), heartbeat('initialization', progress, 'Compare original solver configuration'):
                            baseline = restore_control()
                            if baseline is None:
                                evaluated = evaluate('input-control', settings_for_replay(settings, runtime),
                                    seed=seed, source=db, scope=scope, namespace=ns, installation=installation,
                                    scans=scans, observations=observations, rebuild=rebuild_selected)
                                baseline = (apply_baseline(evaluated['prediction_delta']) if isinstance(observations, Slots)
                                            else evaluated['predictions'])
                            result['input_control'] = capture(observations, retained, baseline)
                    for name, settings in chain([('baseline', config)], yield_entries):
                        if name != 'baseline':
                            if name in seen_names:
                                raise ValueError('Duplicate simulation name.')
                            seen_names.add(name)
                        if namespace(settings) != ns or scan_identity(settings, ns) != scan_identity(config, ns) or not same_contract(config,settings):
                            raise ValueError('Simulation variants must preserve model, person and VTT scan contracts.')
                        from .trial_evaluation import settings_for_replay
                        settings = settings_for_replay(settings, runtime)
                        if lifecycle is not None:
                            lifecycle.start(name)
                        if progress and (not pool or name == 'baseline'):
                            progress(name, 'start', None)
                        restored = restore_trial(name,settings) if restore_trial else None
                        if restored is not None:
                            item,restored_baseline = restored
                            if pool: pool.ready.pop(name, None)
                            if baseline is None:baseline=restored_baseline
                            if context is not None:context['baseline_predictions']=baseline
                            if context is not None and name == 'baseline':
                                context['baseline_body_identities'] = item.get('independent_person', {}).get('identities', [])
                            if item.get('failed'):
                                result.setdefault('failed_trials', {})[name] = item
                                finish_trial(name, item)
                                continue
                            result['trials'][name]=item
                            finish_trial(name, item)
                            continue
                        started = time.perf_counter()
                        cpu_started = time.process_time()
                        active_stage = 'Prepare replay'
                        try:
                            if pool and name != 'baseline':
                                evaluated = pool.unpack(pool.ready.pop(name), remove=True)
                                if evaluated.get('failed'):
                                    error = ResourceLimit(evaluated['error'])
                                    error.replay_stage = evaluated['stage']
                                    error.worker_elapsed_seconds = evaluated['elapsed_seconds']
                                    error.recovered_evaluation = evaluated.get('recovered_evaluation', False)
                                    error.trial_profile = evaluated.get('trial_profile')
                                    for key in ('budget','limit','requested'):
                                        setattr(error,key,evaluated.get('resource',{}).get(key))
                                    for note in evaluated.get('diagnostics', ()):
                                        error.add_note(note)
                                    raise error
                                if getattr(progress, 'coordinator_status', False):
                                    progress(name, 'coordinator', dict(text='apply worker result'))
                                if parallel_accept:
                                    parallel_accept(settings, evaluated)
                            else:
                                from .trial_evaluation import evaluate
                                def rebuild_private(state, selected, settings):
                                    prepare_private_trial(name, state.connection, settings)
                                    return rebuild_selected(state, selected, settings)
                                with (exclusive_phase() if name == 'baseline' else nullcontext()), trial_context(name) if trial_context else nullcontext():
                                    evaluated = evaluate(name, settings, seed=seed, source=db, scope=scope,
                                        namespace=ns, installation=installation, scans=scans, observations=observations,
                                        rebuild=rebuild_private if prepare_private_trial else rebuild_selected,
                                        inspect_trial=inspect_trial, progress=progress, copy_inputs=copy_history)
                            if variant_stream is not None and baseline is not None and 'predictions' in evaluated:
                                full = evaluated.pop('predictions')
                                evaluated['prediction_delta'] = {k:v for k,v in full.items() if baseline[k] != v}
                                evaluated['prediction_encoding'] = 'baseline-delta-v1'
                            if evaluated.get('prediction_encoding') == 'baseline-delta-v1':
                                from .partition_delta import Predictions
                                if baseline is None and name == 'baseline' and isinstance(observations, Slots):
                                    predictions = apply_baseline(evaluated.pop('prediction_delta'))
                                    evaluated.pop('prediction_encoding')
                                elif baseline is not None:
                                    predictions = Predictions(baseline, evaluated['prediction_delta'])
                                else:
                                    raise ValueError('Invalid baseline prediction delta.')
                            else:
                                predictions = evaluated['predictions']
                            bodies, hybrid = evaluated['independent_person'], evaluated['hybrid']
                            evidence, rebuild_metrics = evaluated['decision_evidence'], evaluated['rebuild_profile']
                        except Exception as exc:
                            failure = trial_error(name, settings, exc, getattr(exc, 'replay_stage', active_stage)) if trial_error else None
                            if failure is None:
                                raise
                            failure.update(failed=True, elapsed_seconds=getattr(exc, 'worker_elapsed_seconds', time.perf_counter()-started))
                            if getattr(exc, 'recovered_evaluation', False):
                                failure['recovered_evaluation'] = True
                            result.setdefault('failed_trials', {})[name] = failure
                            if record_trial:record_trial(name, settings, failure, inputs)
                            finish_trial(name, failure)
                            continue
                        if baseline is None:
                            baseline = predictions
                        if context is not None:context['baseline_predictions']=baseline
                        if name == 'baseline' and context is not None:
                            context['baseline_body_identities'] = bodies.get('identities', [])
                        if name != 'baseline' and compact_trial_reports:
                            from .trial_report_compaction import compact
                            bodies = compact(bodies, result['trials']['baseline']['independent_person'].get('identities', []))
                        if evaluated.get('prediction_encoding') == 'baseline-delta-v1':
                            from .partition_delta import PartitionImpact
                            if comparisons is None:
                                comparisons = (PartitionImpact(retained, baseline), PartitionImpact(baseline, baseline))
                            versus_retained, versus_baseline = (c.measure(predictions.changes) for c in comparisons)
                        elif isinstance(predictions, Slots):
                            from .partition_delta import PartitionImpact
                            comparisons = PartitionImpact(retained, baseline), PartitionImpact(baseline, baseline)
                            versus_retained, versus_baseline = (c.measure({}) for c in comparisons)
                        else:
                            versus_retained, versus_baseline = impact(retained, predictions), impact(baseline, predictions)
                        item = dict(hybrid=hybrid,independent_person=bodies,elapsed_seconds=evaluated.get('elapsed_seconds', time.perf_counter()-started),
                            versus_retained=versus_retained, versus_baseline=versus_baseline)
                        if evaluated.get('recovered_evaluation'):
                            item['recovered_evaluation'] = True
                        if runtime and runtime.profile:
                            item["performance"] = dict(cpu_seconds=evaluated.get("cpu_seconds", time.process_time()-cpu_started),
                                rebuild=rebuild_metrics, trial=evaluated.get('trial_profile'))
                            item['performance']['result_wait_seconds'] = max(0.,time.perf_counter()-evaluated.get('finished_monotonic_seconds',time.perf_counter()))
                        if runtime:
                            item['worker'] = {k: evaluated[k] for k in ('worker_pid', 'started_monotonic_seconds', 'finished_monotonic_seconds','worker_cache_reused') if k in evaluated}
                        if consume is not None:
                            if getattr(progress, 'coordinator_status', False):
                                progress(name, 'coordinator', dict(text='score goal assignments'))
                            consume_started = time.perf_counter()
                            with file_stage('Score goal assignments'):
                                item.update(consume(name, observations, retained, predictions))
                            if runtime and runtime.profile:
                                result['performance']['consume_seconds'] += time.perf_counter()-consume_started
                        if evidence is not None:
                            item['decision_evidence'] = evidence
                        item['completed_wall_seconds'] = time.perf_counter()-wall_started
                        result['trials'][name] = item
                        if record_trial:
                            if getattr(progress, 'coordinator_status', False) and journal is not None:
                                progress(name, 'coordinator', dict(text='write checkpoint / fsync'))
                            journal_started = time.perf_counter()
                            with file_stage('Record trial result', boundary=True):
                                record_trial(name,settings,item,inputs)
                            if runtime and runtime.profile:
                                result['performance']['journal_seconds'] += time.perf_counter()-journal_started
                        finish_trial(name, item)
            except KeyboardInterrupt:
                if variant_stream is None:
                    raise
                result['interrupted'] = True
        result['history_preparations'] = 1 if reuse_history else len(result['trials'])
        return result


def merge_impact(config, report, source):
    from .merge_report_policy import patched
    retained_totals = dict(source.execute('SELECT person,COUNT(*) FROM members GROUP BY person'))
    from .body_reports import members as body_members
    for person,count in Counter(body_members(source,config).values()).items():retained_totals[person]=retained_totals.get(person,0)+count
    variants, names = {}, {(): 'baseline'}
    for index, item in enumerate(report['recommendations']):
        changes = {r['parameter']: r['proposed'] for r in item['changes']}
        key = tuple(sorted(changes.items()))
        if key not in names:
            name = 'proposal-' + str(index+1)
            names[key] = name
            variants[name] = patched(config, changes)
        item['simulation_trial'] = names[key]
    def pair_status(name, observations, retained, predicted):
        peers = defaultdict(set)
        counts, lost = Counter(), Counter()
        for key, old in retained.items():
            counts[old] += 1
            if predicted[key] is None:
                lost[old] += 1
            else:
                peers[old].add(predicted[key])
        wanted = report['identity_ids']
        all_peers = set().union(*(peers[p] for p in wanted))
        complete = all(counts[p] and not lost[p] for p in wanted)
        return dict(requested_pair=dict(observation_scope='selected_latest_scans',
            fully_merged=complete and len(all_peers)==1,
            fully_assigned=complete, resulting_identities=sorted(all_peers),
            additional_identity_ids=sorted(p for p, destinations in peers.items() if p is not None and p not in wanted and destinations & all_peers),
            members=[dict(identity=p, observations=counts[p], withheld=lost[p],
                          outside_latest_selection=retained_totals.get(p, 0)-counts[p],
                          resulting_identities=sorted(peers[p])) for p in wanted]))
    result = replay(config, variants, scope=report['scope'], source=source, consume=pair_status)
    report['next_action'] = dict(scene_ids=result['selection'], requires_identity_rebuild=True,
                                 portraits_only_is_sufficient=False)
    for item in report['recommendations']:
        item['replay_verified'] = result['trials'][item['simulation_trial']]['requested_pair']['fully_merged']
    report['rejected_recommendations'] = [i for i in report['recommendations'] if not i['replay_verified']]
    report['recommendations'] = [i for i in report['recommendations'] if i['replay_verified']]
    if len(set(report['identity_ids'])) == 1:
        baseline = result['trials'].get('baseline')
        report['status'] = ('already_merged_replay_incomplete' if baseline is None else
                            'already_merged' if baseline['requested_pair']['fully_merged'] else 'retained_merge_not_reproduced')
    else:
        report['status'] = 'replay_verified' if report['recommendations'] else 'no_replay_verified_proposal'
    return result
