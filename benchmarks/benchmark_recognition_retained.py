"""Read-only retained-evidence input; cold/cached benchmark copies use bounded disk storage."""
import argparse
from contextlib import closing, contextmanager
from dataclasses import replace
import hashlib
from itertools import product
from statistics import median
from pathlib import Path
import platform
import sqlite3
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_info

from benchmarks.benchmark_recognition_parallel import state_hash
from stash_ai.recognition.config import load, plain, validate, digest
from stash_ai.recognition.database import SCHEMA, TABLES, FaceDatabase, encoded
from stash_ai.recognition.fragmentation_report import _open_readonly
from stash_ai.recognition.models import namespace as model_namespace
from stash_ai.recognition.rebuild import rebuild_selected
from stash_ai.recognition.rebuild_cache import _hash_row
from stash_ai.recognition.scan_heads import PREFIX as SCAN_HEAD_PREFIX, copy_heads, predicate as current_scan
from stash_ai.runtime.memory import process_rss


@contextmanager
def sampled_rss():
    """A sampled process high-water mark, including the private RAM copies."""
    stopped = Event()
    result = dict(method='sampled-process-rss', interval_seconds=.05,
                  sampled_peak_bytes=process_rss(), samples=1)
    def sample():
        value = process_rss()
        if value is not None:
            result['sampled_peak_bytes'] = max(result['sampled_peak_bytes'] or 0, value)
        result['samples'] += 1
    def monitor():
        while not stopped.wait(.05):
            sample()
    thread = Thread(target=monitor, name='recognition-benchmark-rss', daemon=True)
    thread.start()
    try:
        yield result
    finally:
        stopped.set()
        thread.join()
        sample()
        result['rss_after_bytes'] = process_rss()


def _ram(config):
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('PRAGMA journal_mode=MEMORY')
    page = db.execute('PRAGMA page_size').fetchone()[0]
    db.execute(f"PRAGMA max_page_count={max(1,config.data['execution']['rebuild_memory_bytes']//page)}")
    return db


@contextmanager
def _working(config):
    from stash_ai.recognition.scratch_space import scope as scratch_scope, connect
    with scratch_scope(config), closing(connect()) as db:
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA cache_size=-32768')
        db.execute('PRAGMA temp_store=MEMORY')
        yield db


@contextmanager
def _trial_state(config, seed, installation, *, labelled):
    if labelled:
        from stash_ai.recognition.scratch_space import scope as scratch_scope, directory
        with scratch_scope(config), directory(prefix='labelled-replay-') as folder:
            with FaceDatabase(Path(folder)/'trial.sqlite3') as state:
                seed.backup(state.connection)
                yield state
    else:
        with _working(config) as target:
            seed.backup(target)
            yield SimpleNamespace(connection=target,installation=installation)


def _selection(source, scenes, all_scenes, scope, namespace):
    if bool(scenes) == bool(all_scenes):
        raise ValueError('Choose scene IDs or all scenes explicitly.')
    if scenes and (any(not isinstance(s, str) or not s.isdecimal() or int(s) < 1 for s in scenes)
                   or len(set(scenes)) != len(scenes)):
        raise ValueError('Scene IDs must be distinct positive decimal strings.')
    scopes = [r[0] for r in source.execute('SELECT DISTINCT scope FROM scans WHERE namespace=?', (namespace,))]
    if scope is None:
        if len(scopes) != 1:
            raise ValueError('Select one explicit scope for this recognizer namespace.')
        scope = scopes[0]
    selected = []
    rows = source.execute('SELECT s.id,s.scene,s.status FROM scans s WHERE s.scope=? AND s.namespace=? '
        "AND " + current_scan() + " ORDER BY CAST(s.scene AS INTEGER),s.scene", (scope, namespace))
    wanted = set(scenes or ())
    skipped = 0
    for row in rows:
        if scenes and row['scene'] not in wanted:
            continue
        if row['status'] != 'complete':
            skipped += 1
            continue
        selected.append(dict(scene=row['scene'], scan=row['id']))
    if not selected or scenes and {s['scene'] for s in selected} != wanted:
        raise ValueError('Requested scenes require latest complete scans in one scope/namespace.')
    return scope, selected, skipped


def _snapshot(source, seed, scope, namespace):
    """Preserve matching evidence and quality; never copy crops, portraits or runs."""
    seed.executescript(SCHEMA)
    owner = SimpleNamespace(connection=source)
    installation = FaceDatabase.installation.fget(owner)
    seed.execute('INSERT INTO metadata VALUES (?,?)', ('installation', installation))
    statements = {
        'scans': ('SELECT * FROM scans WHERE scope=? AND namespace=? ORDER BY rowid', (scope, namespace)),
        'observations': ("SELECT o.id,o.scan,o.cue,o.seconds,o.source,o.rect,o.geometry,o.quality,o.rejected,"
            'o.dimensions,o.embedding,NULL FROM observations o JOIN scans s ON s.id=o.scan '
            'WHERE s.scope=? AND s.namespace=? ORDER BY s.rowid,o.cue,o.id', (scope, namespace)),
        'people': ('SELECT * FROM people WHERE scope=? AND namespace=? ORDER BY created,id', (scope, namespace)),
        'members': ('SELECT m.* FROM members m JOIN people p ON p.id=m.person '
            'WHERE p.scope=? AND p.namespace=? ORDER BY m.observation', (scope, namespace)),
        'identity_merges': ('SELECT m.* FROM identity_merges m JOIN people p ON p.id=m.source '
            'WHERE p.scope=? AND p.namespace=? ORDER BY m.source', (scope, namespace)),
        'identity_origins': ('SELECT o.* FROM identity_origins o JOIN people p ON p.id=o.person '
            'WHERE p.scope=? AND p.namespace=? ORDER BY o.sample_key', (scope, namespace)),
    }
    statements.update({
        'decision_contexts': ('SELECT * FROM decision_contexts',()),
        'candidates': ('SELECT c.* FROM candidates c JOIN scans s ON s.id=c.scan WHERE s.scope=? AND s.namespace=?',(scope,namespace)),
        'evidence_thumbnails': ('SELECT t.* FROM evidence_thumbnails t WHERE t.id IN '
            "(SELECT json_extract(o.quality,'$.evidence_thumbnail_id') FROM observations o JOIN scans s ON s.id=o.scan "
            'WHERE s.scope=? AND s.namespace=?)',(scope,namespace)),
        'body_observations': ('SELECT b.id,b.scan,b.cue,b.seconds,b.contract,b.face,b.geometry,b.quality,b.rejected,b.embedding,NULL '
            'FROM body_observations b JOIN scans s ON s.id=b.scan WHERE s.scope=? AND s.namespace=?',(scope,namespace)),
        'body_cues': ('SELECT b.* FROM body_cues b JOIN scans s ON s.id=b.scan WHERE s.scope=? AND s.namespace=?',(scope,namespace)),
        'person_evidence': ('SELECT e.observation,e.contract,e.status,e.metadata,e.embedding,NULL FROM person_evidence e '
            'JOIN observations o ON o.id=e.observation JOIN scans s ON s.id=o.scan WHERE s.scope=? AND s.namespace=?',(scope,namespace)),
        'body_members': ('SELECT m.* FROM body_members m JOIN body_observations b ON b.id=m.observation '
            'JOIN scans s ON s.id=b.scan WHERE s.scope=? AND s.namespace=?',(scope,namespace)),
        'body_origins': ('SELECT m.* FROM body_origins m JOIN body_observations b ON b.id=m.observation '
            'JOIN scans s ON s.id=b.scan WHERE s.scope=? AND s.namespace=?',(scope,namespace)),
    })
    for table, (sql, args) in statements.items():
        rows = source.execute(sql, args)
        columns = len(rows.description)
        seed.executemany(f'INSERT INTO {table} VALUES ({",".join("?" for _ in range(columns))})', rows)
    copy_heads(source, seed)
    seed.commit()
    return installation


def semantic_hash(db):
    h=hashlib.sha256(state_hash(db).encode())
    for table in ('body_members','body_origins'):
        for row in db.execute(f'SELECT * FROM {table} ORDER BY observation'):_hash_row(h,row)
    return h.hexdigest()


def summarize(trials):
    """Use medians of whole trials. Worker totals overlap coordinator time."""
    buckets = {}
    for trial in trials:
        key = trial['requested_workers'], trial['read_batch'], trial['mode'], trial.get('prefetch', False)
        buckets.setdefault(key, []).append(trial)

    def totals(trial, table, fields):
        return sum(row.get(k, 0.) for row in trial['profile'].get(table, {}).values() for k in fields)

    result = []
    for (workers, batch, mode, prefetch), runs in buckets.items():
        rss = [r['memory']['sampled_peak_bytes'] for r in runs if r['memory']['sampled_peak_bytes'] is not None]
        result.append(dict(workers=workers, read_batch=batch, mode=mode, repeats=len(runs), prefetch=prefetch,
            prefetched_scenes=[r['profile'].get('cpu', {}).get('preparation', {}).get('prefetched_scenes', 0)
                               for r in runs],
            median_wall_seconds=median(r['wall_seconds'] for r in runs),
            median_peak_rss_bytes=median(rss) if rss else None,
            median_coordinator_read_seconds=median(totals(r, 'body_reads', ('execute_seconds','fetch_seconds')) for r in runs),
            median_coordinator_cpu_seconds=median(totals(r, 'body_reads', ('read_cpu_seconds',)) for r in runs),
            median_coordinator_wait_estimate_seconds=median(totals(r, 'body_reads', ('wait_estimate_seconds',)) for r in runs),
            median_worker_owner_audit_seconds_sum=median(
                totals(r, 'body_workers', ('body_owner_audit_seconds',)) for r in runs),
            median_worker_seconds_sum=median(totals(r, 'body_workers', ('worker_wall_seconds',)) for r in runs),
            median_worker_cpu_seconds_sum=median(totals(r, 'body_workers', ('worker_cpu_seconds',)) for r in runs),
            identical_semantics=len({r['semantic_sha256'] for r in runs}) == 1))
    return result


def run(config, scenes=None, *, all_scenes=False, scope=None, namespace=None,
        workers=(1, 2), repeats=1, database=None, validation=None, read_batches=(64,), compare_prefetch=False):
    from stash_ai.recognition.body_reads import batch_size, prefetch_window
    if not read_batches or len(read_batches) != len(set(read_batches)):
        raise ValueError('Require distinct read batches.')
    if repeats < 1 or not workers or len(workers) != len(set(workers)):
        raise ValueError('Require positive repeats and distinct worker budgets.')
    annotations = None
    if validation is not None:
        from stash_ai.recognition.solver_validation import read_manifest
        annotated_scenes, samples, _, label_db, _, triples, visible = read_manifest(validation)
        if scenes and set(scenes)!=set(annotated_scenes) or all_scenes:
            raise ValueError('Labelled benchmark selection must match its manifest.')
        if label_db and database and Path(database).resolve()!=label_db:
            raise ValueError('Benchmark database differs from the labelled manifest.')
        database = database or label_db
        scenes = annotated_scenes
        annotations = samples, visible, triples
    namespace = namespace or model_namespace(config)
    started = time.perf_counter()
    with _working(config) as seed:
        with closing(_open_readonly(database or config.database)) as source:
            # Validate via the existing read-only schema checker; never construct
            # FaceDatabase, acquire its writer lock or run orphan recovery.
            tables = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            FaceDatabase._validate(SimpleNamespace(connection=source), SCHEMA, TABLES, tables)
            scope, selected, skipped = _selection(source, scenes, all_scenes, scope, namespace)
            installation = _snapshot(source, seed, scope, namespace)
        input_hash = hashlib.sha256()
        for table in ('scans', 'observations', 'people', 'members', 'identity_merges', 'identity_origins', 'candidates', 'body_observations', 'body_cues', 'body_members', 'body_origins', 'person_evidence', 'evidence_thumbnails'):
            for row in seed.execute(f'SELECT * FROM {table} ORDER BY 1'):
                _hash_row(input_hash, row)
        for row in seed.execute('SELECT key,value FROM metadata WHERE key GLOB ? ORDER BY key',
                                (SCAN_HEAD_PREFIX + '*',)):
            _hash_row(input_hash, row)
        dimensions = [dict(dimensions=r[0], observations=r[1]) for r in seed.execute(
            'SELECT dimensions,COUNT(*) FROM observations WHERE rejected IS NULL GROUP BY dimensions ORDER BY dimensions')]
        selected_ids = encoded([item['scan'] for item in selected])
        selected_counts = seed.execute('SELECT COUNT(*),SUM(rejected IS NULL) FROM observations '
            'WHERE scan IN (SELECT value FROM json_each(?))', (selected_ids,)).fetchone()
        manifest = dict(format=1, retained_sha256=input_hash.hexdigest(), selection_sha256=digest(selected),
                        scenes=len(selected), skipped_latest_incomplete=skipped,
                        selected_observations=selected_counts[0], selected_accepted_observations=selected_counts[1] or 0,
                        retained_embedding_bytes=seed.execute('SELECT COALESCE(SUM(length(embedding)),0) FROM observations').fetchone()[0],
                        retained_scans=seed.execute('SELECT COUNT(*) FROM scans').fetchone()[0],
                        retained_body_observations=seed.execute('SELECT COUNT(*) FROM body_observations').fetchone()[0],
                        retained_observations=seed.execute('SELECT COUNT(*) FROM observations').fetchone()[0],
                        historical_people=seed.execute('SELECT COUNT(*) FROM people').fetchone()[0], dimensions=dimensions,
                        config_sha256=digest(config.data))
        population = None
        if annotations:
            from stash_ai.recognition.solver_validation import resolve_holdout_labels
            samples, visible, triples = annotations
            scans = seed.execute('SELECT id,scene,total FROM scans WHERE id IN (SELECT value FROM json_each(?)) '
                                 'ORDER BY CAST(scene AS INTEGER),scene', (selected_ids,)).fetchall()
            population = resolve_holdout_labels(seed, config, scans, samples, visible)
        snapshot_seconds = time.perf_counter()-started
        trials = []
        arms = (False, True) if compare_prefetch else (False,)
        for requested, batch, prefetch in product(workers, read_batches, arms):
            for repeat in range(repeats):
                data = plain(config.data)
                data['execution'].update(rebuild_workers=requested, profile_rebuild=True, rebuild_checkpoint_scenes=0)
                validate(data)
                trial_config = replace(config, data=data)
                with _trial_state(trial_config,seed,installation,labelled=population is not None) as state:
                    target = state.connection
                    for mode in ('cold', 'cached'):
                        with batch_size(batch), prefetch_window(prefetch), sampled_rss() as memory:
                            start, cpu = time.perf_counter(), time.process_time()
                            rebuild_selected(state, selected, trial_config)
                            wall, used = time.perf_counter()-start, time.process_time()-cpu
                        quality = {}
                        if population is not None:
                            from stash_ai.recognition.evaluation_scenarios import snapshot
                            from stash_ai.recognition.scene_strategy_validation import strategy_summary
                            _, decisions, _ = snapshot(target, trial_config, population.labels)
                            metrics = population.metrics(decisions, partner_sets=triples)
                            quality = strategy_summary(trial_config, metrics, population.labels,
                                                       population.locations, decisions)
                            quality['physical_false_splits'] = metrics['physical']['false_split_pairs']
                            for _, _, truth in population.unbound:
                                quality['fragments_per_performer'].setdefault(truth, 0)
                        sql = state.last_rebuild_profile['sql']
                        fetches = state.last_rebuild_profile['sql_fetch']
                        trials.append(dict(quality=quality,
                            sqlite_select_statements=sum(row['calls'] for k,row in sql.items() if k.startswith('select:')),
                            sqlite_rows_fetched=sum(row['rows'] for row in fetches.values()),
                            requested_workers=requested, read_batch=batch, repeat=repeat, mode=mode, prefetch=prefetch,
                            wall_seconds=wall, process_cpu_seconds=used, memory=memory,
                            semantic_sha256=semantic_hash(target), profile=state.last_rebuild_profile))
        return dict(format=1, scope='local-retained-evidence-rebuild-only', manifest=manifest,
            source_read_only=True, working_storage='disk', snapshot_seconds=snapshot_seconds,
            environment=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                native_libraries=[{k: library.get(k) for k in ('internal_api', 'prefix', 'version')}
                                  for library in threadpool_info()],
                sqlite=sqlite3.sqlite_version, gil_enabled=getattr(sys, '_is_gil_enabled', lambda: True)()),
            identical_semantics=len({t['semantic_sha256'] for t in trials}) == 1, trials=trials, summary=summarize(trials))


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--database')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--validation', help='Solver holdout JSON with labelled scenes and observations.')
    selection.add_argument('--scene-id', nargs='+')
    selection.add_argument('--all-scenes', action='store_true')
    parser.add_argument('--scope')
    parser.add_argument('--namespace')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--read-batches', type=int, nargs='+', default=[64],
                        help='Coordinator SQLite fetch sizes to cross with worker counts')
    parser.add_argument('--compare-prefetch', action='store_true',
                        help='Also prepare each admitted thread window before body scoring starts')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    try:
        result = run(load(args.config), args.scene_id, all_scenes=args.all_scenes,
            scope=args.scope, namespace=args.namespace, workers=tuple(args.workers),
            repeats=args.repeats, compare_prefetch=args.compare_prefetch, read_batches=tuple(args.read_batches), database=args.database, validation=args.validation)
    except (ValueError, sqlite3.DatabaseError) as error:
        parser.exit(2, f'Benchmark failed: {error}\n')
    print(json.dumps(result, indent=2))
    if not result['identical_semantics']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
