"""Cold replay of a selected evidence set, followed by stable identity binding.

Historical identities never seed the replay. Original sample ownership is kept
separately so a later split can reactivate profiles retired by consolidation.
"""
from .evidence_pixels import alias_scope
from .sql_stream import rows as streamed_rows
from .profiling import pipeline_stage
from stash_ai.runtime.cleanup import closing
import json
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
import uuid

from .clustering import Group, _groups, _result, _similarities, cluster_scene, matching_policy, reference_context, vector, complete_candidates
from .config import FaceConfig, digest
from .database import FaceDatabase, SCHEMA, encoded
from .reference_usage import ReferenceUsage
from .progress import tracking, work, stage
from .ranking import best_two
from .profiling import measured, profile, connection
from .reference_index import references as reference_scope
from .scoring import score_scope
from .scanning import scan_identity
from .reference_compatibility import fallback_sql
from .evidence_cache import evidence_scope
from .scene_context import apply_scene_context
from .auxiliary import apply_auxiliary
from .pose_policy import compact_quality
from .sample_keys import sample_key, physical_keys
from .replay_addresses import addresses
from .replay_memory import memory_replay, Lookahead, report_pages
from . import rebuild_cache
from .replay_checkpoint import Checkpoints, ReplayClock
from .compute import compute_scope, current as compute_current
from .parallel_scores import FrozenScores


def _observations(db, scan, *, share_vectors=False):
    return streamed_rows(db,'SELECT o.id,o.scan,o.cue,o.seconds,o.source,o.rect,o.geometry,'
                      'o.quality,o.rejected,o.dimensions,'+('NULL AS embedding' if share_vectors else 'o.embedding')+
                      ',s.scope,s.namespace,s.scene,s.input_sha FROM observations o '
                      'JOIN scans s ON s.id=o.scan WHERE o.scan=? ORDER BY o.cue,o.id', (scan,))


def _batches(rows, size=256):
    iterator = iter(rows)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


def _inserted(db, sql, rows):
    """Expose completed work only after each bounded SQL batch succeeds."""
    for batch in _batches(rows):
        db.executemany(sql, batch)
        yield from batch


def _copy_observations(db, replay, scan, *, retain_pose=False, share_vectors=False):
    for batch in _batches(_observations(db, scan, share_vectors=share_vectors)):
        from .pixel_storage import copy_rows
        copy_rows(db,replay,batch)
        # Source/rect are consumed by sample_key on the authoritative row.
        # Only the pose measurement is needed by opt-in pose-aware matching; never copy JPEGs.
        replay.executemany('INSERT INTO main.observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                           ((row['id'], row['scan'], row['cue'], row['seconds'], '', '[]',
                             row['geometry'], compact_quality(row['quality']),
                              row['rejected'], row['dimensions'],
                             row['embedding'], None) for row in batch))
        replay.executemany('INSERT INTO sample_keys VALUES (?,?)',
                           ((row['id'], sample_key(row)) for row in batch))
        yield from batch


def _restore_origins(db, replay):
    keys = replay.execute('SELECT sample_key FROM sample_keys')
    for batch in _batches(keys):
        old = db.execute('SELECT * FROM identity_origins WHERE sample_key IN '
                         '(SELECT value FROM json_each(?))', (encoded([row[0] for row in batch]),))
        replay.executemany('INSERT OR REPLACE INTO origins VALUES (?,?,?)', old)
        yield from batch


def _apply_members(db, replay, mapping, changed=None):
    rows = replay.execute('SELECT m.observation,m.person,k.sample_key FROM members m '
                          'JOIN sample_keys k ON k.observation=m.observation')
    for batch in _batches(rows):
        proposed = encoded([[r['observation'], mapping[r['person']]] for r in batch])
        source = ("SELECT json_extract(value,'$[0]') AS observation, "
                  "json_extract(value,'$[1]') AS person FROM json_each(?)")
        if changed is not None:
            changed.update(row[0] for row in streamed_rows(db,
                'WITH proposed AS ('+source+') SELECT DISTINCT s.scene FROM proposed p '
                'JOIN observations o ON o.id=p.observation JOIN scans s ON s.id=o.scan '
                'LEFT JOIN members m ON m.observation=p.observation WHERE m.person IS NOT p.person',
                (proposed,)))
        db.execute('INSERT INTO members SELECT observation,person FROM ('+source+') WHERE 1 '
                   'ON CONFLICT(observation) DO UPDATE SET person=excluded.person '
                   'WHERE members.person IS NOT excluded.person', (proposed,))
        db.executemany('INSERT OR IGNORE INTO identity_origins VALUES (?,?,?)',
                       ((row['sample_key'], mapping[row['person']], row['observation']) for row in batch))
        yield from batch


def _mapped_candidates(replay, mapping, policy, context, representative_ids=(), body_labels=None):
    from functools import lru_cache

    @lru_cache(maxsize=8)
    def replay_merges(source):
        # The cold replay's UUIDs may never be published. Capture the actual
        # edges before binding the surviving group to a durable identity.
        chain, seen = [], set()
        while source:
            if source in seen:
                raise ValueError('Cycle in replay identity merges.')
            seen.add(source)
            edge = replay.execute('SELECT target,evidence FROM identity_merges WHERE source=?', (source,)).fetchone()
            if edge is None:
                break
            proof = json.loads(edge['evidence'])
            route = ('same_scene_merge' if proof.get('same_scene_local') else
                     'view_merge' if 'medoids' in proof else 'strict_merge')
            chain.append(dict(source=source, target=edge['target'], route=route, evidence=proof))
            source = edge['target']
        return chain

    for row in replay.execute('SELECT * FROM candidates WHERE policy=?', (policy,)):
        payload = json.loads(row['payload'])
        if body_labels and row['person'] in body_labels:
            payload['body_label_binding'] = body_labels[row['person']]
        origin = payload.pop('first_merge_source', None)
        if origin:
            chain = replay_merges(origin)
            if chain:
                payload['replay_merge_chain'] = chain
        from .reference_roles import STRICT_REASONS
        payload['reference_selected'] = payload.get('observation') in representative_ids
        payload['reference_role'] = ('strict' if row['status'] == 'accepted' and payload.get('reason') in STRICT_REASONS else 'attachment')
        payload['identity_basis'] = ('selected_replay_with_frozen_external_references'
                                     if payload.get('historical_reference') else 'cold_selected_replay')
        if payload.get('provisional_pool'):
            payload['identity_basis']='frozen_unresolved_pool'
            payload['provisional_pool']['identity']=mapping.get(row['person'])
        for name in ('face_comparison','same_scene_context','strict_confirmation','anchor_view','view_prototype',
                     'cross_scene','shared_reference','historical_reference','final_recovery','pose_recovery','strict_appearance'):
            proof = payload.get(name)
            if isinstance(proof, dict) and proof.get('rival_cluster') in mapping:
                proof['rival'] = mapping[proof['rival_cluster']]
        payload['reference_context'] = context
        yield (row['id'], row['scan'], policy, mapping.get(row['person']), row['status'], encoded(payload))


REPLAY_SCHEMA = SCHEMA + '''
      CREATE TABLE sample_keys(observation TEXT PRIMARY KEY, sample_key TEXT NOT NULL);
      CREATE TABLE origins(sample_key TEXT PRIMARY KEY, person TEXT, observation TEXT);
      CREATE TABLE old_people(id TEXT PRIMARY KEY, created REAL, performer TEXT, retired INTEGER);
    '''


@measured('copy')
@stage('Copy selected face evidence')
def _copy_selection(database, replay, selected, scope, namespace, *, retain_pose=False,bindings=True,inputs=None):
    db = database.connection
    # executescript does not start a transaction for DDL. Keep the private
    # schema atomic and avoid one disk commit per table, index and trigger.
    with replay:
        replay.executescript('BEGIN;\n' + REPLAY_SCHEMA)
    from .replay_vector_inputs import prepare
    shared_vectors = prepare(db, replay)
    from .snapshot_import import bulk
    from .scene_input_shards import open_shards
    with bulk(replay),open_shards(inputs,shared_vectors) as shards:
        with tracking(
            selected,
            'Copy selected evidence',
            unit='scene',
            position=0,
        ) as tracked:
            for item in tracked:
                record = db.execute('SELECT * FROM scans WHERE id=?', (item['scan'],)).fetchone()
                if (record is None or record['status'] != 'complete' or record['scope'] != scope
                        or record['namespace'] != namespace or record['scene'] != item['scene']):
                    raise ValueError('Identity rebuild requires complete compatible selected scans.')
                replay.execute('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?)', tuple(record))
                if shards is not None and shards.restore(replay,item['scan']):continue
                with tracking(
                    _copy_observations(db, replay, item['scan'], retain_pose=retain_pose, share_vectors=shared_vectors),
                    'Copy face observations',
                    unit='observation',
                    total=lambda: db.execute(
                        'SELECT COUNT(*) FROM observations WHERE scan=?',
                        (item['scan'],),
                    ).fetchone()[0],
                ) as tracked:
                    for row in tracked:
                        pass  # The bounded copy iterator has completed both inserts.
                if shards is not None:shards.save(replay,item['scan'])
    if bindings:_copy_bindings(database,replay,selected,scope,namespace)
    with work('Commit replay evidence', 1, unit='transaction', position=0) as committed:
        replay.commit()
        committed.advance()


def _copy_bindings(database,replay,selected,scope,namespace):
    """Refresh mutable ownership independently of the immutable raw image."""
    db=database.connection
    replay.execute('DELETE FROM old_people')
    replay.execute('DELETE FROM origins')
    with tracking(
        db.execute(
            'SELECT id,created,performer,EXISTS(SELECT 1 FROM identity_merges WHERE source=people.id) '
            'FROM people WHERE scope=? AND namespace=?',
            (scope, namespace),
        ),
        'Copy historical identity labels',
        unit='person',
        position=0,
        total=lambda: db.execute(
            'SELECT COUNT(*) FROM people WHERE scope=? AND namespace=?',
            (scope, namespace),
        ).fetchone()[0],
    ) as tracked:
        for row in tracked:
            replay.execute('INSERT INTO old_people VALUES (?,?,?,?)', tuple(row))
    # Physical keys include the scene, so batching scene traversal preserves
    # first-origin precedence within each historical scan/cue/observation order.
    for batch in _batches(selected):
        scenes = encoded([item['scene'] for item in batch])
        historical = db.execute('SELECT o.cue,o.seconds,o.source,o.rect,o.geometry,o.id,'
            's.scope,s.namespace,s.scene,s.input_sha,m.person FROM members m '
            'JOIN observations o ON o.id=m.observation JOIN scans s ON s.id=o.scan '
            'WHERE s.scope=? AND s.namespace=? AND s.scene IN (SELECT value FROM json_each(?)) '
            'ORDER BY s.rowid,o.cue,o.id', (scope,namespace,scenes))
        with tracking(_inserted(replay, 'INSERT OR IGNORE INTO origins VALUES (?,?,?)',
                ((sample_key(row),row['person'],row['id']) for row in historical)),
                'Read historical sample ownership', unit='member') as tracked:
            for row in tracked:
                pass
    with tracking(_restore_origins(db,replay), 'Restore original sample ownership',
                  unit='observation') as tracked:
        for row in tracked:
            pass
    replay.commit()


@measured('binding')
@stage('Bind stable performer identities')
def _bind(database, replay, config, scope, namespace, *, usage=None, external_bindings=None, selected_scenes=()):
    """Bind stable labels, including independently verified external consolidations."""
    database._rebuild_optional_budget_fallback = False
    with work('Compute identity votes', 1, unit='query', position=0) as votes:
        replay.execute('CREATE TABLE votes(cluster TEXT,person TEXT,total INTEGER,performer TEXT,retired INTEGER)')
        inserted = replay.execute('INSERT INTO votes SELECT m.person,o.person,COUNT(*),p.performer,p.retired '
            'FROM members m JOIN sample_keys k ON k.observation=m.observation '
            'JOIN origins o ON o.sample_key=k.sample_key JOIN old_people p ON p.id=o.person '
            'GROUP BY m.person,o.person ORDER BY p.created,p.id,COUNT(*) DESC,m.person')
        vote_count = inserted.rowcount
        votes.advance()
    mapping = dict(external_bindings or {})
    used = set(mapping.values())
    performers = {row[0] for row in replay.execute('SELECT performer FROM old_people WHERE id IN '
        '(SELECT value FROM json_each(?)) AND performer IS NOT NULL',(encoded(sorted(used)),))}
    # Oldest wins a consolidation. On a split its largest overlapping piece wins.
    with tracking(
        replay.execute('SELECT * FROM votes ORDER BY rowid'),
        'Bind historical identity votes', unit='vote', position=0, total=vote_count,
    ) as tracked:
        from .historical_face_labels import bind_votes
        bind_votes(tracked, mapping, used, performers)
    unmatched = [r['id'] for r in replay.execute('SELECT id FROM people WHERE NOT EXISTS '
                 '(SELECT 1 FROM identity_merges WHERE source=people.id) AND EXISTS '
                 '(SELECT 1 FROM members WHERE person=people.id) ORDER BY created,id') if r['id'] not in mapping]
    old_groups = []
    if unmatched:
        try:
            old_groups = _groups(database.connection, scope, namespace, config.data['clustering'],
                                 usage=usage, stage='historical_binding',scan_policy=scan_identity(config,namespace),label_scenes=selected_scenes,
                                 compatibility=fallback_sql(database.connection,config,namespace))
        except ValueError as error:
            # Optional label reuse cannot prevent a smaller cold partition from
            # fixing a historical reference set that exceeds the new budgets.
            if 'budget' not in str(error):
                raise
            database._rebuild_optional_budget_fallback = True
    historical_performers = {}
    historical_scores = FrozenScores(old_groups)
    for batch in _batches(old_groups):
        historical_performers.update(replay.execute('SELECT id,performer FROM old_people WHERE id IN '
            '(SELECT value FROM json_each(?))', (encoded([g.identifier for g in batch]),)))
    with tracking(
        unmatched,
        'Bind rebuilt identities',
        unit='identity',
        position=0,
    ) as tracked:
        for cluster in tracked:
            ranked = []
            from .reference_selection import select
            from .reference_roles import strict_sql
            from .pose_policy import anchor_sql
            samples = ([sample for _, sample in select(replay.execute(
                'SELECT o.id,o.dimensions,o.embedding,o.quality,o.geometry,o.seconds,s.scene FROM observations o JOIN members m ON m.observation=o.id '
                'JOIN scans s ON s.id=o.scan WHERE m.person=? AND ' +
                anchor_sql('o', config.data['clustering']) + ' AND ' + strict_sql() +
                ' ORDER BY CAST(s.scene AS INTEGER),s.scene,o.cue,o.seconds,o.geometry,o.embedding,o.id',
                (cluster,)), config.data['clustering']['max_samples_per_person'])] if old_groups else [])
            # Retained face vectors are unit length within .001. Even at the
            # maximum supported dimension, their float32 dot is below 1.003.
            settings = config.data['recognition']
            competitive = settings['match_threshold'] - settings['ambiguity_margin']
            lower = len(samples)*competitive - max(0,len(samples)-1)*1.003 - 1e-9
            parallel = historical_scores.score(tuple(samples), lower,
                                                config.data['clustering']['cohesion_threshold'])
            contributions = None
            if parallel is not None:
                contributions = {}
                for values in parallel:
                    for position, mean, low in values:
                        contributions.setdefault(position, []).append((mean, low))
            with tracking(
                old_groups,
                'Compare historical identities',
                unit='identity',
            ) as tracked:
                for position, old in enumerate(tracked):
                    means, minimum = [], 1.
                    if contributions is None:
                        running = 0.
                        for query in samples:
                            mean, low = _similarities(old, query)
                            means.append(mean)
                            running += mean
                            remaining = len(samples) - len(means)
                            if low < config.data['clustering']['cohesion_threshold'] or running+remaining*1.003 < len(samples)*competitive-1e-9:
                                means.clear()
                                break
                            minimum = min(minimum, low)
                    else:
                        values = contributions.get(position, [])
                        if len(values) == len(samples):
                            means = [mean for mean, _ in values]
                            minimum = min([1.] + [low for _, low in values])
                    if means and minimum >= config.data['clustering']['cohesion_threshold']:
                        best_two(ranked, (sum(means) / len(means), old.identifier))
            if (ranked and ranked[0][0] >= config.data['recognition']['match_threshold']
                    and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= config.data['recognition']['ambiguity_margin'])):
                candidate = ranked[0][1]
                performer = historical_performers[candidate]
                if candidate not in used and (not performer or performer not in performers):
                    mapping[cluster] = candidate
                    used.add(candidate)
                    if performer:
                        performers.add(performer)
                    continue
            seed = replay.execute('SELECT k.sample_key FROM sample_keys k JOIN members m ON m.observation=k.observation '
                                  'WHERE m.person=? ORDER BY k.sample_key LIMIT 1', (cluster,)).fetchone()[0]
            attempt = 0
            while True:
                candidate = str(uuid.uuid5(uuid.UUID(database.installation), encoded([scope, namespace, 'rebuild', seed, attempt])))
                if candidate not in used and not database.connection.execute(
                        'SELECT 1 FROM identity_merges WHERE source=?', (candidate,)).fetchone():
                    break
                attempt += 1
            mapping[cluster] = candidate
            used.add(candidate)
    old_groups.clear()
    return mapping


@measured('apply')
@stage('Commit rebuilt identities')
def _apply(database, replay, selected, config, scope, namespace, mapping, fingerprint, progress, *, usage=None,history=None):
    """Publish the validated membership plan and its candidate evidence together."""
    db, policy = database.connection, matching_policy(config)
    usage = usage or ReferenceUsage(config.data['clustering']['max_reference_bytes'], progress)
    with work('Apply rebuilt identities', 1, unit='transaction', position=0) as committed:
        with db:
            from .pooled_body_label import bindings
            labels = bindings(db, replay, selected, config, mapping)
            if labels:
                mapping = {g: labels[g]['owner'] if g in labels else p for g,p in mapping.items()}
            from .reference_registry import apply as apply_registry
            registry_changed=apply_registry(database,history,config) if history is not None else False
            with tracking(
                _inserted(db, 'INSERT OR IGNORE INTO identity_origins VALUES (?,?,?)',
                          replay.execute('SELECT * FROM origins')),
                'Save original sample ownership',
                unit='member',
                total=lambda: replay.execute(
                    'SELECT COUNT(*) FROM origins',
                ).fetchone()[0],
            ) as tracked:
                for row in tracked:
                    pass
            with tracking(
                mapping.values(),
                'Save rebuilt identities',
                unit='identity',
            ) as tracked:
                for person in tracked:
                    db.execute('INSERT OR IGNORE INTO people VALUES (?,?,?,?,?,?)',
                        (person, scope, namespace, time.time(), None, f'stash-ai-recognition:{database.installation}:{person}'))
            from .assignment_delta import prune,candidates as apply_candidates
            if replay.execute("SELECT 1 FROM sqlite_temp_master WHERE name='pool_witness_context'").fetchone():
                db.executemany('INSERT OR IGNORE INTO decision_contexts VALUES (?,?)',
                               replay.execute('SELECT id,payload FROM pool_witness_context'))
            changed=prune(db,replay,selected,scope,namespace,policy)
            with tracking(
                _apply_members(db, replay, mapping, changed),
                'Save rebuilt memberships',
                unit='member',
                total=lambda: replay.execute(
                    'SELECT COUNT(*) FROM members',
                ).fetchone()[0],
            ) as tracked:
                for row in tracked:
                    pass
            with tracking(
                apply_candidates(db,_mapped_candidates(replay,mapping,policy,'',body_labels=labels),changed),
                'Save rebuilt candidates',
                unit='candidate',
                total=lambda: replay.execute(
                    'SELECT COUNT(*) FROM candidates WHERE policy=?',
                    (policy,),
                ).fetchone()[0],
            ) as tracked:
                for row in tracked:
                    pass
            from .unresolved_pool import apply as apply_pool
            pooled=apply_pool(database,replay,config,mapping,body_labels=labels)
            from .assignment_delta import enqueue
            for item in selected:
                enqueue(db,scope,namespace,item,config,item['scene'] in changed,'selected_identity_rebuild')
            references = _groups(db, scope, namespace, config.data['clustering'], usage=usage, stage='retained',scan_policy=scan_identity(config,namespace),compatibility=fallback_sql(db,config,namespace),
                label_scenes=[item['scene'] for item in selected])
            context = reference_context(references)
            representative_ids = {identifier for group in references for identifier in group.sample_ids}
            references.clear()
            # Current decision roles must exist before selecting references;
            # historical policy rows cannot decide the new bank's authority.
            db.execute("UPDATE candidates SET payload=json_set(payload,'$.reference_context',?,"
                "'$.reference_selected',json(CASE WHEN json_extract(payload,'$.observation') IN "
                "(SELECT value FROM json_each(?)) THEN 'true' ELSE 'false' END)) WHERE policy=? "
                "AND scan IN (SELECT value FROM json_each(?)) AND (json_extract(payload,'$.reference_context') IS NOT ? "
                "OR COALESCE(json_extract(payload,'$.reference_selected'),-1) != "
                "(json_extract(payload,'$.observation') IN (SELECT value FROM json_each(?))))",
                (context,encoded(sorted(representative_ids)),policy,encoded([item['scan'] for item in selected]),context,encoded(sorted(representative_ids))))
            if pooled:
                db.execute("UPDATE candidates SET payload=json_set(payload,'$.reference_context',?,"
                    "'$.reference_selected',json(CASE WHEN json_extract(payload,'$.observation') IN "
                    "(SELECT value FROM json_each(?)) THEN 'true' ELSE 'false' END)) WHERE id IN "
                    '(SELECT value FROM json_each(?))',(context,encoded(sorted(representative_ids)),encoded(pooled)))
            state = dict(format=2, fingerprint=fingerprint, context=context,
                corroboration_pending=getattr(database,'_rebuild_corroboration_pending',False),
                corroborated_plan=sorted(getattr(database,'_rebuild_corroborated_plan',())),
                inputs=rebuild_cache.input_context(db,selected,scope,namespace,config),
                bindings=rebuild_cache.binding_context(db,scope,namespace),
                limits=rebuild_cache.resource_limits(config),
                resource_reuse=not getattr(database,'_rebuild_optional_budget_fallback',False))
            # Refresh the post-commit dependency stamp even when the external
            # evidence itself did not change, so the next run remains a warm read.
            from .historical_references import context as external_context
            state['fingerprint']=digest(dict(format=4,scans=selected,policy=policy,
                external_references=external_context(db,selected,config,scope,namespace,cache=True)))
            rebuild_cache.save(db,scope,namespace,state)
        committed.advance()


from .run_cache import scope as run_cache_scope


@pipeline_stage('rebuild')
def rebuild_selected(database, selected, config, *, progress=None):
    from .rebuild_transaction import SourceChanged
    try:
        return _rebuild_generation(database, selected, config, progress=progress)
    except SourceChanged:
        return _rebuild_generation(database, selected, config, progress=progress)


def _replay_boundary(database, selected, boundary, config, first, result, collect_results):
    """Run the body stage on current evidence after all face nominations settle."""
    from .body_aliases import prepare_replay
    from .body_identity import rebuild
    from .incomplete_rivals import require_complete

    # An ordinary nomination may have added some of the same scenes or
    # consumed the spare slots. Never replay a truncated crossing.
    items = {s['scan']: s for s in [*boundary, *selected]}
    if not len(selected) < len(items) <= config.data['sapiensid']['consolidation']['max_scenes']:
        return result
    full = sorted(items.values(), key=lambda s: (int(s['scene']), s['scan']))
    require_complete(database.connection, *first, selected=full)
    prepare_replay(database, full, config)
    database.last_rebuild_selection = full
    faces = _results(database.connection, full, config) if collect_results else {}
    return rebuild(database, full, config, faces)


def _rebuild_generation(database, selected, config, *, progress=None):
    database.face_rebuild_mode='cold'
    database.body_rebuild_mode='disabled'
    first=(database.connection.execute('SELECT scope,namespace FROM scans WHERE id=?',
           (selected[0]['scan'],)).fetchone() if selected else None)
    if first is not None and config.data['sapiensid']['enabled']:
        from .incomplete_rivals import require_complete
        require_complete(database.connection,*first,selected=selected)
    from .rebuild_transaction import atomic
    from . import derived_cache
    from .paged_references import scope as reference_pages
    from .stage_checkpoints import scope as stage_checkpoints
    from .scratch_space import scope as scratch_scope
    collect_results = getattr(database, 'collect_publication_results', True)
    from .review_history import phase as review_phase
    with scratch_scope(config), stage_checkpoints(database,config), atomic(database), derived_cache.scope(database,config), profile(database, config.data['execution'].get('profile_rebuild', False)), run_cache_scope(config), reference_pages(config), compute_scope(config), score_scope(), physical_keys(database, config):
        from .reference_registry import InvalidatedSourceViews
        from .consolidation_queue import expand
        selected=expand(database.connection,selected,config)
        checked_contacts = False
        boundary = []
        while True:
            from .body_aliases import prepare_replay
            prepare_replay(database,selected,config)
            excluded=set()
            with alias_scope(database.connection,*(first or (None,None)),budget=config.data['clustering']['max_reference_bytes'],persist=True,disk_bytes=config.data['execution']['pixel_index_bytes']):
                for attempt in range(2):
                    try:
                        from .hybrid_merge import rebuild as hybrid_rebuild
                        result=hybrid_rebuild(database,selected,config,
                            lambda: _rebuild_selected(database,selected,config,progress=progress,excluded_views=excluded),
                            lambda: _results(database.connection,selected,config) if collect_results else {})
                        break
                    except InvalidatedSourceViews as error:
                        if attempt or not error.medoids-excluded:raise
                        excluded.update(error.medoids)
            expanded=expand(database.connection,selected,config)
            if len(expanded)==len(selected):
                from .body_identity import rebuild as rebuild_bodies
                database.last_rebuild_selection = [dict(item) for item in selected]
                review_phase('before_body',database.connection)
                result = rebuild_bodies(database,selected,config,result)
                review_phase('after_body',database.connection)
                expanded = expand(database.connection,selected,config)
                if not checked_contacts and len(expanded) == len(selected):
                    from .foreground_replay import BoundarySelection, BodySelection, expand as include_contacts
                    expanded = include_contacts(database.connection, selected, config)
                    checked_contacts = True
                    if isinstance(expanded, BoundarySelection):
                        boundary, expanded = expanded.boundary, expanded.faces
                    if isinstance(expanded, BodySelection):
                        from .foreground_replay import recheck
                        require_complete(database.connection, *first, selected=expanded)
                        if recheck(database.connection, selected, expanded, config):
                            database.last_rebuild_selection = list(expanded)
                            if collect_results:
                                from .body_identity import results as body_results
                                return body_results(database.connection, expanded,
                                                    _results(database.connection, expanded, config))
                        return result
                if len(expanded)==len(selected):
                    if boundary:
                        return _replay_boundary(database, selected, boundary, config, first, result, collect_results)
                    from .hybrid_merge import remember_settled
                    remember_settled(database,selected,config)
                    return result
                require_complete(database.connection,*first,selected=expanded)
            selected=expanded


@measured('rebuild')
def _rebuild_selected(database, selected, config, *, progress=None,excluded_views=()):
    """Replay selected scans, then reconcile against frozen external references.

    The private SQLite replay streams vectors without JPEGs. The final plan
    publishes membership and decision changes within the rebuild transaction.
    """
    if not selected:
        return {}
    scenes = [int(item['scene']) for item in selected]
    if len(set(scenes)) != len(scenes):
        raise ValueError('Identity rebuild requires exactly one selected scan per scene.')
    selected = sorted(selected, key=lambda item: (int(item['scene']), item['scan']))
    db = database.connection
    first = db.execute('SELECT scope,namespace FROM scans WHERE id=?', (selected[0]['scan'],)).fetchone()
    if first is None:
        raise ValueError('Identity rebuild requires a selected scan.')
    scope, namespace = first['scope'], first['namespace']
    from .hybrid_replay import reopen
    reopen(db, selected, config, scope, namespace)
    from . import historical_references
    from .dependencies import read_only as read_only_dependencies
    with stage('Validate external identity dependencies'), read_only_dependencies():
        external_context = historical_references.context(db,selected,config,scope,namespace,cache=True)
    fingerprint = digest({'format': 4, 'scans': selected, 'policy': matching_policy(config),
                          'external_references': external_context})
    usage = ReferenceUsage(config.data['clustering']['max_reference_bytes'], progress)
    state = rebuild_cache.lookup(db,scope,namespace,fingerprint)
    from .replay_intervention import controlled
    if state and not controlled() and rebuild_cache.admissible(state,config):
        from .dependencies import certified
        if certified(db,scope,namespace,state):
            from .profiling import count
            database.face_rebuild_mode='warm'
            count('certified_warm_rebuilds')
            return _results(db,selected,config) if getattr(database, 'collect_publication_results', True) else {}
        references = _groups(db,scope,namespace,config.data['clustering'],usage=usage,scan_policy=scan_identity(config,namespace),compatibility=fallback_sql(db,config,namespace),
                           label_scenes=[item['scene'] for item in selected])
        context = reference_context(references)
        references.clear()
        with read_only_dependencies():
            matches = (state.get('context')==context
                and state.get('inputs')==rebuild_cache.input_context(db,selected,scope,namespace,config)
                and state.get('bindings')==rebuild_cache.binding_context(db,scope,namespace))
        if matches:
            with work('Validate cached identity rebuild',len(selected),unit='scene',position=0) as checked:
                with stage('Validate cached identity decisions'):
                    complete=rebuild_cache.complete(db,selected,matching_policy(config),context)
                if complete:
                    checked.advance(len(selected))
            if complete:
                from .dependencies import snapshot,certify
                with snapshot(db):certify(db,scope,namespace,state)
                database.face_rebuild_mode='warm'
                usage.begin('cached')
                return _results(db,selected,config) if getattr(database, 'collect_publication_results', True) else {}
    from .corroborated_views import previous_queries,previous_strict,previous_hints
    hints=previous_hints(db,config,scope,namespace)
    database._rebuild_corroboration_pending=False
    database._rebuild_corroborated_plan={row['id'] for row in hints}
    database._rebuild_revalidated_medoids=set()
    with memory_replay(config) as (replay, prefetch_uri):
        replay.row_factory = sqlite3.Row
        replay = connection(replay)
        from .replay_input_cache import InputCache
        inputs=InputCache(database,selected,config,scope,namespace)
        partitioned=len(selected)>1
        from .solver_images import current as solver_images
        images = solver_images()
        raw_image = None
        if images is not None and any(r[1] == 'retained' and Path(r[2]) == images.seed for r in db.execute('PRAGMA database_list')):
            # Prefetch needs only the original id, dimensions and embedding of
            # accepted observations in this scan. Read the immutable seed while
            # the trial owns the mutable replay, even if its page cache spills.
            prefetch_uri = images.seed.as_uri() + '?mode=ro&immutable=1'
            raw_image = 'raw-' + digest([selected, scope, namespace, config.data['clustering']['max_anchor_pose_deviation'] is not None]) + '.sqlite'
        if not inputs.restore(replay):
            restored = raw_image is not None and images.restore(raw_image, replay)
            if restored:
                from .replay_vector_inputs import install
                install(replay)
            else:
                _copy_selection(database, replay, selected, scope, namespace,
                                retain_pose=config.data['clustering']['max_anchor_pose_deviation'] is not None,bindings=False,
                            inputs=inputs if partitioned else None)
                if raw_image is not None:
                    images.publish(raw_image, replay)
            from .evidence_pixels import canonicalize
            canonicalize(replay)
            replay.commit()
            # Save a complete image for cold replay or to repair a damaged image.
            # When appending scenes, reuse their shards without rewriting the full image.
            if inputs.reused == 0 or inputs.replace_invalid:
                inputs.save(replay)
        from .face_evidence_review import apply as review_face_evidence
        review_face_evidence(replay,selected,config, immutable_input=(str(images.seed),raw_image) if raw_image else None)
        _copy_bindings(database,replay,selected,scope,namespace)
        from .prior_membership import PriorMembership
        previous = PriorMembership(replay, 'prior_attachment_queries', previous_queries(db,selected,config,scope,namespace))
        prior_strict = PriorMembership(replay, 'prior_strict_ids', previous_strict(db,selected,config,scope,namespace))
        replay.commit()
        from .checkpoint_delta import DeltaCheckpoints
        checkpoint_type=DeltaCheckpoints if config.data['execution']['rebuild_checkpoint_mode']=='incremental' else Checkpoints
        checkpoints = checkpoint_type(database, selected, config, scope, namespace)
        late_context = None
        if config.data['execution']['rebuild_checkpoint_scenes']:
            late_context = digest([external_context, sorted(excluded_views), prior_strict.digest,
                previous.digest, [(r['id'], r['geometry'], bytes(r['embedding']).hex()) for r in hints]])
        late = Checkpoints(database, selected, config, scope, namespace,
                           phase='selected', context=late_context)
        with read_only_dependencies():
            # A legacy ready image lost insertion order. Its earlier, independent
            # selected-phase checkpoint remains eligible for reuse.
            ready_context = digest(['ordered-bindings-v1', late_context,
                                    rebuild_cache.binding_context(db,scope,namespace)]) if late_context is not None else None
        ready = Checkpoints(database, selected, config, scope, namespace,
                            phase='ready', context=ready_context)
        with stage('Restore rebuild checkpoint'):
            ready.restore(replay)
            if ready.restored_payload is not None:
                from .ready_checkpoint import restore
                database.face_rebuild_mode='partial'
                mapping, history = restore(database, replay, ready.restored_payload)
            else:
                cursor, next_clock = late.restore(replay)
                if late.restored_payload is None:
                    cursor, next_clock = checkpoints.restore(replay)
        if ready.restored_payload is None:
            if cursor or late.restored_payload is not None:
                database.face_rebuild_mode='partial'
            if cursor < len(selected):
                replay.execute('DROP TABLE IF EXISTS temp.local_core_order')
            clock = ReplayClock(next_clock)
            from . import scene_artifacts
            local_keys=scene_artifacts.face_keys(replay,selected,config,source=db)
            with stage('Prepare local face cohorts'):
                if not replay.execute("SELECT 1 FROM sqlite_temp_master WHERE name='local_core_order'").fetchone():
                    scene_artifacts.prepare(replay,selected,config,local_keys)
            # Stable replay identity removes installation-dependent UUID tie order.
            temporary = SimpleNamespace(connection=replay,
                installation=str(uuid.uuid5(uuid.NAMESPACE_URL, encoded([scope, namespace, 'cold-replay']))),
                identity_clock=clock)
            phases = _SelectedFaceReplay(database, temporary, selected, config, scope, namespace, progress)
            from .late_checkpoint import encode as encode_late, decode as decode_late
            if late.restored_payload is not None:
                early, deferred_hints = decode_late(replay, late.restored_payload)
            else:
                with addresses(replay), reference_scope(replay, scope, namespace, config), evidence_scope(replay, config):
                    phases.match_scenes(cursor, prefetch_uri, local_keys, checkpoints)
                    from .review_history import phase as review_phase
                    review_phase('local_faces',replay)
                    checkpoints.save(replay, len(selected), clock.value, final=True)
                    early, deferred_hints = phases.freeze_selected(hints, prior_strict, excluded_views)
                replay.commit()
                if checkpoints.enabled:
                    late.phase_payload = encode_late(early, deferred_hints)
                    late.save(replay, len(selected), clock.value, final=True)
            from .review_history import phase as review_phase
            review_phase('frozen_faces',replay)
            mapping, history = phases.recover(
                early, deferred_hints, hints=hints, previous=previous, excluded_views=excluded_views,
                external_context=external_context, usage=usage)
            from .face_evidence_review import publish_proofs
            publish_proofs(replay)
            review_phase('recovered_faces',replay)
            replay.commit()
            from .ready_checkpoint import encode as encode_ready
            if checkpoints.enabled:
                ready.phase_payload = encode_ready(database, mapping, history)
                ready.save(replay, len(selected), clock.value, final=True)
            report_pages(replay)
        _apply(database, replay, selected, config, scope, namespace, mapping, fingerprint, progress, usage=usage,history=history)
    return _results(db, selected, config) if getattr(database, 'collect_publication_results', True) else {}


@dataclass(frozen=True, slots=True)
class _SelectedFaceReplay:
    """One selected replay shares its SQLite connection, stable identity clock and configuration."""
    database: FaceDatabase | SimpleNamespace
    temporary: SimpleNamespace
    selected: list
    config: FaceConfig
    scope: str
    namespace: str
    progress: Callable | None

    def match_scenes(self, cursor, prefetch_uri, local_keys, checkpoints):
        from . import scene_artifacts
        temporary, selected, config = self.temporary, self.selected, self.config
        replay, progress = temporary.connection, self.progress
        pool = compute_current()

        def completed(index, reused):
            if reused:
                self.database.face_rebuild_mode = 'partial'
            pool.scenes_applied += 1
            pool.publish()
            # Applying a cached scene can leave inserts pending, even for an
            # empty cohort. Seal the completed prefix on the private replay
            # connection before a periodic save or the final partial interval.
            if (checkpoints.enabled and replay.in_transaction and
                    (index + 1 == len(selected) or (index + 1) % checkpoints.interval == 0)):
                replay.commit()
            checkpoints.save(replay, index + 1, temporary.identity_clock.value)

        parallel=(config.data['execution']['rebuild_parallel_scenes'] and pool.workers>1
                  and config.data['clustering']['anchor_view_matching'])
        if parallel:
            from .local_scene_jobs import matches
            with closing(matches(temporary,selected,cursor,config,local_keys,pool,
                    lambda item:cluster_scene(temporary,item['scan'],config,_cold_replay=True))) as results:
                with tracking(results,'Rebuild selected identities',total=len(selected),initial=cursor,unit='scene') as tracked:
                    for index,item,reused in tracked:
                        completed(index, reused)
        else:
            with Lookahead(prefetch_uri, config) as lookahead:
                # Prime the first remaining scene as well: with explicit
                # prefetch enabled no selected scene may silently go serial.
                def prepare_local(index):
                    if index>=len(selected):return None
                    scan=selected[index]['scan']
                    prepared=scene_artifacts.lookup(temporary,scan,config,local_keys.get(scan))
                    if prepared[1] is None:lookahead.submit(scan)
                    return prepared
                prepared=prepare_local(cursor)
                with tracking(
                    selected[cursor:],
                    'Rebuild selected identities',
                    total=len(selected), initial=cursor,
                    unit='scene',
                    position=0,
                ) as tracked:
                    for index, item in enumerate(tracked, start=cursor):
                        with stage('Match selected scene', scene=item['scene']):
                            current_prepared=prepared
                            if current_prepared[1] is None:lookahead.take(item['scan'])
                            else:lookahead.release_prepared()
                            prepared=prepare_local(index+1)
                            local_progress=(lambda **values: progress(scene=item['scene'],**values)) if progress else None
                            reused=scene_artifacts.match(temporary,item['scan'],config,local_keys.get(item['scan']),
                                lambda: cluster_scene(temporary,item['scan'],config,progress=local_progress,_cold_replay=True),
                                prepared=current_prepared)
                            completed(index, reused)

    def freeze_selected(self, hints, prior_strict, excluded_views):
        """Consolidate cores before a contextual attachment can influence another scene."""
        from .corroborated_views import defer_new_groups
        temporary, selected, config = self.temporary, self.selected, self.config
        replay, progress = temporary.connection, self.progress
        from .strict_partition import resolve as resolve_strict_partition
        with stage('Consolidate strict identity cores'):
            resolve_strict_partition(temporary, selected, config, progress=progress)
        from .cross_scene import apply_cross_scene_support
        with stage('Confirm cross-scene provisional identities'):
            apply_cross_scene_support(temporary, selected, config, progress=progress)
        with stage('Classify prior appearance hints'):
            deferred_hints=defer_new_groups(replay,config,hints,prior_strict)
        from .shared_references import retry_strict, early_views
        with stage('Retry strict identity assignments'):
            from .recovery_convergence import converge
            converge(replay, lambda: retry_strict(temporary, selected, config))
        with stage('Build early verified appearance views'):
            early = early_views(temporary, selected, config,excluded_views=excluded_views)
        with stage('Resolve same-scene identity context'):
            apply_scene_context(temporary, selected, config, progress=progress)
        from .anchor_views import apply_anchor_views
        with stage('Recover anchor appearance views'):
            apply_anchor_views(temporary, selected, config, progress=progress)
        from .global_views import apply_global_views
        with stage('Consolidate global appearance views'):
            global_state=apply_global_views(temporary, selected, config, progress=progress)
        from .cohort_resolution import selected as resolve_selected_cohorts
        from dataclasses import replace
        from .identity_merges import canonical
        early=tuple(replace(v,group=Group(canonical(replay,v.group.identifier),v.group.samples,True)) for v in early)
        with stage('Resolve selected identity cohorts'):
            resolve_selected_cohorts(temporary,config,early,global_state)
        with stage('Retry changed strict evidence'):
            converge(replay, lambda: retry_strict(temporary, selected, config))
        return early, deferred_hints

    def recover(self, early, deferred_hints, *, hints, previous, excluded_views, external_context, usage):
        from . import historical_references
        database, temporary, selected, config = self.database, self.temporary, self.selected, self.config
        scope, namespace, progress = self.scope, self.namespace, self.progress
        db, replay = database.connection, temporary.connection
        with stage('Freeze historical identity references'):
            history = historical_references.capture(db,selected,config,scope,namespace,external_context,resolve_aliases=False)
        with stage('Reconcile historical identities'):
            external_bindings = historical_references.reconcile(database,replay,selected,config,scope,namespace,external_context,
                progress=progress,history=history,early=early,excluded_views=excluded_views)
        from .unresolved_pool import resolve as resolve_pool
        with stage('Resolve retained unassigned faces'):
            resolve_pool(database,replay,selected,config,history,external_bindings,early)
        mapping = _bind(database, replay, config, scope, namespace, usage=usage,external_bindings=external_bindings,
                        selected_scenes=[item['scene'] for item in selected])
        from .shared_references import auxiliary_bank
        with stage('Build auxiliary reference bank'):
            shared_groups, shared_views, confirmations = auxiliary_bank(replay,config,scope,namespace,history,mapping,early)
        with stage('Assign auxiliary faces'):
            apply_auxiliary(temporary, selected, config, progress=progress,reference_groups=shared_groups,
                            reference_views=shared_views,reference_confirmations=confirmations)
        from .shared_references import finalize_early
        finalize_early(replay,config,mapping)
        from .pooled_views import finalize as finalize_pool
        finalize_pool(replay,config,mapping)
        from .selected_corroboration import resolve as restore_corroboration
        with stage('Revalidate corroborated identity views'):
            database._rebuild_corroboration_pending=restore_corroboration(
                database,temporary,selected,config,history,previous,hints=hints)
        from .pose_recovery import recover as recover_uncertain_pose, recover_appearances, recover_joint, freeze, recover_final
        with stage('Recover supported strict appearances'):
            recover_appearances(database,temporary,config,history)
        with stage('Recover uncertain face pose'):
            recover_uncertain_pose(database,temporary,config,history)
        with stage('Recover joint appearance and pose queries'):
            recover_joint(database,temporary,config,history)
        unvalidated=set(deferred_hints)-database._rebuild_revalidated_medoids
        if unvalidated and replay.execute("SELECT 1 FROM candidates c WHERE c.status='withheld' "
                "AND json_extract(c.payload,'$.reason')='prior_appearance_pending' AND EXISTS "
                "(SELECT 1 FROM json_each(json_extract(c.payload,'$.prior_appearance_hints')) h "
                'WHERE h.value IN (SELECT value FROM json_each(?))) LIMIT 1',(encoded(sorted(unvalidated)),)).fetchone():
            database._rebuild_corroboration_pending=True
        for row in replay.execute('SELECT DISTINCT person FROM members'):
            mapping.setdefault(row[0],row[0])
        from .reference_registry import invalidated_sources,InvalidatedSourceViews
        with stage('Validate final reference ownership'):
            invalid=invalidated_sources(history,replay,config,mapping)
        if invalid:raise InvalidatedSourceViews(invalid)
        from .subcomponents import finalize as finalize_subcomponents
        with stage('Finalize supported identity subcomponents'):
            needs_repair=config.data['clustering']['anchor_view_matching'] and replay.execute(
                "SELECT 1 FROM candidates WHERE json_extract(payload,'$.global_view_consolidation.blocker')="
                "'incomplete_strong_component' LIMIT 1").fetchone()
            frozen=freeze(temporary,config,history) if needs_repair else None
            repaired=finalize_subcomponents(temporary,config,mapping,history)
        if repaired:
            with stage('Retry queries against final canonical identities'):
                recover_final(database,temporary,config,history,frozen)
            for row in replay.execute('SELECT DISTINCT person FROM members'):
                mapping.setdefault(row[0],row[0])
            invalid=invalidated_sources(history,replay,config,mapping)
            if invalid:raise InvalidatedSourceViews(invalid)
        if config.data['detection'].get('small_query_min_pixels') is not None or config.data['detection'].get('mesh_retry_query_only'):
            from .face_recovery import enforce
            enforce(replay,matching_policy(config))
        return mapping, history


@measured('results')
@stage('Collect identity results')
def _results(db, selected, config):
    result = {}
    policy = matching_policy(config)
    def summaries():
        for batch in _batches(selected):
            grouped = {item['scan']: [] for item in batch}
            for row in streamed_rows(db,'SELECT scan,person,status,COUNT(*) AS observations FROM candidates '
                'WHERE scan IN (SELECT value FROM json_each(?)) AND policy=? '
                'GROUP BY scan,person,status ORDER BY scan,person,status',
                (encoded(list(grouped)), policy)):
                grouped[row['scan']].append({name: row[name] for name in ('person', 'status', 'observations')})
            for item in batch:
                yield item['scan'], grouped[item['scan']]
    with tracking(
        summaries(),
        'Collect rebuilt identities',
        unit='scene',
        position=0,
        total=len(selected),
    ) as tracked:
        for scan, rows in tracked:
            result[scan] = rows
    return result
