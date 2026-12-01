"""Explicit merge goals resolved against one retained read-only snapshot."""
from .identity_report import _select
from .models import namespace
from .merge_goal_index import evaluation_scope


def resolve(db, config, sets, *, scope=None, by_performer=True, policy='identity', scene_exclusions=(), complete_cast_scenes=(),
            observation_exclusions=(), physical_pairs=(), observation_inclusions=(), track_inclusions=(), split_performers=()):
    from .merge_goal_identity import POLICY, freeze
    from .merge_goal_sets import freeze_set
    from .reference_roles import strict_sql
    from .pose_policy import is_anchor
    from .merge_goal_samples import freeze as freeze_samples
    from .person_signal import contract
    physical = policy == 'identity-physical'
    if physical:
        policy = 'identity'
    if policy not in ('identity', 'strict'):
        raise ValueError('Goal policy must be identity, identity-physical or strict.')
    if (not sets and not split_performers) or any(not group for group in sets):
        raise ValueError('Merge goals require nonempty sets.')
    groups, owners = [], {}
    diagnostics = dict(format=1, roles='input_reference_eligibility',
                       sapiensid_enabled=config.data['sapiensid']['enabled'], sapiensid_contract=contract(config))
    for index, identifiers in enumerate(sets):
        members = {}
        for identifier in identifiers:
            requested, person = _select(db, namespace(config),
                None if by_performer else identifier, identifier if by_performer else None, scope)
            if scope is None:
                scope = person['scope']
            if person['scope'] != scope:
                raise ValueError('Merge goals require the same scope.')
            identity = person['id']
            if identity in owners and owners[identity] != index:
                raise ValueError(f'Overlapping sets after alias resolution: {identifier} -> {identity}')
            owners[identity] = index
            item = members.setdefault(identity, dict(identity_id=identity, performer_id=person['performer'],
                requested_ids=[], observations=[]))
            item['requested_ids'].append(identifier)
        groups.append(dict(index=index, members=list(members.values())))
    splits = []
    if split_performers:
        from .performer_splits import freeze as freeze_splits
        scope, splits = freeze_splits(db, config, scope, split_performers, owners)
    from .merge_scene_exclusions import resolve as resolve_exclusions, freeze_targets
    exclusions = resolve_exclusions(db, config, scene_exclusions, scope, owners)
    from .merge_observation_exclusions import resolve as resolve_observations
    from .physical_goal import explicit_pairs
    pairs = explicit_pairs(db,config,scope,physical_pairs) if physical_pairs else {}
    if pairs and not physical:
        raise ValueError('Explicit physical pairs require the identity-physical goal policy.')
    samples = resolve_observations(db, config, observation_exclusions, scope, owners, physical_pairs=pairs)
    labelled_bodies = set(pairs.values())
    for group in groups:
        forbidden = {e['scene'] for e in exclusions if e['set'] == group['index']}
        forbidden_ids = {oid for e in samples if e['set'] == group['index'] for oid in e['observation_ids']}
        set_rows = []
        kept, excluded = [], []
        for item in group['members']:
            identity = item['identity_id']
            rows = [dict(r) for r in db.execute(
                'SELECT o.id,s.id AS scan,s.scene,o.cue,o.seconds,o.quality,o.rejected,s.status, '
                +strict_sql()+' AS reference_authority FROM members m JOIN observations o ON o.id=m.observation '
                'JOIN scans s ON s.id=o.scan WHERE m.person=? ORDER BY o.id', (identity,))]
            for row in rows:
                row['goal_role'] = ('reference' if row['reference_authority'] and row['status'] == 'complete'
                    and row['rejected'] is None and is_anchor(row['quality'], config.data['clustering']) else 'uncertain')
            freeze_samples(db, config, rows, diagnostics)
            for row in rows:row['evidence_kind']='face'
            from .body_reports import goal_rows
            rows.extend(r for r in goal_rows(db,config,identity) if r['id'] not in labelled_bodies)
            if any(pairs.get(r['id']) in forbidden_ids for r in rows):
                raise ValueError('A labelled physical alternative is excluded from its target set.')
            removed = [r for r in rows if r['scene'] in forbidden or r['id'] in forbidden_ids]
            if removed:
                item['excluded_observations'] = [dict(id=r['id'], scene=r['scene']) for r in removed]
                rows = [r for r in rows if r['scene'] not in forbidden and r['id'] not in forbidden_ids]
                if not rows:
                    excluded.append(item)
                    continue
            kept.append(item)
            item['observations'] = [{k:r[k] for k in ('id','scan','scene','cue','goal_role','sample_role','body_state','evidence_kind','body_role','body_reason')} for r in rows]
            if policy == 'identity':
                item['identity_evidence'] = freeze(rows)
            set_rows.extend(rows)
        group['members'] = kept
        if excluded:
            group['excluded_members'] = excluded
        if policy == 'identity':
            group['identity_evidence'] = freeze_set(set_rows)
        else:
            # Diagnostic physical continuity, independent of strict all-sample acceptance.
            group['construction_evidence'] = freeze_set(set_rows)
    result = dict(format=3, kind='recognition_merge_goals', scope=scope, namespace=namespace(config),
                selector='performer' if by_performer else 'identity', sample_diagnostics=diagnostics,
                goal_policy=dict(POLICY) if policy == 'identity' else dict(name='strict', version=1),
                groups=groups, status='goals_resolved', recommendations=[])
    if physical:
        result['goal_policy']['continuity'] = 'face_or_body'
        from .physical_goal import freeze as freeze_physical
        freeze_physical(db, config, result, pairs)
    if splits:
        result['performer_splits'] = splits
    if complete_cast_scenes:
        from .complete_cast import freeze as freeze_cast
        result['complete_cast_scenes'] = freeze_cast(db, config, scope, complete_cast_scenes)
    if exclusions:
        result['scene_exclusions'] = exclusions
    if samples:
        result['observation_exclusions'] = samples
    if observation_inclusions or track_inclusions:
        from .positive_observations import freeze
        freeze(db, config, result, owners, observation_inclusions, track_inclusions)
    if exclusions or samples:
        freeze_targets(db, config, result)
    return result


from .report_metrics import command as report_command, phase as report_phase, attach as report_profile


@report_command
def execute(args, config):
    compact_report = args.solve and getattr(args, 'solver_report', None) != 'full'
    from contextlib import closing
    from .fragmentation_report import _open_readonly
    checkpoint=getattr(args,'checkpoint',None)
    resume=getattr(args,'resume',False)
    yaml_mode=getattr(args,'yaml_mode','full')
    if checkpoint and args.yaml_output is None:
        args.yaml_output=checkpoint.with_name(checkpoint.name+'.best.yml')
    targets = [p.expanduser().resolve() for p in (args.output, args.yaml_output) if p]
    protected={config.source_path.resolve(),config.database.resolve()}
    if checkpoint:targets.append(checkpoint.expanduser().resolve())
    allowed={p.expanduser().resolve() for p in (args.yaml_output,checkpoint) if p} if resume else set()
    if len(set(targets)) != len(targets) or any(p in protected or (p.exists() and p not in allowed) for p in targets):
        raise FileExistsError('Outputs must be distinct new files.')
    from .merge_solver_checkpoint import winner_file
    writer=winner_file(args.yaml_output,resume=resume) if args.solve else None
    execution = None
    if args.solve:
        from .solver_execution import cli_options, request_text
        execution = cli_options(args)
        if args.progress_style != 'off':
            import sys
            print('Merge solver execution: request ' + request_text(execution, maximum=args.max_trials),
                  file=sys.stderr, flush=True)
    validation_path = getattr(args, 'solver_validation', None)
    from .body_identity import enabled as body_enabled
    compare_strategies = getattr(args,'compare_scene_strategies',False) or bool(
        args.solve and body_enabled(config) and config.data['execution']['solver_compare_scene_strategies'])
    validation_manifest = None
    excluded_scenes = ()
    if validation_path:
        from .solver_validation import read_manifest
        validation_manifest = read_manifest(validation_path)
        excluded_scenes = validation_manifest[0]
    ids = args.performer_id or args.identity_id
    sets = args.performer_set or ([ids] if ids else [])
    split_performers = getattr(args, 'split_performer', ())
    first_id = sets[0][0] if sets else split_performers[0][0]
    from .report_snapshot import snapshot
    from contextlib import ExitStack
    with ExitStack() as snapshots:
        with report_phase('Prepare report inputs'):
            db = snapshots.enter_context(snapshot(config, first_id, scope=args.scope, by_performer=args.identity_id is None,
                                                  excluded_scenes=excluded_scenes))
            with report_phase('Resolve goals'):
                result = resolve(db, config, sets, scope=args.scope, by_performer=args.identity_id is None,
                                 policy=getattr(args, 'goal_policy', 'identity'), split_performers=split_performers,
                                 complete_cast_scenes=getattr(args, 'complete_cast_scenes', ()),
                                 scene_exclusions=getattr(args, 'exclude_performer_scene', None) or (),
                                 observation_exclusions=getattr(args, 'exclude_performer_observation', None) or (),
                                 physical_pairs=getattr(args,'physical_pair',()),
                                 observation_inclusions=getattr(args,'include_performer_observation',None) or (),
                                 track_inclusions=getattr(args,'include_performer_track',None) or ())
            with report_phase('Fingerprint retained inputs'):
                result['snapshot_sha256'] = fingerprint(db, config, result['scope'])
        if args.solve:
            from .merge_solver import solve
            from .report_metrics import current_console
            from .solver_display import SolverDisplay
            from .solver_verbose import verbose_progress
            display = None
            progress = None
            if args.progress_style == 'verbose':
                progress = verbose_progress(args.max_trials)
            elif args.progress_style != 'off':
                display = SolverDisplay(current_console(), args.max_trials, (execution or {}).get('trials', 1))
                progress = display
            with report_phase('Solve merge goals', quiet=True, interrupted=lambda: result.get('interrupted')):
                result.update(solve(config, result, db, maximum=args.max_trials,
                                     strict=getattr(args, 'strict', None),
                                    stop_on_stagnation=getattr(args, 'stop_on_stagnation', None),
                                    progress=progress if args.progress_style != 'off' else None,
                                    checkpoint=checkpoint,resume=resume,winner_writer=None if validation_path else writer,
                                    sampler=getattr(args,'solver_sampler','heuristic'),seed=getattr(args,'solver_seed',0),
                                     compare_anchor_rules=getattr(args, 'compare_anchor_rules', False),
                                     compact_report=compact_report,
                                    compare_scene_strategies=compare_strategies,
                                    yaml_mode=yaml_mode, feasibility_trials=getattr(args, 'feasibility_trials', 6),
                                    targeted_trials=getattr(args, 'targeted_trials', 8), execution=execution, outside_limits={
                                        key: getattr(args, attr, None) for key, attr in (
                                            ('coverage_lost', 'max_outside_coverage_loss'),
                                            ('split_pairs', 'max_outside_split_pairs'),
                                            ('newly_joined_pairs', 'max_outside_joined_pairs'),
                                            ('new_outsider_observations', 'max_new_outsider_observations'))}))
            if validation_path:
                result['holdout_required'] = True
            if validation_path and result.get('best_result') and not result.get('interrupted'):
                from .solver_validation import validate_winner
                with report_phase('Validate finalist on held-out scenes'):
                    console = current_console()
                    def validation_step(label):
                        console.update(validation=label)
                        console.message(label, decorative=True)
                    validation = validate_winner(config, db, result, validation_path, manifest=validation_manifest,
                                                 progress=validation_step if console else None,
                                                 compare_strategies=compare_strategies)
                    result['holdout_validation'] = validation
                    if console:
                        from .solver_explanation import holdout_summary
                        console.message(holdout_summary(validation), decorative=True)
        elif args.simulate:
            with report_phase('Replay merge goals'):
                result['simulation'] = evaluate(config, result, db)
            result['status'] = 'baseline_evaluated'
    from .merge_goal_output import export
    report_profile(result)
    with report_phase('Serialize and publish report'):
        export(config, result, args.output, args.yaml_output,yaml_owner=writer,yaml_mode=yaml_mode,
               compact_report=compact_report)
    if args.solve and args.progress_style != 'off':
        from .merge_goal_output import summary
        text = display.finish(result) if display else summary(result)
        if display and result.get('simulation', {}).get('input_selection', {}).get('excluded_scans'):
            from .replay_inputs import describe
            text += '\n' + describe(result['simulation']['input_selection'], max_scenes=5)
        if display:
            paths = [f'{label}={path}' for label, path in (
                ('JSON', args.output), ('YAML', args.yaml_output if result.get('yaml_exported') else None),
                ('checkpoint', checkpoint)) if path]
            if paths:
                text += '\n  ' + ' · '.join(paths)
        print(text, file=sys.stderr, flush=True)
    return 130 if result.get('interrupted') else 2 if result.get('status') in ('no_compatible_scans', 'strict_config_blocked', 'strict_config_budget', 'complete_cast_blocked') else 0


def _outsider_counts(goals, retained, predicted, counts, goal_ids):
    from .solver_slot_index import Slots
    from .merge_goal_index import current as current_goals
    index = current_goals()
    if isinstance(retained, Slots) and index is not None and index.goals is goals:
        outsider_counts = predicted.outsider_counts(counts)
        outsider_total = sum(outsider_counts.values())
        additional = sorted(owner for owner, n in outsider_counts.items() if owner is not None and n)
    else:
        owner_rows = predicted.for_owners(counts) if hasattr(predicted, 'for_owners') else predicted.items()
        outsiders = {k for k,v in owner_rows if v is not None and v in counts and k not in goal_ids}
        outsider_total = len(outsiders)
        additional = sorted({retained[k] for k in outsiders if retained.get(k) is not None})
    return outsider_total, additional


@evaluation_scope
def assess(goals, observations, retained, predicted):
    """Evaluate final memberships, including partial losses and outsider bridges."""
    from collections import Counter
    groups, owners = [], {}
    goal_ids = {r['id'] for g in goals['groups'] for m in g['members'] for r in m['observations']}
    goal_ids.update(oid for values in goals.get('physical_alternatives', {}).values() for oid in values)
    from .performer_splits import addresses as split_addresses
    goal_ids.update(split_addresses(goals))
    for group in goals['groups']:
        members, counts, complete_owners = [], Counter(), Counter()
        destination_fractions = Counter()
        destination_squares = Counter()
        missing = lost = 0
        for member in group['members']:
            ids = {r['id'] for r in member['observations']}
            selected = ids & observations.keys()
            absent = len(ids - selected)
            withheld = sum(predicted.get(k) is None for k in selected)
            destinations = Counter(predicted[k] for k in selected if predicted.get(k) is not None)
            counts.update(destinations)
            assigned = sum(destinations.values())
            if ids:
                for destination, count in destinations.items():
                    fraction = count / len(ids)
                    destination_fractions[destination] += fraction
                    destination_squares[destination] += fraction*fraction
            complete = bool(ids) and not absent and not withheld and len(destinations) == 1
            if complete:
                complete_owners.update(destinations.keys())
            missing += absent
            lost += withheld
            members.append(dict(identity_id=member['identity_id'], performer_id=member['performer_id'],
                observations=len(ids), missing=absent, withheld=withheld,
                assigned=assigned, assigned_fraction=assigned / len(ids) if ids else 0.,
                resulting_identities=dict(destinations), fully_assigned_to_one=complete))
        for destination in counts:
            owners.setdefault(destination, []).append(group['index'])
        outsider_total, additional = _outsider_counts(goals, retained, predicted, counts, goal_ids)
        largest = max(complete_owners.values(), default=0)
        groups.append(dict(index=group['index'], members=members, missing=missing, withheld=lost,
            outsider_observations=outsider_total, additional_retained_identities=additional,
            resulting_identities=dict(counts), fragments=len(counts),
            largest_complete_performers=largest, total_performers=len(members),
            complete_fraction=largest/len(members),
            observations=sum(m['observations'] for m in members), assigned=sum(m['assigned'] for m in members),
            assigned_fraction=sum(m['assigned_fraction'] for m in members)/len(members),
            consolidation_fraction=max(destination_fractions.values(), default=0.)/len(members),
            pair_consolidation_fraction=(sum(v*v-destination_squares[k] for k,v in destination_fractions.items())
                /(len(members)*(len(members)-1)) if len(members)>1 else (1. if largest else 0.)),
            complete_components=sorted(complete_owners.values(),reverse=True),
            fully_merged=largest == len(members) and not missing and not lost))
    by_index = {g['index']: g for g in groups}
    conflicts = []
    for identity, sets in sorted(owners.items()):
        if len(sets) < 2:
            continue
        counts = [by_index[index]['resulting_identities'][identity] for index in sets]
        pairs = (sum(counts)**2 - sum(n*n for n in counts))//2
        conflicts.append(dict(identity=identity, sets=sets, observation_pairs=pairs))
    covered = all(g['members'] and all(m['observations'] for m in g['members']) and
                  not g['missing'] and not g['withheld'] for g in groups)
    result = dict(groups=groups, conflicts=conflicts,
                cross_set_observation_pairs=sum(c['observation_pairs'] for c in conflicts),
                disjoint=not conflicts, coverage_preserved=covered,
                admissible=covered and not conflicts,
                fully_solved=covered and not conflicts and all(g['fully_merged'] for g in groups))
    if goals.get('goal_policy', {}).get('name') == 'identity':
        from .merge_goal_identity import apply
        apply(goals, result, observations, predicted)
    from .merge_goal_samples import attach
    from .merge_scene_exclusions import apply as apply_exclusions
    from .positive_observations import assess as assess_positive
    assess_positive(goals, result, observations, predicted)
    apply_exclusions(goals, attach(goals, result, observations, predicted), observations, predicted)
    from .performer_splits import assess as assess_splits
    assess_splits(goals, result, observations, predicted)
    for split in result.get('performer_splits', ()):
        split['outsider_observations'], _ = _outsider_counts(goals, retained, predicted,
                                                            split['resulting_identities'], goal_ids)
    if limits := goals.get('complete_cast_scenes'):
        from .complete_cast import assess as assess_cast
        assess_cast(limits, result, observations, retained, predicted)
    return result


def evaluate(config, goals, db, variants=None):
    from .replay_simulation import replay
    return replay(config, variants or {}, scope=goals['scope'], source=db,
        consume=lambda name, observations, retained, predicted:
            dict(goal_result=assess(goals, observations, retained, predicted)))


def objective(status):
    """Fair lexicographic objective; larger sets cannot hide an untouched smaller set."""
    if 'cast_satisfied' in status:
        from .complete_cast import violations
        failed = violations(status)
        excess = sum(max(0, row['actual'] - row['maximum']) for row in failed)
        lost = sum(row['unrepresented'] for row in failed)
        rest = {k: v for k, v in status.items() if k != 'cast_satisfied'}
        return (status['cast_satisfied'], -len(failed), -excess, -lost) + objective(rest)
    if 'outside_preserved' in status:
        unguarded = {k: v for k, v in status.items() if k != 'outside_preserved'}
        return (status['outside_preserved'],) + objective(unguarded)
    from .merge_scene_exclusions import KINDS, constraints, satisfied
    flags = {kind + '_exclusions_satisfied' for kind in KINDS}
    if flags.intersection(status):
        unguarded = {k: v for k, v in status.items() if k not in flags}
        # Positive coverage is still required for admissibility. Among failed
        # trials reward repairing more explicit negatives before consolidation.
        results = list(constraints(status))
        return (status['admissible'], satisfied(status),
                -sum(not r['satisfied'] for r in results),
                -sum(r['matching_count'] for r in results)) + objective(unguarded)
    if 'performer_splits' in status:
        splits = status['performer_splits']
        rest = {k: v for k, v in status.items() if k != 'performer_splits'}
        return (status['admissible'], status['disjoint'], sum(r['satisfied'] for r in splits),
                sum(r['outcome'] == 'partial' for r in splits),
                -sum(r['unresolved_samples'] for r in splits),
                -sum(len(r['example_owners']) - r['distinct_examples'] for r in splits),
                -sum(max(0, r['required_owners'] - r['owners']) for r in splits)) + objective(rest)
    if 'positive_observations' in status:
        rest = {k:v for k,v in status.items() if k != 'positive_observations'}
        goals = status['positive_observations']
        return (status['admissible'], status.get('disjoint', True),
                -status.get('cross_set_evidence_pairs',status.get('cross_set_observation_pairs',0)), sum(r['satisfied'] for r in goals),
                sum(r.get('coverage',float(r['satisfied'])) for r in goals)/max(1,len(goals)),
                -sum(r.get('wrong_owner_samples',0)/max(1,r.get('sample_count',1)) for r in goals)) + objective(rest) + (
                -sum(r.get('owner_switches',0) for r in goals),
                -max((r.get('longest_unmatched_run',0) for r in goals),default=0),
                -max((r.get('longest_unmatched_cue_span',0) for r in goals),default=0))
    if not status['groups']:
        return (status['admissible'], status['fully_solved'])
    if status.get('goal_policy', {}).get('name') == 'identity':
        from .merge_goal_identity import objective as identity_objective
        return identity_objective(status)
    groups = status['groups']
    return (status['admissible'], status['fully_solved'],
            status['disjoint'],
            min(g['assigned_fraction'] for g in groups),
            sum(g['assigned_fraction'] for g in groups)/len(groups),
            -status['cross_set_observation_pairs'],
            min(g['complete_fraction'] for g in groups),
            sum(g['largest_complete_performers'] for g in groups),
            min(g.get('pair_consolidation_fraction',0.) for g in groups),
            sum(g.get('pair_consolidation_fraction',0.) for g in groups)/len(groups),
            min(g['consolidation_fraction'] for g in groups),
            sum(g['consolidation_fraction'] for g in groups)/len(groups),
            -sum(g['fragments'] for g in groups))


def unmet_conditions(status):
    """Every unsatisfied goal, including empty members and cross-set merges."""
    from .merge_scene_exclusions import KINDS
    from .complete_cast import violations as cast_violations
    violations = cast_violations(status) + list(status.get('outside_violations', []))
    violations.extend(dict(r, reason='performer_split_' + r['outcome']) for r in status.get('performer_splits', ())
                      if not r['satisfied'])
    violations.extend(dict(r, reason='positive_observation_unmatched') for r in status.get('positive_observations', ()) if not r['satisfied'])
    violations.extend(r for kind in KINDS for r in status.get(kind + '_exclusion_violations', ()))
    if status.get('goal_policy', {}).get('name') == 'identity':
        from .merge_goal_identity import unmet
        return unmet(status) + violations
    reasons = violations
    for group in status.get('groups', []):
        for member in group['members']:
            base = dict(set=group['index'], identity=member['identity_id'])
            if not member['observations']:
                reasons.append(dict(base, reason='empty_identity'))
            for key, reason in (('missing', 'missing_latest_observations'), ('withheld', 'withheld_observations')):
                if member[key]:
                    reasons.append(dict(base, reason=reason, count=member[key]))
            if len(member['resulting_identities']) > 1:
                reasons.append(dict(base, reason='performer_split', fragments=len(member['resulting_identities'])))
        if not group['fully_merged']:
            reasons.append(dict(set=group['index'], reason='incomplete_set', fragments=group['fragments'],
                complete=group['largest_complete_performers'], total=group['total_performers']))
    reasons.extend(dict(reason='cross_set_merge', **conflict) for conflict in status.get('conflicts', []))
    return reasons


def fingerprint(db, config, scope):
    """Use the same complete scoped input contract as replay checkpoints."""
    from .replay_signature import fingerprint as replay_fingerprint
    return replay_fingerprint(db, scope, namespace(config))


def goal_diagnostics(status):
    """Small provenance summary shared by live winner YAML and final export."""
    from .merge_scene_exclusions import KINDS
    return dict(policy=status.get('goal_policy', dict(name='strict', version=1)),
                strict_fully_solved=status.get('strict_fully_solved', status['fully_solved']),
                strict_disjoint=status.get('strict_disjoint', status['disjoint']),
                **({'performer_splits': status['performer_splits']} if 'performer_splits' in status else {}),
                soft_lost_units=sum(g.get('soft_lost_units', 0) for g in status['groups']),
                soft_budget_excess=sum(g.get('soft_budget_excess', 0) for g in status['groups']),
                **{kind + '_exclusions': status[kind + '_exclusions'] for kind in KINDS
                   if kind + '_exclusions' in status})
