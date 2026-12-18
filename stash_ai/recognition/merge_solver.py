"""Bounded adaptive counterfactual search; goals never alter recognition rules."""
from itertools import combinations

from .config import digest
from .merge_report_policy import patched, proposal, parameter
from .merge_goals import assess, unmet_conditions, goal_diagnostics
from .merge_solver_ranking import TrialScore
from .merge_solver_proposals import TrialPlans, candidate_stream, face_neighbours as _face_neighbours, neighbours
from .replay_simulation import replay
from .merge_solver_search import BeamSearch, cadence, BASELINE_WARMUP, PREFIX, PERSON_PREFIX, GATES
from .merge_goal_index import solver_scope
from .parallel_numeric import diagnostic_scope
from .profiling import file_stage


@diagnostic_scope
def measured_options(db, config, goals, proofs=None, *, hybrid=None, frozen_goals=None):
    from .clustering import _groups
    from .scanning import scan_identity
    from .reference_compatibility import fallback_sql
    from .merge_solver_measurements import measured_pairs
    from .resource_plan import plan
    ns = goals['namespace']
    wanted = {m['identity_id'] for g in goals['groups'] for m in g['members']}
    groups = _groups(db, goals['scope'], ns, config.data['clustering'],
        scan_policy=scan_identity(config, ns), compatibility=fallback_sql(db, config, ns), people=wanted)
    selected = [g for g in groups if g.identifier in wanted]
    scores = set()
    owners = {}
    for g in goals['groups']:
        for m in g['members']:owners.setdefault(m['identity_id'], set()).add(g['index'])
    face_pairs = {}
    from .merge_solver_measurements import diagnostic_pairs
    pairs, coverage = diagnostic_pairs(selected, config)
    for a, b, values in measured_pairs(pairs,
            max_bytes=min(4194304, plan(config).working)):
        minimum, mean, maximum, (i, j) = values
        if proofs is not None:
            proofs.append(dict(left=a.identifier, right=b.identifier,
                minimum=minimum, mean=mean, maximum=maximum,
                weakest_observations=[a.sample_ids[i], b.sample_ids[j]]))
        if frozen_goals is not None and owners[a.identifier] == owners[b.identifier] and len(owners[a.identifier]) == 1:
            index = next(iter(owners[a.identifier]))
            entry = dict(left=a.identifier, right=b.identifier, minimum=minimum, mean=mean,
                         observations=[a.sample_ids[i], b.sample_ids[j]], set=index)
            for endpoint in (a.identifier,b.identifier):
                bucket = face_pairs.setdefault((index,endpoint), [])
                bucket.append(entry)
                bucket.sort(key=lambda p: (-p['minimum'], -p['mean'], p['left'], p['right']))
                del bucket[2:]  # Keep bridges incident to weak fragments as well as dense cores.
        for value in (minimum, mean, maximum):
            from .threshold_boundaries import sides
            scores.update(sides(value))
        if len(scores)>384:
            ordered=sorted(scores)
            scores={ordered[i*(len(ordered)-1)//127] for i in range(128)}
    options = {key: sorted(scores, reverse=True) for key in (
        'recognition.match_threshold', 'clustering.cohesion_threshold',
        'clustering.view_match_threshold', 'clustering.view_cohesion_threshold',
        'recognition.cooccurrence_merge_threshold')}
    for section, key in (('recognition','ambiguity_margin'), ('clustering','view_ambiguity_margin')):
        current = config.data[section][key]
        options[section+'.'+key] = sorted({0., current/2, current/4})
    for section, key in (('recognition','min_identity_support'), ('recognition','min_merge_support'),
                         ('clustering','view_min_support'), ('clustering','view_attach_min_support'),
                         ('clustering','same_scene_min_support'), ('clustering','auxiliary_min_support')):
        current = config.data[section][key]
        options[section+'.'+key] = sorted({1, 2, max(1,current-1)})
    options['clustering.same_scene_match_bonus'] = [.03,.05,.1,.2]
    if config.data['sapiensid']['identities']['enabled']:
        options['sapiensid.identities.scene_match_bonus'] = [0.,.015,.03,.05,.1]
    from .pose_policy import restricted
    if restricted(config.data['clustering']):
        options['clustering.anchor_view_matching'] = [True]
    # Only retained quality gates; changed measurement contracts are rejected by replay.
    for key in ('max_anchor_pose_deviation','small_anchor_max_pose_deviation','min_anchor_visible_face_fraction',
                'min_auxiliary_visible_face_fraction','min_anchor_face_pixels','min_anchor_sharpness',
                'min_auxiliary_face_pixels','min_auxiliary_sharpness'):
        if key == 'small_anchor_max_pose_deviation' and config.data['clustering']['max_anchor_pose_deviation'] is None:
            continue
        if key.endswith('_sharpness') and config.data['clustering'].get(key.split('_')[1]+'_sharpness_mode') == 'detail':
            continue
        current = config.data['clustering'][key]
        if current is not None:
            options['clustering.'+key] = [current/2, current] if 'pose' not in key else [current, min(1.,current+.1)]
    from .merge_solver_hybrid import analyse
    from .solver_measurement_budget import measure
    diagnostic_coverage = {'hybrid': {}, 'body': {}}
    analysis = measure(lambda: analyse(db, config, goals, allow_partial=True),
        dict(enabled=False, options={}, proposals=[], pairs=[]), diagnostic_coverage['hybrid'])
    analysis['face_measurement_coverage'] = coverage
    from .body_solver import analyse as body_analyse
    bodies=measure(lambda: body_analyse(db,config,goals,frozen_goals=frozen_goals),
        dict(evidence=dict(enabled=False,pairs=[]), options={},proposals=[],quality=[]), diagnostic_coverage['body'])
    analysis['measurement_coverage'] = diagnostic_coverage
    analysis['independent_person']=bodies['evidence']
    analysis['options'].update(bodies['options'])
    analysis['proposals']=bodies['proposals']+analysis['proposals']
    if frozen_goals is not None:
        analysis['face_pairs'] = list({(p['left'],p['right']):p for bucket in face_pairs.values() for p in bucket}.values())
        analysis['body_quality'] = bodies['quality']
    options.update(analysis['options'])
    if hybrid is not None:
        hybrid.update(analysis)
    return options


def rebuilt_goals(db, goals):
    """Follow observations through merges/splits without collapsing goal sets."""
    import json
    from .merge_goal_identity import destination_owners
    from .physical_goal import addresses
    ids = addresses(goals)
    owners = dict(db.execute('SELECT observation,person FROM members WHERE observation IN '
                            '(SELECT value FROM json_each(?))', (json.dumps(sorted(ids)),)))
    from .body_reports import members as body_members
    owners.update(body_members(db,ids=ids))
    destinations = destination_owners(goals, owners)
    groups = []
    for index, group in enumerate(goals['groups']):
        people = {p for p, sets in destinations.items() if group.get('index', index) in sets}
        groups.append(dict(index=group.get('index', index), members=[dict(identity_id=p) for p in sorted(people)]))
    return dict(goals, groups=groups)


@solver_scope
def solve(config, goals, db, *, maximum=500, progress=None, checkpoint=None, resume=False, winner_writer=None, sampler="heuristic", seed=0, yaml_mode='full', outside_limits=None, feasibility_trials=6, targeted_trials=8, execution=None, compare_anchor_rules=False, compact_report=False, compare_scene_strategies=False, strict=None, stop_on_stagnation=None, goal_first=False):
    from .solver_execution import current as execution_plan
    runtime = execution_plan()
    from .merge_solver_outside import ReplayBaseline, validate as validate_outside
    outside_limits = validate_outside(outside_limits)
    if type(maximum) is not int or maximum < 1:
        raise ValueError('max_trials must be a positive integer.')
    if stop_on_stagnation is None:
        stop_on_stagnation = config.data['execution']['solver_stop_on_stagnation']
    if type(stop_on_stagnation) is not bool:
        raise ValueError('stop_on_stagnation must be boolean.')
    if type(feasibility_trials) is not int or feasibility_trials < 0:
        raise ValueError('feasibility_trials must be a nonnegative integer.')
    if type(targeted_trials) is not int or targeted_trials < 0:
        raise ValueError('targeted_trials must be a nonnegative integer.')
    if yaml_mode not in ('full', 'diff'):
        raise ValueError('YAML mode must be full or diff.')
    from .merge_solver_sampler import create
    learned=create(sampler,seed)
    sampler_metadata=learned.metadata if learned else dict(name='heuristic',seed=seed)
    from .merge_solver_checkpoint import Journal, fingerprint
    from .merge_solver_robustness import confidence
    from .merge_solver_polish import Polisher, allowance
    from .merge_solver_tighten import Tightener
    from .merge_solver_domains import support_baseline_changes
    from .offline_evaluation import _selection
    from .solver_sharpness import MINIMUM, with_measured_floors
    inputs = {}
    replay_scope, scans = _selection(db, config, None, goals['scope'], allow_partial=True, diagnostics=inputs)
    config = with_measured_floors(config, db, goals, scans)
    input_config = config
    baseline_changes = support_baseline_changes(config)
    baseline_changes.update({key: floor for key, floor in config.solver_sharpness_floors
                             if parameter(config.data, key) < MINIMUM})
    if strict is None:
        strict = input_config.data['execution']['solver_strict']
    strict_policy = None
    repair_alternatives = []
    if strict:
        from .solver_config_policy import StrictPolicy
        strict_policy = StrictPolicy(input_config)
        repairs = strict_policy.repairs(input_config, baseline_changes, initial=True)
        if not repairs:
            blockers = strict_policy.blocked(patched(input_config, baseline_changes))
            return dict(status='strict_config_blocked', selected_trial=None, best_result=None, recommendation=None,
                        config_policy=dict(mode='strict', blockers=blockers, input_issues=strict_policy.input_issues),
                        interrupted=False, simulation=dict(trials={}, selection=[]),
                        search=dict(executed=0, attempted=0, restored_trials=0, failed_trials=0, max_trials=maximum,
                        stop_reason='strict_config_blocked'))
        baseline_changes, *repair_alternatives = repairs
    if baseline_changes:
        config = patched(input_config, baseline_changes)
    compare_input = bool(strict and baseline_changes)
    candidate_budget = maximum - int(compare_input)
    from .merge_solver_profiles import anchor_rule_profiles, profiles
    from .merge_solver_report import observation_locations, trim_completed
    locations = observation_locations(goals) if compact_report or getattr(progress, 'show_winner', False) else {}
    all_rule_profiles = anchor_rule_profiles(config) if compare_anchor_rules else ()
    tightening = Tightener(config)
    from .merge_goal_output import configuration_document
    from copy import deepcopy
    if resume and checkpoint is None:raise ValueError('Resume requires a solver checkpoint.')
    from .solver_progress import heartbeat
    from .merge_solver_hybrid import public
    from .merge_solver_feedback import QueryFeedback
    from .merge_solver_bidirectional import BidirectionalSearch
    from .merge_solver_milestones import measurements as milestones
    from .hybrid_query_observer import observe_queries
    from .merge_solver_options import compact
    from .merge_goal_index import current as goal_index
    if scans and compare_input and maximum == 1:
        return dict(status='strict_config_budget', selected_trial=None, best_result=None, recommendation=None,
                    config_policy=dict(mode='strict', input_issues=strict_policy.input_issues,
                                       minimum_trials=2, baseline_repair=proposal(input_config, baseline_changes)),
                    interrupted=False, simulation=dict(trials={}, selection=[]),
                        search=dict(executed=0, attempted=0, restored_trials=0, failed_trials=0, max_trials=maximum,
                    stop_reason='strict_config_budget'))
    with file_stage('Validate solver checkpoint', boundary=True), heartbeat('initialization', progress, 'Validate solver checkpoint'):
        journal = Journal(checkpoint, fingerprint(input_config,goals,db,dict(maximum=maximum,strict=strict,stop_on_stagnation=stop_on_stagnation,goal_first=goal_first,
                    goal_first_limits=([input_config.data['execution']['solver_'+k] for k in
                        ('initial_scenes','maximum_scenes','defer_window')] if goal_first else None),
                    sampler=sampler_metadata,yaml_mode=yaml_mode,outside_limits=outside_limits,feasibility_trials=feasibility_trials,targeted_trials=targeted_trials,compare_anchor_rules=compare_anchor_rules,**({'scene_strategies':3} if compare_scene_strategies else {}),execution=runtime.signature() if runtime else None)),
                          resume=resume,winner=winner_writer) if checkpoint else None
    budget_history = journal.budgets if journal else (maximum,)
    initial_budget = budget_history[0] - int(compare_input)
    rule_profiles = all_rule_profiles[:max(0, initial_budget-1)]
    search_limit = initial_budget - len(rule_profiles)
    replay_selection = replay_scope, scans, inputs
    from .merge_solver_feasibility import Feasibility, resource_limit
    from collections import deque
    feasibility = Feasibility(db, config, goals, scans)
    # Keep room for ordinary tuning; a two-trial run can still try one probe.
    probe_budget = min(feasibility_trials, search_limit-1, max(1, (search_limit-1)//2))
    probes = deque(profiles(config)) if probe_budget else deque()
    from .merge_solver_targeted import TargetedSearch
    targeted = TargetedSearch(min(targeted_trials, search_limit-1, max(1, (search_limit-1)//3)))
    selected_scans = {s['id'] for s in scans}
    measurement_goals = dict(goals, groups=[dict(g, members=[m for m in g['members']
        if any(r['scan'] in selected_scans for r in m['observations'])]) for g in goals['groups']])
    baseline = ReplayBaseline(goal_index().observation_ids, outside_limits)
    outcome_ids = goal_index().outcome_ids | feasibility.addresses
    proofs = []
    hybrid = {}
    from .solver_execution import exclusive_phase
    with exclusive_phase(), file_stage('Measure retained evidence', boundary=True), heartbeat('initialization', progress, 'Measure retained evidence'):
        options = (measured_options(db, config, measurement_goals, proofs, hybrid=hybrid)
                   if scans else {})
    partial_diagnostics = set()
    def report_coverage(measurements):
        if not getattr(progress, 'show_diagnostics', False):
            return
        for kind, data in measurements.get('measurement_coverage', {}).items():
            if data.get('complete') is False and kind not in partial_diagnostics:
                partial_diagnostics.add(kind)
                progress('diagnostics', 'partial', dict(kind=kind, **data))
    report_coverage(hybrid)
    if not scans:
        hybrid.update(enabled=False, options={}, proposals=[])
    from .merge_exclusion_feedback import analyse as exclusion_feedback
    excluded = exclusion_feedback(db, config, goals) if (goals.get('scene_exclusions') or goals.get('observation_exclusions')) else None
    if excluded:
        for key, values in excluded['options'].items():
            options.setdefault(key, []).extend(values)
    split_probes = deque()
    if goals.get('performer_splits') and scans:
        from .merge_exclusion_feedback import boundaries
        from .performer_splits import proposal_pairs
        split_bounds = boundaries(db, config, list(proposal_pairs(goals)))
        split_probes.extend(split_bounds['proposals'])
        for key, values in split_bounds['options'].items():
            options.setdefault(key, []).extend(values)
    options = compact(config, {}, options)
    initial_hybrid = public(hybrid)
    hybrid_changes = list(hybrid['proposals'])
    initial_changes = tuple(hybrid_changes)
    plans = TrialPlans(input_config, config, baseline_changes)
    summaries, scores = {}, {}
    feedback, outcomes = {}, {}
    query_feedback = QueryFeedback(goals)
    from .solver_trial_session import TrialSession
    session = TrialSession(plans, options, hybrid, hybrid_changes, query_feedback,
                           parallel=bool(runtime and runtime.trials > 1))
    latest_feedback = session.feedback
    search = None
    bidirectional = None
    stop_reason = None
    best = None
    robustness = {}
    written_winner = None
    def check_proposal(changes):
        for key, _ in config.solver_sharpness_floors:
            if changes.get(key, parameter(input_config.data, key)) < MINIMUM:
                raise ValueError(f'Solver winner requires a positive sharpness floor for {key}.')
        if strict_policy:
            strict_policy.verify(patched(input_config, changes))
    def score_trial(name, status, outside):
        patch = plans.input_patch(name) if compare_input else plans.trials[name].patch
        threshold_preference = ()
        if status['fully_solved']:
            changes = plans.changes_for(name)
            tightening.begin(name, changes, latest_feedback)
            admission, *matching = tightening.score(changes)
            face_preference = tightening.face_preference(latest_feedback.get('fallback_references', 0))
            threshold_preference = (admission, face_preference, *matching)
        scores[name] = TrialScore.measure(status, outside, patch['changes'], threshold_preference)

    def ranking(name):
        return scores[name].winner_key(confidence(robustness.get(name, ())))

    def record_probe(name):
        source = plans.trials[name].origin
        if source.get('search_strategy') == 'robustness_probe':
            parent = source['search_parent']
            robustness.setdefault(parent, []).append(scores[name].evidence >= scores[parent].evidence)

    def cast_winner(name):
        return name if name is not None and summaries[name].get('cast_satisfied', True) else None

    def selected(name):
        status=summaries[name]
        patch = plans.input_patch(name)
        check_proposal({row['parameter']: row['proposed'] for row in patch['changes']})
        return dict(trial=name,quality=('fully_solved' if status['fully_solved'] else
            'partial_solution' if status['admissible'] else 'best_effort'),
            fully_solved=status['fully_solved'],unmet_conditions=unmet_conditions(status),
            goal_diagnostics=goal_diagnostics(status),
            assignment_coverage=status['assignment_coverage'],
            **patch)
    def capture_control(observations, retained, predicted):
        status = assess(goals, observations, retained, predicted)
        baseline.capture(status, predicted)
        from .solver_slot_index import Slots
        assigned = (predicted.db.execute('SELECT COUNT(baseline) FROM slots').fetchone()[0]
                    if isinstance(predicted, Slots) else sum(v is not None for v in predicted.values()))
        return dict(assigned=assigned, unassigned=len(predicted) - assigned,
                    goal_diagnostics=goal_diagnostics(status), fully_solved=status['fully_solved'],
                    admissible=status['admissible'], unmet_conditions=unmet_conditions(status))
    control_restored = False
    def restore_control():
        nonlocal control_restored
        if journal is not None and 'baseline' in journal.records:
            control_restored = True
            return journal.restore_baseline(journal.get('baseline')['state'])
        return None
    def consume(name, observations, retained, predicted):
        nonlocal best
        status = assess(goals, observations, retained, predicted)
        summaries[name] = status
        outside = baseline.evaluate(status, predicted, summaries['baseline'], retained=retained)
        status['construction'] = feasibility.assess(status, observations, predicted,
                                                    latest_feedback['provenance']['blocker_trace'])
        score_trial(name, status, outside)
        record_probe(name)
        best = max(scores, key=ranking)
        # Canonicalize destination UUIDs so identical partitions share a beam slot.
        labels = {}
        partition = [(oid, None if predicted.get(oid) is None else
            labels.setdefault(predicted[oid], len(labels))) for oid in sorted(outcome_ids)]
        outcomes[name] = digest([partition, status['complete_cast']] if 'complete_cast' in status else partition)
        feedback[name] = latest_feedback.copy()
        latest_feedback['provenance']['trial'] = name
        winner = cast_winner(best)
        winner_number = int(winner.split('-')[1]) if winner and winner != 'baseline' else 0
        return dict(goal_result=status, outside_impact=outside, hybrid_solver_evidence=public(hybrid),
            solver_feedback={k:v for k,v in latest_feedback.items() if k not in ('proposals','options','hybrid_proposals')},
            best_trial=winner, best_trial_number=winner_number if winner is not None else None,
            **plans.trials[name].transition)
    def adopt(settings, collected):
        result, fresh, measured, changes, updated = collected
        latest_feedback.clear(); latest_feedback.update(fresh)
        hybrid.clear(); hybrid.update(measured)
        hybrid_changes[:] = changes
        parents = [{k: parameter(settings.data, k) for k in updated if parameter(settings.data, k) is not None}]
        if search:
            parents.extend(c['changes'] for c in search.beam.values())
        if bidirectional:
            parents.extend(c['changes'] for c in bidirectional.frontier.values())
        bounded = compact(config, options, updated, parents=parents)
        options.clear(); options.update(bounded)
        latest_feedback['options'] = compact(settings, {}, updated, parents=parents)
        return result
    def inspect(target, settings):
        from .solver_feedback import collect
        return adopt(settings, collect(target, settings, goals, feasibility,
            query_feedback, initial_changes, excluded, bool(targeted.budget)))
    def request(name, settings, context):
        from .solver_trial import Request
        from dataclasses import replace
        from .config import plain
        return Request(name, replace(settings, data=plain(settings.data)),
            context['seed_path'], goals['scope'], goals['namespace'], context['installation'],
            context['scans'], context['observations'], goals, feasibility, initial_changes, excluded,
            bool(targeted.budget), dict(query_feedback.visits), dict(query_feedback.priorities), runtime,
            baseline_predictions=context.get('baseline_predictions'),
            baseline_body_identities=context.get('baseline_body_identities'))
    # Only this fixed-proposal tail is independent of intervening results.
    request.independent = False
    def accept(settings, evaluated):
        adopt(settings, evaluated['feedback'])
        for key, amount in evaluated['sampling_visits_delta'].items():
            query_feedback.visits[key] = query_feedback.visits.get(key, 0) + amount
        latest_feedback['query']['sampling_visits'] = dict(query_feedback.visits)
        query_feedback.priorities = dict(latest_feedback.get('targets', {}).get('priorities', {}))
    pending_search = {}
    scene_trials = {}
    finalists = []
    from .solver_local_screen import LocalScreen
    local_screen = LocalScreen(journal)
    from .solver_goal_first import Candidate, GoalFirst
    goal_screen = GoalFirst(db, config, goals, scans, tuple(hybrid.get('nearest_competitors', ())),
                            journal, progress) if goal_first else None

    def stream():
        nonlocal search, bidirectional, stop_reason, search_limit, rule_profiles
        trials, attempts, probes_attempted = 1, 0, 0
        search_families = ('hybrid', 'face') if config.data['sapiensid']['enabled'] else ('face',)
        def screen(candidates, family):
            if goal_screen:
                return candidates
            rivals = hybrid.get('nearest_competitors', ())
            return local_screen.order(candidates, config, db, goals, scans, rivals, family=family)

        def factory(parent, changes, family, refine):
            return candidate_stream(config, search, feedback, options, screen, parent, changes, family, refine)

        search = BeamSearch(search_families, factory, search_limit, config, stop_on_stagnation=stop_on_stagnation)
        search.observe('baseline', {}, ranking('baseline'), outcomes['baseline'],
                       mechanisms=feedback['baseline'].get('mechanisms'), admissible=summaries['baseline']['admissible'],
                       intermediate=milestones(summaries['baseline'], feedback['baseline'].get('mechanisms')))
        tightening.observe({}, summaries['baseline']['fully_solved'])
        bidirectional = BidirectionalSearch(config, goals, search_limit, feedback['baseline'])
        bidirectional.observe('baseline', {}, summaries['baseline'], ranking('baseline'), outcomes['baseline'])
        polishing = None
        tightening_reserve = None
        from .solver_trial_schedule import Exploration, admit_trial
        exploration = Exploration(config, search, bidirectional, learned, plans, scores, ranking,
                                  feedback, summaries, options)
        normal_exhausted = False
        alternate_streak = 0
        def completed(name):
            nonlocal normal_exhausted, alternate_streak, polishing, stop_reason
            if name not in pending_search:
                return
            normalized, family, phase, parent, strategy = pending_search.pop(name)
            if name in session.failures:
                search.rejected(family, strategy)
                return
            tightening.observe(normalized, summaries[name]['fully_solved'] and
                (not summaries[parent]['fully_solved'] or ranking(name) >= ranking(parent)))
            tightening.executed += int(phase == 'tightening')
            alternate_streak = alternate_streak+1 if phase == 'bidirectional' else 0
            search.completed(phase, parent=parent)
            improved = search.observe(name, normalized, ranking(name), outcomes[name], family=family, operator=strategy,
                elapsed=session.durations.get(name,0.), blockers=sorted({r['reason'] for r in feedback[name]['provenance']['blocker_trace']}), phase=phase,
                mechanisms=feedback[name].get('mechanisms'), admissible=summaries[name]['admissible'],
                intermediate=milestones(summaries[name], feedback[name].get('mechanisms')))
            if improved or search.last_progress or (search.stop_reason == 'frontier_exhausted' and name in search.beam):
                normal_exhausted = False
                search.stop_reason = None
                stop_reason = None
                if not summaries[best]['fully_solved']:
                    polishing = None
            bidirectional.observe(name, normalized, summaries[name], ranking(name), outcomes[name], phase=phase)
            search.restart_alternatives = dict(bidirectional.frontier)
            # Keep detailed hints only for parents that can still be expanded.
            for old in (set(feedback) - search.beam.keys() - bidirectional.frontier.keys() -
                        {'baseline', best} - set(robustness) -
                        set(sorted(scores, key=lambda n: scores[n].replay_key, reverse=True)[:2]) - {bidirectional.safe['name'] if bidirectional.safe else 'baseline'} -
                        set(sorted(scores,key=ranking,reverse=True)[:2]) - set(pending_search) -
                        {v[3] for v in pending_search.values()}):
                del feedback[old]
        session.retire = completed
        def dispatch(candidate):
            nonlocal trials
            patch, variant, family, phase, parent, strategy, metadata = candidate
            name = f'trial-{trials}'
            plan = plans.register(name, patch, family=family, phase=phase, parent=parent, strategy=strategy)
            plan.origin.update(metadata)
            pending_search[name] = plan.changes, family, phase, parent, strategy
            trials += 1
            return name, variant

        def postpone(candidate):
            if not goal_screen or summaries[best]['fully_solved']:
                return False
            status = summaries[best]
            unresolved = [not g.get('identity_fully_merged', g['fully_merged']) for g in status['groups']]
            unresolved.extend(not s['satisfied'] for s in status.get('performer_splits', ()))
            if not any(unresolved):
                return False
            return goal_screen.defer(candidate, trials, unresolved, summaries['baseline'])

        for repair in repair_alternatives:
            if trials >= search_limit:
                break
            changes = {k: repair.get(k, parameter(input_config.data, k)) for k in baseline_changes.keys() | repair.keys()}
            patch = proposal(config, changes)
            if not plans.reserve(patch):
                continue
            variant = patched(config, changes)
            strict_policy.verify(variant)
            name = f'trial-{trials}'
            plan = plans.register(name, patch, family='face', phase='config_repair',
                                  parent='baseline', strategy='alternative_repair')
            pending_search[name] = plan.changes, 'face', 'config_repair', 'baseline', 'alternative_repair'
            yield name, variant
            trials += 1
        while pending_search:
            yield None
        for epoch, total_budget in enumerate(budget_history):
            if epoch:
                previous_limit = search_limit
                rule_profiles = all_rule_profiles[:max(0, total_budget-int(compare_input)-1)]
                search_limit = total_budget - int(compare_input) - len(rule_profiles)
                search.extend(search_limit)
                # Retain the alternate frontier and its consumed streams while
                # permitting another bounded allowance of experiments.
                if bidirectional.enabled:
                    complexity = sum(max(1, len(g['members'])-1) for g in goals['groups'])
                    bidirectional.budget += min(64, 8+4*complexity, max(0, search_limit-previous_limit))
                normal_exhausted = False
                polishing = tightening_reserve = stop_reason = None
                request.independent = False
            # Try measured separation gates before scene profiles consume a small budget.
            while split_probes and trials < search_limit and (not goal_screen or trials == 1) and any(
                    not row['satisfied'] for row in summaries[best]['performer_splits']):
                if goal_screen and goal_screen.due(trials):
                    yield dispatch(goal_screen.revisit())
                    continue
                admitted = admit_trial(config, goals['namespace'], split_probes.popleft(), strict_policy, plans)
                if admitted is None:
                    continue
                patch, variant = admitted
                family = 'hybrid' if any(r['parameter'].startswith(PERSON_PREFIX) for r in patch['changes']) else 'face'
                candidate = Candidate(patch, variant, family, 'separation', 'baseline', 'split_performer_boundary', {})
                if not postpone(candidate):
                    yield dispatch(candidate)
            if goal_screen and goal_screen.queue and trials == 1 and trials < search_limit and not summaries[best]['fully_solved']:
                yield dispatch(goal_screen.revisit())
            while pending_search:
                yield None
            compare_pending = compare_scene_strategies and not epoch
            # Give goal-directed trials the first slots even when the execution
            # profile requests comparisons of scene strategies.
            compare_at = 1 + min(goal_screen.window, max(1, (search_limit-1)//2)) if goal_screen else 1
            while trials < search_limit:
                if compare_pending and (trials >= compare_at or summaries[best]['fully_solved'] or normal_exhausted):
                    while pending_search:
                        yield None
                    from .solver_trial_schedule import schedule_scene_trials
                    trials = yield from schedule_scene_trials(config, plans, strict_policy, request, trials,
                        search_limit, scene_trials, summaries, session.failures, scores, ranking, finalists, feedback)
                    compare_pending = False
                    continue
                if attempts >= search_limit * 100:
                    if goal_screen and goal_screen.queue and not summaries[best]['fully_solved']:
                        yield dispatch(goal_screen.revisit())
                        continue
                    break
                reserve = allowance(search_limit, plans.changes_for(best),
                    feedback[best]['provenance']['active_parameters'])
                if goal_screen and goal_screen.queue and not summaries[best]['fully_solved']:
                    if goal_screen.due(trials) or normal_exhausted or search.refining or trials >= search_limit-reserve or polishing:
                        yield dispatch(goal_screen.revisit())
                        continue
                if summaries[best]['fully_solved']:
                    if goal_screen:
                        goal_screen.release(plans)
                    if tightening_reserve is None:
                        # A solution found during polishing also deserves the
                        # remaining budget, instead of inheriting a stale stop.
                        polishing, stop_reason = None, None
                        tightening_reserve = min(reserve, (search_limit-trials)//4)
                    reserve = min(reserve, tightening_reserve)
                split_turn = (goal_screen and split_probes and polishing is None and trials < search_limit-reserve
                              and attempts % 2 == 0 and any(not s['satisfied'] for s in summaries[best]['performer_splits']))
                target = (targeted.next(best, feedback[best], plans.changes_for(best))
                          if not split_turn and polishing is None and not summaries[best]['fully_solved'] else None)
                if summaries[best]['fully_solved'] and polishing is None and trials < search_limit-reserve:
                    try:
                        phase, parent, strategy, changes = tightening.next(best, plans.changes_for(best),
                            dict(feedback[best], options=options))
                        parent_changes = plans.changes_for(parent)
                        family = 'hybrid' if any(k.startswith(PERSON_PREFIX) and
                            changes.get(k, parameter(config.data,k)) != parent_changes.get(k, parameter(config.data,k))
                            for k in changes.keys() | parent_changes.keys()) else 'face'
                    except StopIteration:
                        if pending_search:
                            # A parallel batch may be awaiting the very boundary
                            # needed for the next proposal. Drain results, then retry.
                            yield None
                            continue
                        stop_reason = 'tightening_frontier_exhausted'
                        polishing = Polisher(config, min(reserve, search_limit-trials))
                elif split_turn:
                    changes = split_probes.popleft()
                    family = 'hybrid' if any(k.startswith(PERSON_PREFIX) for k in changes) else 'face'
                    phase, parent, strategy = 'separation', 'baseline', 'split_performer_boundary'
                elif target is not None:
                    changes, strategy = target['patch'], target['route']
                    family = 'hybrid' if any(k.startswith(PERSON_PREFIX) for k in changes) else 'face'
                    phase, parent = 'targeted', best
                elif (probes and probes_attempted < probe_budget
                        and not any(s['construction']['merged'] for s in summaries.values())):
                    strategy, changes = probes.popleft()
                    family = 'hybrid' if any(k.startswith(PERSON_PREFIX) for k in changes) else 'face'
                    phase, parent = 'feasibility', 'baseline'
                elif polishing is None and trials < search_limit-reserve:
                    try:
                        family, phase, parent, strategy, changes = exploration.next(
                            trials, best, alternate_streak, normal_exhausted)
                    except StopIteration:
                        if pending_search:
                            # Completed workers may introduce new parents, blockers
                            # or a solution. Do not close the generator before them.
                            yield None
                            continue
                        if not normal_exhausted:
                            normal_exhausted = True
                            continue  # Finish the bounded alternate frontier before stopping.
                        stop_reason=search.stop_reason
                        polishing = Polisher(config, min(reserve, search_limit-trials))
                else:
                    if polishing is None:
                        if pending_search:
                            yield None
                            continue
                        polishing = Polisher(config, min(reserve, search_limit-trials))
                if polishing is not None:
                    try:
                        phase, parent, strategy, changes = polishing.next(best,
                            sorted(scores,key=ranking,reverse=True), plans.changes_for, feedback)
                    except StopIteration:
                        if pending_search:
                            yield None
                            continue
                        stop_reason=stop_reason or 'polishing_complete'
                        break
                    family='hybrid' if any(k.startswith(PERSON_PREFIX) for k in changes) else 'face'
                attempts += 1
                admitted = admit_trial(config, goals['namespace'], changes, strict_policy, plans)
                if admitted is None:
                    search.rejected(family, strategy)
                    continue
                patch, variant = admitted
                metadata = {}
                normalized = {r['parameter']: r['proposed'] for r in patch['changes']}
                mechanism = max((item for item in feedback.get(parent, {}).get('mechanisms', {}).get('plans', ())
                                  if strategy == 'mechanism_plan' and all(
                                      normalized.get(k, parameter(config.data, k)) == v for k,v in item['patch'].items())),
                                key=lambda item:len(item['patch']), default=None)
                if mechanism:
                    metadata['search_mechanism'] = {k:v for k,v in mechanism.items() if k != 'patch'}
                if phase == 'targeted':
                    metadata['search_target'] = {k:v for k,v in target.items() if k != 'patch'}
                candidate = Candidate(patch, variant, family, phase, parent, strategy, metadata)
                if polishing is None and phase != 'feasibility' and postpone(candidate):
                    targeted.executed += int(phase == 'targeted')
                    continue
                if polishing is not None:
                    polishing.completed(phase)
                yield dispatch(candidate)
                probes_attempted += int(phase == 'feasibility')
                targeted.executed += int(phase == 'targeted')
            if rule_profiles:
                # Finish all numeric trials before choosing one common control for the comparisons.
                while pending_search:
                    yield None
                from .pose_anchor_rules import PARAMETER
                parent = best
                request.independent = True
                for profile, rules in rule_profiles:
                    changes = plans.changes_for(parent) | {PARAMETER: rules}
                    variant = patched(config, changes)
                    if strict_policy and strict_policy.violations(variant, record=True):
                        continue
                    patch = proposal(config, changes)
                    if not plans.reserve(patch):
                        continue
                    name = f'trial-{trials}'
                    plan = plans.register(name, patch, family='hybrid', phase='anchor_rules',
                                          parent=parent, strategy=profile)
                    pending_search[name] = plan.changes, 'hybrid', 'anchor_rules', parent, profile
                    yield name, variant
                    trials += 1
            # Close an epoch only after every result is incorporated. This
            # also reconstructs the original parallel schedule before extension.
            while pending_search:
                yield None
            if stop_reason is None:
                stop_reason = 'max_trials' if trials >= search_limit else 'proposal_limit'
    def restore(name,settings):
        nonlocal best
        if journal is None or name not in journal.records:return None
        record=journal.get(name)
        if record['configuration']!=digest(settings.data):
            raise ValueError('Checkpoint search reconstruction diverged; completed trials were not reused.')
        state=deepcopy(record['state'])
        session.restored.add(name)
        if state.get('failed'):
            session.restore_failure(name, deepcopy(record['item']), state)
            return deepcopy(record['item']), baseline.predictions
        summaries[name]=state['status'];outcomes[name]=state['outcome']
        session.restore_feedback(state)
        feedback[name] = latest_feedback.copy()
        score_trial(name, summaries[name], record['item']['outside_impact'])
        robustness.clear();robustness.update(state['robustness'])
        if name=='baseline' and not compare_input:
            baseline.capture(summaries[name], journal.restore_baseline(state))
        best = max(scores, key=ranking)
        return deepcopy(record['item']),baseline.predictions
    def record(name,settings,item,inputs):
        nonlocal written_winner
        if item.get('failed'):
            if journal is not None:
                journal.record(name, settings, item, dict(failed=True, visits=dict(query_feedback.visits), priorities=dict(query_feedback.priorities)), None)
            return
        winner_text=(configuration_document(input_config,selected(best),inputs,mode=yaml_mode)
                     if winner_writer and written_winner!=best and cast_winner(best) is not None else None)
        if journal is not None:
            baseline_fields = journal.baseline_state(baseline.predictions) if name == 'baseline' else {}
            state = session.snapshot()
            state.update(deepcopy(dict(status=summaries[name], outcome=outcomes[name],
                                       robustness=robustness, **baseline_fields)))
            journal.record(name,settings,item,state,winner_text)
        elif winner_text is not None:winner_writer.write(winner_text)
        if winner_text is not None:written_winner=best
    last_stage_progress = 0.
    reported_best = None
    winner_state = {}
    def trial_progress(name, stage, item):
        nonlocal last_stage_progress, reported_best, winner_state
        if stage.startswith('stage: '):
            import time
            now = time.monotonic()
            if now - last_stage_progress < 1.:
                return
            last_stage_progress = now
        if stage == 'start':
            plan = plans.trials[name]
            item = {**plan.transition, 'search_parent': None, **plan.origin}
        try:
            if progress:
                event = item
                if stage == 'complete':
                    report_coverage(hybrid)
                if getattr(progress, 'show_winner', False) and stage in ('complete', 'failed'):
                    event = dict(item, restored_result=name in session.restored or item.get('recovered_evaluation', False))
                    if stage == 'complete' and item['best_trial'] is not None and best != reported_best:
                        previous = reported_best
                        reported_best = best
                        from .solver_explanation import blockers
                        event['winning_delta'] = (plans.difference(previous, plans.trials[best].changes)
                            if previous is not None else plans.input_patch(best)['changes'])
                        event['winning_phase'] = plans.trials[best].origin.get('search_phase', 'baseline')
                        event['blockers'] = blockers(summaries[best]['groups'],
                            feedback.get(best, {}).get('provenance', {}).get('blocker_trace', ()), locations, feasibility.groups)
                        winner = summaries[best]
                        groups = winner['groups']
                        merged = sum(g.get('identity_fully_merged', g['fully_merged']) for g in groups)
                        winner_state = dict(
                            sets=f'{merged}/{len(groups)}', solved=winner['fully_solved'], disjoint=winner['disjoint'],
                            outsiders=sum(g.get('outsider_observations', 0) for g in groups),
                            assigned=sum(g.get('assigned', 0) for g in groups),
                            replay_unassigned=winner['assignment_coverage']['unassigned'],
                            strength=tuple(round(x, 4) for x in tightening.score(plans.changes_for(best))))
                    if stage == 'complete':
                        event.update(winner_state=winner_state)
                progress(name, stage, event)
        finally:
            if compact_report and stage == 'complete':
                trim_completed(name, item, config, plans.changes_for(name), locations)
    trial_progress.coordinator_status = getattr(progress, 'show_winner', False)
    trial_progress.telemetry_enabled = progress is not None and getattr(progress, 'telemetry_enabled', True)
    def trial_error(name, settings, exc, stage):
        if name == 'baseline' or not resource_limit(exc):
            return None
        item = dict(reason='resource_limit', error=str(exc), diagnostics=list(getattr(exc, '__notes__', ())),
                    trial_profile=getattr(exc,'trial_profile',None), resource=exc.document(),
                    stage=stage, **plans.trials[name].origin, **plans.input_patch(name))
        session.fail(name, item)
        return item
    from contextlib import ExitStack
    with ExitStack() as cleanup, observe_queries(query_feedback):
        if goal_screen:
            cleanup.callback(goal_screen.close)
        result = replay(config, {}, source=db, scope=goals['scope'], consume=consume, variant_stream=stream,
            inspect_trial=inspect, lifecycle=session, progress=trial_progress, allow_partial_selection=True,
            restore_trial=restore,record_trial=record,prepared_selection=replay_selection,trial_error=trial_error,
            parallel_request=request if runtime and runtime.trials > 1 else None,
            parallel_accept=accept, journal=journal, compact_trial_reports=True,
            input_control=(input_config, capture_control, restore_control) if compare_input else None)
    def finish(*, interrupted=False):
        if interrupted:result['interrupted'] = True
        # Ctrl-C can land after consume ranks a trial but before replay records it.
        robustness.clear()
        for name in result['trials']:
            record_probe(name)
        best = max(result['trials'], key=ranking, default=None)
        cast_blockers = []
        if best is not None and cast_winner(best) is None:
            from .complete_cast import violations
            cast_blockers = violations(summaries[best])
            best = None
        if best is not None and not compact_report:
            from .trial_report_compaction import expand
            trial = result['trials'][best]
            trial['independent_person'] = expand(trial['independent_person'],
                result['trials']['baseline']['independent_person'].get('identities', []))
        if baseline_changes and 'baseline' in result['trials']:
            result['trials']['baseline'].update(plans.input_patch('baseline'))
        for name, item in result['trials'].items():
            if name != 'baseline':
                plan = plans.trials[name]
                item.update(plans.input_patch(name), search_family=plan.family, **plan.origin)
        selection = None
        if best is not None:
            status = summaries[best]
            selection = selected(best)
            selection.update(changed=bool(selection['changes']), admissible=status['admissible'])
        tested_hybrid = {}
        if config.data['sapiensid']['enabled'] and result['trials']:
            for gate in GATES:
                values = {config.data['sapiensid']['matching'][gate]}
                values.update(change['proposed'] for name in result['trials']
                    for change in plans.trials[name].patch['changes'] if change['parameter'] == PREFIX + gate)
                tested_hybrid[gate] = sorted(values)
        phases = ('targeted', 'feasibility', 'baseline_exploration', 'adaptive', 'bidirectional',
                  'refinement', 'restart', 'tightening', 'minimization', 'robustness')
        if compare_scene_strategies:
            phases += ('scene_strategy','scene_refinement')
        if compare_anchor_rules:
            phases += ('anchor_rules',)
        if compare_input:
            phases += ('config_repair',)
        policy_report = dict(mode='strict' if strict else 'off')
        if strict_policy:
            policy_report.update(input_issues=strict_policy.input_issues, baseline_repair=proposal(input_config, baseline_changes),
                                 rejected_by_rule=dict(strict_policy.rejected), rejection_examples=strict_policy.examples, input_control_replays=int('input_control' in result and not control_restored),
                                 input_control_restored=control_restored)
        scene_finalists = {}
        for label in finalists:
            candidates = (n for n in scene_trials[label] if n in scores and cast_winner(n) is not None)
            leader = max(candidates, key=ranking, default=None)
            if leader is not None:
                scene_finalists[label] = {c['parameter']: c['proposed'] for c in plans.input_patch(leader)['changes']}
        return dict(config_policy=policy_report, measured_reference_pairs=proofs, measured_hybrid_evidence=initial_hybrid,
            feasibility=(dict(format=1, status='interrupted', groups=[], probe_budget=probe_budget,
                joint_witness_trial=None,
                probes_completed=sum(t.get('search_phase')=='feasibility' for t in result['trials'].values()),
                probes_failed=sum(t.get('search_phase')=='feasibility' for t in result.get('failed_trials',{}).values()),
                failed_probes={n:t for n,t in result.get('failed_trials',{}).items() if t.get('search_phase')=='feasibility'},
                interpretation='Final feasibility aggregation interrupted; completed trial evidence remains available.')
                if interrupted else feasibility.report(result['trials'], result.get('failed_trials', {}), probe_budget)),
            simulation=result, **({'complete_cast_violations': cast_blockers} if cast_blockers else {}),
            status=('complete_cast_blocked' if cast_blockers else result.get('stop_reason', 'no_completed_trials') if selection is None else
                'baseline_retained' if not selection['changed'] and selection['quality'] == 'partial_solution' else selection['quality']),
            selected_trial=best, best_result=selection,
            recommendation=selection if selection is not None and selection['changed'] else None,
            interrupted=result.get('interrupted', False),
            robustness=dict(selected=best,checks=robustness.get(best,[]),
                validated=bool(confidence(robustness.get(best,[]))),
                candidates=robustness,interpretation='Local completed replays only; no global stability guarantee.'),
            search=dict(local_screen=local_screen.info, **({'goal_first': goal_screen.info} if goal_screen else {}), scene_finalists=scene_finalists,scene_families_tested=len(scene_trials),
                        max_trials=maximum,budget_history=list(budget_history),sampler=sampler_metadata, executed=len(result['trials']) + int('input_control' in result),restored_trials=len(session.restored) + int(control_restored),
                        recovered_evaluations=sum(bool(t.get('recovered_evaluation')) for items in
                            (result['trials'], session.failures) for n,t in items.items() if n not in session.restored),
                        attempted=len(result['trials'])+len(session.failures) + int('input_control' in result), failed_trials=len(session.failures),
                        scheduling='targeted_then_feasibility_and_bidirectional_beam_then_tightening',
                        tightening=tightening.report(plans.changes_for(best) if best is not None else None),
                        execution=runtime.document() if runtime else None,
                        targeted=dict(requested=targeted_trials,budget=targeted.budget,
                            executed=sum(plans.trials[n].origin.get('search_phase')=='targeted' for n in result['trials'])),
                        bidirectional=dict(enabled=bidirectional.enabled if bidirectional else False,
                            budget=bidirectional.budget if bidirectional else 0,
                            frontier=list(bidirectional.frontier) if bidirectional else [],
                            executed=sum(plans.trials[n].origin.get('search_phase')=='bidirectional' for n in result['trials'])),
                        stop_reason='interrupted' if result.get('interrupted') else result.get('stop_reason', stop_reason),
                        beam_width=search.width if search else BeamSearch.width, peak_beam=search.peak_beam if search else 0,
                        beam_trials=list(search.beam) if search else [],
                        mechanism_parents=sorted(search.mechanism_parents) if search else [],
                        intermediate_progress_events=search.progress_events if search else 0,
                        restart_trial_allowance=search.restart_allowance if search else 0,
                        pruned_trials=search.pruned if search else 0,
                        operators=search.operators if search else {}, restarts=search.restarts if search else 0,
                        stagnation_patience=search.patience if search else None,
                        stop_on_stagnation=stop_on_stagnation,
                        refinement_budget=BeamSearch.refinement_budget,
                        executed_by_family={family: sum(plans.trials[name].family == family for name in result['trials'])
                                            for family in ('hybrid', 'face')},
                        baseline_exploration_warmup=BASELINE_WARMUP,
                        executed_by_phase={phase: sum(plans.trials[name].origin.get('search_phase') == phase
                            for name in result['trials']) for phase in phases},
                        tested_hybrid_values=tested_hybrid,
                        budget_exhausted=len(result['trials'])+len(session.failures) >= candidate_budget,
                        selection_scope='completed_trials_including_baseline',
                        proves_optimality=False, proves_infeasibility=False))

    try:
        return finish()
    except KeyboardInterrupt:
        return finish(interrupted=True)
