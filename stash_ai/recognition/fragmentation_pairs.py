"""Measure manual links and counterexamples against one frozen catalogue."""
from collections import Counter, defaultdict
from itertools import combinations, product

from . import fragmentation_audit as audit
from . import body_global, global_views, hybrid_evidence
from .clustering import _groups, core_floor, matching_policy
from .fragmentation_records import numbers, numeric, obs, person
from .fragmentation_report import _local_pair, _strict_scene_counts
from .inspection_runtime import check_cancelled
from .merge_report_policy import _planner_config
from .pose_policy import restricted
from .reference_compatibility import fallback_sql
from .reference_usage import ReferenceUsage
from .resource_errors import ResourceLimit
from .scanning import scan_identity
from .solver_measurement_budget import measure
from .strict_partition import summary_views


def component(row):
    rival = row.get('tightest_rival', row.get('nearest_rival'))
    if isinstance(rival, dict):
        rival = dict(corroborated=rival.get('corroborated'), support=rival.get('support'),
                     blockers=rival.get('blockers', []), **numbers(rival, ('minimum','mean')),
                     witnesses=[obs(i) for i in rival.get('witness_ids',())[:8]],
                     identity=person(rival.get('identity')), rival=person(rival.get('rival')),
                     **numbers(rival, ('gap', 'score', 'internal_score')))
    elif not numeric(rival) or rival == -1:
        rival = None
    return dict(people=[person(p) for p in row['people']], outcome=row['outcome'], nearest_rival=rival,
                strategy=row.get('partition_strategy'), parent=[person(i) for i in row.get('parent_component') or ()],
                blockers=row.get('blockers') or ([row['blocker']] if row.get('blocker') else []),
                **numbers(row, ('ambiguity_margin', 'minimum_supported_degree', 'required_degree')))


def index_views(views):
    result = defaultdict(list)
    for view in views:
        result[view.group.identifier].append(view)
    return result


def strongest_other_groups(cores, focus):
    """Mean of cross-cosines equals dot product of unnormalised sample means."""
    import numpy as np
    ids = sorted(set(cores).intersection(focus))
    if len({focus[p] for p in ids}) < 2:
        return set()
    centres = np.stack([np.mean(cores[p][0].examples, axis=0, dtype='float64') for p in ids])
    labels = np.array([focus[p] for p in ids])
    pairs = set()
    for i, owner in enumerate(ids):
        check_cancelled()
        scores = centres @ centres[i]
        scores[labels == labels[i]] = -np.inf
        pairs.add(tuple(sorted((owner, ids[int(scores.argmax())]))))
    return pairs


def extremes(x, y):
    """Keep the two witness pairs that bound a strict comparison, without vectors."""
    import numpy as np
    left = list(zip(x.support, x.examples, strict=True))
    right = list(zip(y.support, y.examples, strict=True))
    low, high = None, None
    for (a, first), (b, second) in product(left, right):
        entry = float(np.dot(first, second)), a, b
        low = min(entry, low or entry)
        high = max(entry, high or entry)
    return {name: dict(score=score, observations=[obs(a), obs(b)])
            for name, (score, a, b) in (('weakest', low), ('strongest', high))}


class Comparisons:
    def __init__(self, db, config, scope, namespace, focus, labels=None):
        excluded = {}
        for group in set(focus.values()):
            ids, scenes = audit.restrictions(labels or {}, group)
            excluded[group] = ids, {s for g,s in scenes if g == group}
        self.db, self.config, self.focus = db, config, focus
        self.coverage, self.components, self.membership = {}, {}, {}
        self.split_ids = {s['identity'] for s in (labels or {}).get('splits',())}
        self.local_counts = {}
        self.rebuilt = {}
        self.scope, self.namespace = scope, namespace
        self.subgroups, self.scenarios = [], {}
        self.veto_remaining = config.data['sapiensid']['execution']['plan_bytes'] // 32
        from .face_experiments import Experiments
        inactive = {m['identity'] for g in (labels or {}).get('groups', ())
                    for m in g.get('members', ()) if m.get('current_samples') == 0}
        self.experiments = Experiments(db,config,{p:g for p,g in focus.items() if person(p) not in inactive})
        self.policy = matching_policy(config)
        self.cores, self.views, self.hybrid, self.body = {}, {}, {}, {}
        if not focus:
            return

        clustering = config.data['clustering']
        scan_policy = scan_identity(config, namespace)
        usage = ReferenceUsage(clustering['max_reference_bytes'])

        def strict():
            groups = _groups(db, scope, namespace, clustering, usage=usage, scan_policy=scan_policy,
                             compatibility=fallback_sql(db, config, namespace))
            return summary_views(groups, usage)

        def views():
            return global_views.catalogue(db, config, scope, namespace, usage=usage,
                                          scan_policy=scan_policy, complete=True)

        enabled = clustering['anchor_view_matching'] and restricted(clustering)

        def prepare(name, load):
            try:
                bank = load()
            except ValueError as error:
                # ReferenceUsage predates the solver's typed budget exceptions.
                if usage.resident > usage.limit:
                    raise ResourceLimit('Face reference budget exceeded.') from error
                raise
            def record(people, plans, allowed, available):
                if not set(people).intersection(focus):
                    return
                from .view_plan_review import alternatives
                variants = alternatives(plans)
                from .face_experiments import rescore_rival
                for candidate in plans[:128]:
                    trial = variants[candidate['people']]
                    if trial['selected'] and candidate.get('nearest_rival'):
                        trial['independent_review'] = rescore_rival(db,bank,candidate,
                            config.data['recognition']['match_threshold'],clustering['view_cohesion_threshold'])
                self.subgroups.append(dict(route=name, people=list(map(person, sorted(people))),
                    graph_available=available, total=len(plans), truncated=len(plans)>128, proposals=[
                        dict(component(p), selected=p['people'] in allowed, simulation=variants[p['people']],
                             execution_checks=self.check_plan(p['people']),
                             overlap_or_subset=p['outcome']=='merge' and p['people'] not in allowed)
                        for p in plans[:128]]))
                from .view_review_details import coverage
                self.subgroups[-1]['coverage'] = coverage(len(plans),128,available=available)
            plans = global_views.consolidation_plan(db, bank, _planner_config(config, name),
                        focus=focus, subcomponents=name != 'strict_core', trace=record, review_rivals=True) if enabled else ()
            self.register(name, plans)
            if name=='strict_core':
                self.experiments.prepare(bank)
            return index_views(v for v in bank if v.group.identifier in focus)

        for name, load in (('strict_core', strict), ('confirmed_views', views)):
            check_cancelled()
            if name == 'confirmed_views' and not enabled:
                self.coverage[name] = dict(enabled=False)
                continue
            result = self.optional(name, lambda: prepare(name, load))
            self.coverage[name]['planner_enabled'] = enabled
            if name == 'strict_core':
                self.cores = result
            else:
                self.views = result

        for name, report in (('hybrid', hybrid_evidence.report), ('body_global', body_global.report)):
            check_cancelled()
            if name == 'hybrid' and not self.coverage['strict_core']['complete']:
                self.coverage[name] = dict(enabled=config.data['sapiensid']['enabled'], complete=False,
                                           reason='strict_references_unavailable')
                continue
            result = self.optional(name, lambda: report(db, config, scope, namespace, focus=focus,
                trace_modes=True))
            if not result.get('enabled'):
                if self.coverage[name]['complete']:
                    self.coverage[name] = dict(enabled=False)
                continue
            if name == 'hybrid':
                from .hybrid_sources import review
                self.coverage[name]['original_sources'] = review(db, config, scope, namespace, result, focus)
            self.register(name, result['decisions'])
            banks = None
            for row in result['pairs']:
                a, b = row['people'] if name == 'body_global' else (row['left'], row['right'])
                if a not in focus or b not in focus:
                    continue
                pair = tuple(sorted((a, b)))
                support = row['support'] if a < b else row['support'][::-1]
                hybrid = config.data['sapiensid']['matching']
                item = dict(support=support, blockers=row['blockers'], face_floor=hybrid['face_floor'])
                if row.get('link_review'):
                    item['link_review'] = row['link_review']
                if 'face_contradiction' in row['blockers']:
                    if name == 'hybrid':
                        sides = [{**dict.fromkeys(active, 'current_core'),
                                  **dict.fromkeys(sorted(set(guards)-set(missing)), 'historical')}
                                 for active, guards, missing in zip(row['observations'], row['guard_observations'],
                                     row.get('guard_face_missing', [[], []]))]
                    else:
                        if banks is None:
                            banks = self.optional('veto_sources', lambda: body_global.banks(db, config, scope, namespace))
                            self.coverage.pop('veto_sources')
                        sides = [{r['id']: audit.body_origin(db,r,p,clustering)
                                  for r in banks.get(p, {}).get('faces', ())} for p in (a, b)]
                    from .isolated_face_veto import competition
                    item['veto_review'] = competition(result, pair, row)
                    item['face_veto'] = audit.veto(db, sides if a < b else sides[::-1],
                                                    hybrid['face_floor'], self.veto_remaining,
                                                    match_threshold=config.data['recognition']['match_threshold'],
                                                    restrictions_by_side=[excluded[focus[p]] for p in pair], owners=pair)
                    self.veto_remaining -= item['face_veto'].get('comparisons', 0)
                if name == 'body_global':
                    policy = config.data['sapiensid']['global_matching']
                    item.update(numbers(row, ('score', 'minimum', 'face_minimum')))
                    item.update(numbers(policy, ('min_support', 'match_threshold', 'cohesion_threshold', 'ambiguity_margin')))
                    if 'score' in item:
                        item['match_margin'] = item['score'] - policy['match_threshold']
                    if 'minimum' in item:
                        item['cohesion_margin'] = item['minimum'] - policy['cohesion_threshold']
                    if row.get('input_pair'):
                        from .body_domain_audit import export
                        item['input_pair'] = export(row['input_pair'], reverse=a>b)
                    self.body[pair] = item
                else:
                    item.update(numbers(hybrid, ('min_support', 'person_threshold', 'ambiguity_margin')))
                    item.update(cooccurring=row['cooccurring'], face=numbers(row['face'] or {}, ('mean', 'minimum')),
                                body=numbers(row['person'] or {}, ('mean', 'minimum')))
                    for kind, floor in (('face', 'face_floor'), ('body', 'person_threshold')):
                        if 'minimum' in item[kind]:
                            item[kind]['margin'] = item[kind]['minimum'] - hybrid[floor]
                    self.hybrid[pair] = item

    def check_plan(self, people):
        from .view_plan_review import checks
        result = checks(self.db, self.config, people)
        if self.split_ids.intersection(map(person,people)):
            result['observed'].append('split_member')
        return result

    def exclusions(self, labels):
        if any(audit.restrictions(labels)):
            for route, bank in [('strict_core', self.cores), ('confirmed_views', self.views)]:
                self.scenarios[route] = audit.filtered(self.db, bank, self.focus, labels)
            if self.views:
                from .view_plan_review import rebuild
                self.rebuilt = self.optional('replacement_views', lambda: rebuild(
                    self.db,self.config,self.scope,self.namespace,self.focus,labels))
                self.coverage['confirmed_views']['reselection'] = self.coverage.pop('replacement_views')

    def optional(self, name, load):
        status = {}
        result = measure(load, {}, status)
        self.coverage[name] = dict(enabled=True, complete=status['complete'])
        if not status['complete']:
            self.coverage[name]['reason'] = 'diagnostic_resource_limit'
        return result

    def register(self, name, plans):
        self.components[name] = []
        self.membership[name] = defaultdict(list)
        for row in plans:
            targets = self.focus.keys() & set(row['people'])
            if not targets:
                continue
            index = len(self.components[name])
            entry = component(row)
            if name in ('strict_core','confirmed_views','hybrid') and row['outcome']=='merge':
                entry['execution_checks'] = self.check_plan(row['people'])
            self.components[name].append(entry)
            for p in targets:
                self.membership[name][p].append(index)

    def references(self):
        return {person(p): dict(strict=[obs(i) for v in self.cores.get(p, ()) for i in v.support],
                    views=[dict(medoid=obs(v.medoid), support=v.support_count,
                                witnesses=[obs(i) for i in v.support]) for v in self.views.get(p, ())])
                for p in self.focus}

    def face_pair(self, a, b, *, strict):
        bank = self.cores if strict else self.views
        left, right = bank.get(a, ()), bank.get(b, ())
        if not left or not right:
            return dict(blockers=['no_eligible_references'], references=[len(left), len(right)])
        clustering = self.config.data['clustering']
        settings = self.config.data['recognition']
        cohesion = clustering['cohesion_threshold' if strict else 'view_cohesion_threshold']
        def evidence():
            for x, y in product(left, right):
                check_cancelled()
                proof = global_views.cohort_evidence(self.db, x, y, self.config)
                yield proof, x, y
        proof, x, y = min(evidence(), key=lambda p: (len(p[0]['blockers']), -p[0]['match_score'], p[0]['medoids']))
        minimum, mean, threshold = (proof[k] for k in ('minimum_cross_similarity', 'mean_cross_similarity', 'threshold'))
        result = dict(comparisons=len(left)*len(right), medoids=[obs(i) for i in proof['medoids']],
                      support=proof['support'], required_support=1 if strict else settings['min_merge_support'],
                      score=proof['match_score'], minimum=minimum, mean=mean, match_threshold=threshold,
                      cohesion_threshold=cohesion, match_margin=proof['match_score']-threshold,
                      mean_margin=mean-threshold, cohesion_margin=minimum-cohesion,
                      cooccurring=proof['cooccurring'], blockers=proof['blockers'])
        if min(len(x.examples), len(y.examples)) >= 2 and clustering['anchor_view_matching']:
            result['internal_floor'] = min(core_floor(v.examples, threshold) for v in (x, y))
        if proof['cooccurring']:
            result['copresence_floor'] = max(threshold, settings['cooccurrence_merge_threshold'])
        if strict:
            from .view_diagnostics import distribution, physical_overlap
            result.update(extremes(x, y))
            result['distribution'] = distribution(x, y, threshold, cohesion)
            result['body_overlap'] = physical_overlap(self.db, (a,b))
        return result

    def compare(self, a, b, relation, scenes):
        check_cancelled()
        a, b = sorted((a, b))
        common = sorted(scenes[a].keys() & scenes[b].keys(), key=int)
        result = dict(people=[person(a), person(b)], groups=[self.focus[a], self.focus[b]],
                      relation=relation, shared_scenes=common,
                      scene_relation=('missing_current_members' if not scenes[a] or not scenes[b] else
                                      'same_scene' if common else 'cross_scene_only'))
        for name, coverage in self.coverage.items():
            if not coverage['enabled'] or not coverage['complete']:
                continue
            if name in ('strict_core', 'confirmed_views'):
                proof = self.face_pair(a, b, strict=name == 'strict_core')
            else:
                proof = (self.body if name == 'body_global' else self.hybrid).get((a, b))
            index = self.membership[name]
            shared = sorted(set(index[a]) & set(index[b]))
            decisions = [self.components[name][i] for i in shared]
            result[name] = dict(proof or dict(measurement='not_retained_or_not_nominated'),
                                shared_components=shared,
                                component_blockers=sorted({b for d in decisions for b in d['blockers']}),
                                planned_merge=any(d['outcome']=='merge' for d in decisions)
                                if coverage.get('planner_enabled', True) else None)
            if name in self.scenarios and relation == 'same_person_goal':
                result[name]['after_exclusions'] = audit.screen(self.db, self.config, self.scenarios[name], a, b)
            if name == 'confirmed_views' and self.rebuilt:
                result[name]['reselected_after_exclusions'] = audit.screen(self.db,self.config,self.rebuilt,a,b)
            result[name]['stage'] = audit.stage(result[name])
            if name == 'hybrid' and result[name]['planned_merge']:
                # These are observed barriers at export time, not historical causes.
                checks = [d['execution_checks'] for d in decisions if 'execution_checks' in d]
                result[name]['execution_review'] = dict(
                    observed=sorted({b for check in checks for b in check['observed']}),
                    state='still_distinct_at_export', requires_replay=True)
        if common and 'body_global' in result and self.config.data['sapiensid']['identities']['enabled']:
            from .view_diagnostics import overlap_examples
            result['body_global']['same_cue_examples'] = overlap_examples(self.db, (a,b))
        from .isolated_face_veto import simulate
        for route in ('body_global', 'hybrid'):
            candidate = result.get(route, {})
            if candidate.get('face_veto'):
                candidate['single_veto_trials'] = simulate(route, candidate,
                    copresent=bool(result.get('strict_core', {}).get('cooccurring') or
                                   result.get('confirmed_views', {}).get('cooccurring') or
                                   result.get('strict_core', {}).get('body_overlap')=='distinct_or_unresolved'),
                    protected=bool(self.split_ids.intersection(result['people'])),
                    control=relation == 'different_group_control')
                if candidate['single_veto_trials']:
                    from .isolated_face_veto import replay
                    replay(self.db, (a,b), candidate)
        core = result.get('strict_core', {})
        if common and 'mean' in core:
            pair = dict(cross_mean=core['mean'], cross_minimum=core['minimum'], co_present_observed=core['cooccurring'])
            local = {}
            for scene in common:
                if scene not in self.local_counts:
                    self.local_counts[scene] = _strict_scene_counts(self.db, scenes[a][scene], self.policy,
                                                                   self.config.data['clustering'])
                check = _local_pair(pair, a, b, self.config, self.local_counts[scene])
                check.pop('note')
                from .view_diagnostics import local_scores
                scores = local_scores(self.db, scenes[a][scene], self.cores[a][0], self.cores[b][0])
                if scores['available']:
                    screen = _local_pair(scores, a, b, self.config, self.local_counts[scene])
                    scores['blockers'] = screen['numeric_and_count_blockers']
                check['scene_only'] = scores
                local[scene] = check
            result['local_screen'] = local
        guards = set()
        if core.get('cooccurring') or core.get('body_overlap')=='distinct_or_unresolved':
            guards.add('physical_conflict')
        if relation!='same_person_goal' or self.split_ids.intersection(result['people']):
            guards.add('negative_control')
        for route in ('hybrid','body_global','confirmed_views'):
            info = result.get(route,{})
            if route!='confirmed_views':
                guards.update(info.get('blockers',()))
            guards.update(info.get('component_blockers',()))
        result['face_experiments'] = self.experiments.pair(a,b,guards)
        return result

    def rows(self, scenes, *, exhaustive=False):
        by_group = defaultdict(list)
        for p, label in self.focus.items():
            by_group[label].append(p)
        for members in by_group.values():
            for a, b in combinations(members, 2):
                yield self.compare(a, b, 'same_person_goal', scenes)
        if exhaustive:
            for a,b in combinations(sorted(self.focus), 2):
                if self.focus[a] != self.focus[b]:
                    yield self.compare(a, b, 'different_group_control', scenes)
            return
        controls = strongest_other_groups(self.cores, self.focus)
        for pairs, score in ((self.body, lambda p: p.get('score')),
                             (self.hybrid, lambda p: p['body'].get('mean'))):
            nearest = {}
            for (a, b), proof in pairs.items():
                value = score(proof)
                if self.focus[a] != self.focus[b] and value is not None:
                    for p in (a, b):
                        nearest[p] = max(nearest.get(p, (-float('inf'), ())), (value, (a, b)))
            controls.update(pair for _, pair in nearest.values())
        for a, b in sorted(controls):
            yield self.compare(a, b, 'different_group_control', scenes)


def pair_counts(summary, affected, row):
    counts = summary.setdefault(row['relation'], Counter())
    counts['pairs'] += 1
    counts[row['scene_relation']] += 1
    for route in ('strict_core', 'confirmed_views', 'hybrid', 'body_global'):
        if route in row:
            proof = row[route]
            counts[route+'.stage.'+proof['stage']] += 1
            for reason in set(proof.get('blockers', ())).union(proof['component_blockers']):
                key = route+'.'+reason
                counts[key] += 1
                if row['relation'] == 'same_person_goal':
                    affected[key].add(row['groups'][0])
            if proof.get('planned_merge'):
                counts[route+'.planned_merge'] += 1
            if proof.get('measurement'):
                counts[route+'.unmeasured'] += 1
